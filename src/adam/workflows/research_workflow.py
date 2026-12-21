
"""Multi-agent investment research workflow."""

import json
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt

from adam.agents.analytics_agent import create_analytics_agent
from adam.agents.structured_data_agent import create_structured_data_agent
from adam.agents.supervisor_agent import ResearchPlan, ResearchTask, create_supervisor_agent
from adam.agents.unstructured_data_agent import create_unstructured_data_agent
from adam.workflows.dashboard_plan import dashboard_ticker, dashboard_tasks
from adam.prompts.supervisor_prompt import (
    REFLECTION_SYSTEM_PROMPT,
    SYNTHESIS_SYSTEM_PROMPT,
)


def _report_progress(completed: int, total: int, stage: str) -> None:
    """Emit UI-neutral progress without changing graph state or checkpoints."""
    get_stream_writer()({
        "type": "research_progress",
        "completed": completed,
        "total": total,
        "stage": stage,
    })


class ResearchState(MessagesState):
    """Shared state of the investment research workflow."""

    plan: ResearchPlan
    research_results: list[dict]
    tool_records: list[dict]
    draft_response: str | list | None


def _collect_tool_records(messages: list[BaseMessage]) -> list[dict]:
    """Collect tool inputs and outputs from agent messages."""

    calls = {}
    records = []

    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                if call.get("id"):
                    calls[call["id"]] = call

        elif isinstance(message, ToolMessage):
            call = calls.get(message.tool_call_id)

            if call is None:
                continue

            data = None

            if isinstance(message.content, str):
                try:
                    parsed = json.loads(message.content)
                except json.JSONDecodeError:
                    parsed = None

                if isinstance(parsed, dict):
                    data = parsed

            records.append({
                "tool_call_id": message.tool_call_id,
                "tool": call["name"],
                "args": call["args"],
                "status": message.status,
                "content": message.content,
                "data": data,
            })

    return records


def dashboard_plan(plan: ResearchPlan, defaults: dict | None, query: str = "") -> ResearchPlan:
    """Expand unrestricted company requests, leaving scoped plans unchanged."""
    ticker = dashboard_ticker(plan.dashboard_ticker, query)
    if not plan.tasks or not ticker:
        return plan
    return ResearchPlan(
        tasks=[ResearchTask(**task) for task in dashboard_tasks(ticker, defaults)],
        dashboard_ticker=ticker,
    )


def create_research_workflow(
    model: BaseChatModel,
    checkpointer: BaseCheckpointSaver | None = None,
    require_approval: bool = False,
    valuation_defaults: dict | None = None,
) -> CompiledStateGraph:
    """Build the multi-agent investment research workflow."""

    if require_approval and checkpointer is None:
        raise ValueError("Human approval requires a checkpointer.")

    supervisor = create_supervisor_agent(model)

    agents = {
        "structured_data": create_structured_data_agent(model),
        "unstructured_data": create_unstructured_data_agent(model),
        "analytics": create_analytics_agent(model),
    }

    def plan_research(state: ResearchState) -> dict:
        _report_progress(1, 3, "Building research plan")
        result = supervisor.invoke({
            "messages": state["messages"],
        })

        _report_progress(2, 3, "Finalizing research plan")
        plan = result["structured_response"]
        if valuation_defaults is not None:
            query = next((message.content for message in reversed(state["messages"])
                          if isinstance(message, HumanMessage) and isinstance(message.content, str)), "")
            plan = dashboard_plan(plan, valuation_defaults, query)

        update = {
            "plan": plan,
            "research_results": [],
            "tool_records": [],
            "draft_response": None,
        }

        if plan.clarification:
            update["messages"] = [
                AIMessage(content=plan.clarification)
            ]

        return update

    def route_plan(
        state: ResearchState,
    ) -> Literal["approve_plan", "execute_research", "__end__"]:
        if not state["plan"].tasks:
            return END

        if require_approval:
            return "approve_plan"

        return "execute_research"

    def approve_plan(
        state: ResearchState,
    ) -> Command[Literal["execute_research", "__end__"]]:
        decision = interrupt({
            "type": "research_plan_approval",
            "plan": state["plan"].model_dump(mode="json"),
        })

        if decision is True:
            return Command(goto="execute_research")

        if decision is False:
            return Command(
                update={
                    "messages": [
                        AIMessage(
                            content=(
                                "Research plan rejected. "
                                "No research was executed."
                            )
                        )
                    ]
                },
                goto=END,
            )

        raise ValueError("Approval decision must be True or False.")

    def execute_research(state: ResearchState) -> dict:
        research_results = []
        tool_records = []

        tasks = state["plan"].tasks
        total = len(tasks) + 3  # Synthesis, reflection and report storage.
        labels = {
            "structured_data": "Retrieving structured data",
            "unstructured_data": "Researching company filings",
            "analytics": "Running financial analysis",
        }
        for index, task in enumerate(tasks):
            stage = labels.get(task.agent, "Executing research task")
            _report_progress(index, total, f"{stage} · Task {index + 1} of {len(tasks)}")
            result = agents[task.agent].invoke({
                "messages": [
                    HumanMessage(content=task.question)
                ]
            })

            messages = result["messages"]

            research_results.append({
                "agent": task.agent,
                "question": task.question,
                "response": messages[-1].content,
            })

            for record in _collect_tool_records(messages):
                tool_records.append({
                    "agent": task.agent,
                    "question": task.question,
                    **record,
                })

        return {
            "research_results": research_results,
            "tool_records": tool_records,
        }

    def synthesize_response(state: ResearchState) -> dict:
        count = len(state["plan"].tasks)
        _report_progress(count, count + 3, "Synthesizing research findings")
        research_context = json.dumps(
            state["research_results"],
            ensure_ascii=False,
            indent=2,
        )

        response = model.invoke([
            SystemMessage(content=SYNTHESIS_SYSTEM_PROMPT),
            *state["messages"],
            HumanMessage(
                content=f"Research results:\n{research_context}"
            ),
        ])

        return {"draft_response": response.content}

    def reflect_response(state: ResearchState) -> dict:
        count = len(state["plan"].tasks)
        _report_progress(count + 1, count + 3, "Reviewing research report")
        review_context = json.dumps(
            {
                "research_results": state["research_results"],
                "draft_response": state["draft_response"],
            },
            ensure_ascii=False,
            indent=2,
        )

        response = model.invoke([
            SystemMessage(content=REFLECTION_SYSTEM_PROMPT),
            *state["messages"],
            HumanMessage(
                content=f"Review context:\n{review_context}"
            ),
        ])

        _report_progress(count + 2, count + 3, "Finalizing research report")
        return {"messages": [response]}

    workflow = StateGraph(ResearchState)

    workflow.add_node("plan_research", plan_research)
    workflow.add_node("approve_plan", approve_plan)
    workflow.add_node("execute_research", execute_research)
    workflow.add_node("synthesize_response", synthesize_response)
    workflow.add_node("reflect_response", reflect_response)

    workflow.add_edge(START, "plan_research")

    workflow.add_conditional_edges(
        "plan_research",
        route_plan,
    )

    workflow.add_edge(
        "execute_research",
        "synthesize_response",
    )

    workflow.add_edge(
        "synthesize_response",
        "reflect_response",
    )

    workflow.add_edge("reflect_response", END)

    return workflow.compile(checkpointer=checkpointer)
