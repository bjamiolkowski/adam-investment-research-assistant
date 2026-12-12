"""Multi-agent workflow for investment research."""

import json
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt

from adam.agents.analytics_agent import create_analytics_agent
from adam.agents.structured_data_agent import create_structured_data_agent
from adam.agents.supervisor_agent import (
    ResearchPlan,
    create_supervisor_agent,
)
from adam.agents.unstructured_data_agent import (
    create_unstructured_data_agent,
)
from adam.prompts.supervisor_prompt import (
    REFLECTION_SYSTEM_PROMPT,
    SYNTHESIS_SYSTEM_PROMPT,
)


class ResearchState(MessagesState):
    """Shared state of the investment research workflow."""

    plan: ResearchPlan
    research_results: list[dict]
    draft_response: str | list | None


def create_research_workflow(
    model: BaseChatModel,
    checkpointer: BaseCheckpointSaver | None = None,
    require_approval: bool = False,
) -> CompiledStateGraph:
    """Create the multi-agent investment research workflow.

    Args:
        model: Chat model shared by the Supervisor and specialists.
        checkpointer: Optional checkpoint storage for conversation state.
        require_approval: Whether research plans require human approval.

    Returns:
        Compiled graph for research planning, approval, task execution,
        response synthesis, and reflection.

    Raises:
        ValueError: If approval is enabled without a checkpointer.
    """
    if require_approval and checkpointer is None:
        raise ValueError(
            "Human approval requires a checkpointer."
        )

    supervisor = create_supervisor_agent(model)

    agents = {
        "structured_data": create_structured_data_agent(model),
        "unstructured_data": create_unstructured_data_agent(model),
        "analytics": create_analytics_agent(model),
    }

    def plan_research(state: ResearchState) -> dict:
        result = supervisor.invoke({
            "messages": state["messages"],
        })

        plan = result["structured_response"]

        update = {
            "plan": plan,
            "research_results": [],
            "draft_response": None,
        }

        if plan.clarification:
            update["messages"] = [
                AIMessage(content=plan.clarification)
            ]

        return update

    def route_plan(
        state: ResearchState,
    ) -> Literal[
        "approve_plan",
        "execute_research",
        "__end__",
    ]:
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

        raise ValueError(
            "Approval decision must be True or False."
        )

    def execute_research(state: ResearchState) -> dict:
        research_results = []

        for task in state["plan"].tasks:
            agent = agents[task.agent]

            result = agent.invoke({
                "messages": [
                    HumanMessage(content=task.question)
                ],
            })

            research_results.append({
                "agent": task.agent,
                "question": task.question,
                "response": result["messages"][-1].content,
            })

        return {
            "research_results": research_results,
        }

    def synthesize_response(state: ResearchState) -> dict:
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

        return {
            "draft_response": response.content,
        }

    def reflect_response(state: ResearchState) -> dict:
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

        return {
            "messages": [response],
        }

    workflow = StateGraph(ResearchState)

    workflow.add_node("plan_research", plan_research)
    workflow.add_node("approve_plan", approve_plan)
    workflow.add_node("execute_research", execute_research)
    workflow.add_node("synthesize_response", synthesize_response)
    workflow.add_node("reflect_response", reflect_response)

    workflow.add_edge(START, "plan_research")
    workflow.add_conditional_edges("plan_research", route_plan)
    workflow.add_edge("execute_research", "synthesize_response")
    workflow.add_edge("synthesize_response", "reflect_response")
    workflow.add_edge("reflect_response", END)

    return workflow.compile(checkpointer=checkpointer)