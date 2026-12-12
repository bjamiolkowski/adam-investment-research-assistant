"""Unit tests for the multi-agent research workflow."""

from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from adam.agents.supervisor_agent import ResearchPlan, ResearchTask
from adam.prompts.supervisor_prompt import (
    REFLECTION_SYSTEM_PROMPT,
    SYNTHESIS_SYSTEM_PROMPT,
)
from adam.workflows import research_workflow


@pytest.fixture
def components(monkeypatch):
    model = Mock()
    model.invoke.side_effect = [
        AIMessage(content="Draft research response."),
        AIMessage(content="Final research response."),
    ]

    supervisor = Mock()

    agents = {
        "structured_data": Mock(),
        "unstructured_data": Mock(),
        "analytics": Mock(),
    }

    monkeypatch.setattr(
        research_workflow,
        "create_supervisor_agent",
        Mock(return_value=supervisor),
    )

    for name, agent in agents.items():
        agent.invoke.return_value = {
            "messages": [
                AIMessage(content=f"Research result from {name}.")
            ]
        }

        monkeypatch.setattr(
            research_workflow,
            f"create_{name}_agent",
            Mock(return_value=agent),
        )

    workflow = research_workflow.create_research_workflow(model)

    return workflow, model, supervisor, agents


@pytest.mark.parametrize(
    "agent_name",
    ["structured_data", "unstructured_data", "analytics"],
)
def test_single_agent_execution(components, agent_name):
    workflow, model, supervisor, agents = components

    supervisor.invoke.return_value = {
        "structured_response": ResearchPlan(
            tasks=[
                ResearchTask(
                    agent=agent_name,
                    question="Analyze NVIDIA.",
                )
            ]
        )
    }

    result = workflow.invoke({
        "messages": [
            {"role": "user", "content": "Analyze NVIDIA."}
        ]
    })

    assert len(result["research_results"]) == 1
    assert result["research_results"][0]["agent"] == agent_name

    for name, agent in agents.items():
        assert agent.invoke.call_count == int(name == agent_name)

    assert model.invoke.call_count == 2

    assert result["draft_response"] == "Draft research response."
    assert result["messages"][-1].content == (
        "Final research response."
    )


def test_multi_agent_execution(components):
    workflow, model, supervisor, agents = components

    supervisor.invoke.return_value = {
        "structured_response": ResearchPlan(
            tasks=[
                ResearchTask(
                    agent="analytics",
                    question="Analyze NVIDIA's profitability.",
                ),
                ResearchTask(
                    agent="unstructured_data",
                    question="Identify NVIDIA's competitive advantages.",
                ),
            ]
        )
    }

    result = workflow.invoke({
        "messages": [
            {
                "role": "user",
                "content": (
                    "Analyze NVIDIA's profitability "
                    "and competitive advantages."
                ),
            }
        ]
    })

    assert [
        item["agent"]
        for item in result["research_results"]
    ] == ["analytics", "unstructured_data"]

    agents["analytics"].invoke.assert_called_once()
    agents["unstructured_data"].invoke.assert_called_once()
    agents["structured_data"].invoke.assert_not_called()

    assert model.invoke.call_count == 2

    synthesis_messages = model.invoke.call_args_list[0].args[0]
    research_context = synthesis_messages[-1].content

    assert synthesis_messages[0].content == SYNTHESIS_SYSTEM_PROMPT
    assert "Research result from analytics." in research_context
    assert "Research result from unstructured_data." in research_context

    assert result["messages"][-1].content == (
        "Final research response."
    )


def test_reflection_receives_research_context(components):
    workflow, model, supervisor, agents = components

    supervisor.invoke.return_value = {
        "structured_response": ResearchPlan(
            tasks=[
                ResearchTask(
                    agent="analytics",
                    question="Analyze NVIDIA's profitability.",
                )
            ]
        )
    }

    result = workflow.invoke({
        "messages": [
            {
                "role": "user",
                "content": "Analyze NVIDIA's profitability.",
            }
        ]
    })

    reflection_messages = model.invoke.call_args_list[1].args[0]

    assert reflection_messages[0].content == REFLECTION_SYSTEM_PROMPT

    review_context = reflection_messages[-1].content

    assert "Draft research response." in review_context
    assert "Research result from analytics." in review_context

    assert result["draft_response"] == "Draft research response."
    assert result["messages"][-1].content == (
        "Final research response."
    )

    assert len(result["messages"]) == 2

    agents["analytics"].invoke.assert_called_once()


def test_clarification_without_agent_execution(components):
    workflow, model, supervisor, agents = components

    supervisor.invoke.return_value = {
        "structured_response": ResearchPlan(
            tasks=[],
            clarification="Which company should be analyzed?",
        )
    }

    result = workflow.invoke({
        "messages": [
            {
                "role": "user",
                "content": "Analyze a company's profitability.",
            }
        ]
    })

    assert result["research_results"] == []
    assert result["draft_response"] is None

    assert result["messages"][-1].content == (
        "Which company should be analyzed?"
    )

    for agent in agents.values():
        agent.invoke.assert_not_called()

    model.invoke.assert_not_called()


def test_conversation_memory(components):
    _, model, supervisor, agents = components

    model.invoke.side_effect = [
        AIMessage(content="First draft."),
        AIMessage(content="First final response."),
        AIMessage(content="Second draft."),
        AIMessage(content="Second final response."),
    ]

    supervisor.invoke.side_effect = [
        {
            "structured_response": ResearchPlan(
                tasks=[
                    ResearchTask(
                        agent="analytics",
                        question="Analyze NVIDIA's profitability.",
                    )
                ]
            )
        },
        {
            "structured_response": ResearchPlan(
                tasks=[
                    ResearchTask(
                        agent="analytics",
                        question="Analyze NVIDIA's financial strength.",
                    )
                ]
            )
        },
    ]

    checkpointer = InMemorySaver(
        serde=JsonPlusSerializer(
            allowed_msgpack_modules=[
                ("adam.agents.supervisor_agent", "ResearchPlan"),
            ],
        ),
    )

    workflow = research_workflow.create_research_workflow(
        model=model,
        checkpointer=checkpointer,
    )

    config = {
        "configurable": {
            "thread_id": "test-conversation",
        }
    }

    first = workflow.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Analyze NVIDIA's profitability.",
                }
            ]
        },
        config=config,
    )

    second = workflow.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "What about its financial strength?",
                }
            ]
        },
        config=config,
    )

    assert len(first["messages"]) == 2
    assert len(second["messages"]) == 4

    assert second["messages"][1].content == "First final response."
    assert second["messages"][-1].content == "Second final response."

    supervisor_messages = (
        supervisor.invoke.call_args_list[1].args[0]["messages"]
    )

    assert len(supervisor_messages) == 3
    assert supervisor_messages[0].content == (
        "Analyze NVIDIA's profitability."
    )

    assert agents["analytics"].invoke.call_count == 2

    assert len(
        workflow.get_state(config).values["messages"]
    ) == 4

    other_config = {
        "configurable": {
            "thread_id": "another-conversation",
        }
    }

    assert not workflow.get_state(other_config).values

    checkpointer.delete_thread("test-conversation")

    assert not workflow.get_state(config).values