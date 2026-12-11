"""Unit tests for the multi-agent research workflow."""

from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage

from adam.agents.supervisor_agent import ResearchPlan, ResearchTask
from adam.workflows import research_workflow


@pytest.fixture
def components(monkeypatch):
    model = Mock()
    model.invoke.return_value = AIMessage(
        content="Final research response."
    )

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

    model.invoke.assert_called_once()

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

    model.invoke.assert_called_once()

    synthesis_messages = model.invoke.call_args.args[0]
    research_context = synthesis_messages[-1].content

    assert "Research result from analytics." in research_context
    assert "Research result from unstructured_data." in research_context

    assert result["messages"][-1].content == (
        "Final research response."
    )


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

    assert result["messages"][-1].content == (
        "Which company should be analyzed?"
    )

    for agent in agents.values():
        agent.invoke.assert_not_called()

    model.invoke.assert_not_called()