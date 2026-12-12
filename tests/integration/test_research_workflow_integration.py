"""Integration tests for the multi-agent research workflow."""

import os

import pytest

from adam.llm import create_chat_model
from adam.workflows.research_workflow import create_research_workflow


pytestmark = pytest.mark.skipif(
    os.getenv("ADAM_RUN_AGENT_TESTS") != "1",
    reason="Live workflow integration tests are disabled.",
)


@pytest.fixture(scope="module")
def workflow():
    return create_research_workflow(create_chat_model())


def test_multi_agent_research(workflow):
    result = workflow.invoke({
        "messages": [
            {
                "role": "user",
                "content": (
                    "Analyze NVIDIA's profitability over the last "
                    "three fiscal years and identify its main "
                    "competitive advantages from the latest 10-K."
                ),
            }
        ]
    })

    assert {
        task.agent
        for task in result["plan"].tasks
    } == {"analytics", "unstructured_data"}

    assert {
        item["agent"]
        for item in result["research_results"]
    } == {"analytics", "unstructured_data"}

    assert all(
        item["response"]
        for item in result["research_results"]
    )

    assert result["draft_response"]
    assert result["messages"][-1].type == "ai"
    assert result["messages"][-1].content
    assert len(result["messages"]) == 2


def test_research_clarification(workflow):
    result = workflow.invoke({
        "messages": [
            {
                "role": "user",
                "content": (
                    "Analyze the profitability of a company. "
                    "I have not selected a company yet."
                ),
            }
        ]
    })

    assert not result["plan"].tasks
    assert result["plan"].clarification
    assert result["research_results"] == []
    assert result["draft_response"] is None

    assert result["messages"][-1].content == (
        result["plan"].clarification
    )