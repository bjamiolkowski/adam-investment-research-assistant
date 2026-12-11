"""Integration tests for Supervisor task routing."""

import os

import pytest

from adam.agents.supervisor_agent import create_supervisor_agent
from adam.llm import create_chat_model


pytestmark = pytest.mark.skipif(
    os.getenv("ADAM_RUN_AGENT_TESTS") != "1",
    reason="Live agent integration tests are disabled.",
)


@pytest.fixture(scope="module")
def supervisor():
    return create_supervisor_agent(create_chat_model())


@pytest.mark.parametrize(
    ("question", "expected_agents"),
    [
        (
            "What is NVIDIA's current stock price?",
            {"structured_data"},
        ),
        (
            "What are NVIDIA's main business risks "
            "according to its latest 10-K?",
            {"unstructured_data"},
        ),
        (
            "Analyze NVIDIA's profitability over the "
            "last three fiscal years.",
            {"analytics"},
        ),
        (
            "Analyze NVIDIA's profitability and competitive "
            "advantages from its latest annual filing.",
            {"analytics", "unstructured_data"},
        ),
        (
            "Provide NVIDIA's current stock price, analyze its "
            "historical profitability, and identify its main "
            "business risks from the latest 10-K.",
            {
                "structured_data",
                "unstructured_data",
                "analytics",
            },
        ),
    ],
)
def test_supervisor_routing(
    supervisor,
    question,
    expected_agents,
):
    result = supervisor.invoke({
        "messages": [
            {"role": "user", "content": question}
        ]
    })

    plan = result["structured_response"]

    assert {task.agent for task in plan.tasks} == expected_agents
    assert plan.clarification is None
    assert all(task.question.strip() for task in plan.tasks)


def test_supervisor_clarification(supervisor):
    result = supervisor.invoke({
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

    plan = result["structured_response"]

    assert not plan.tasks
    assert plan.clarification