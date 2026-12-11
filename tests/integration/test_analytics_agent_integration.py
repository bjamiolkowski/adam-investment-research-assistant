"""Integration tests for the Analytics Agent."""

import os

import pytest

from adam.agents.analytics_agent import create_analytics_agent
from adam.llm import create_chat_model


pytestmark = pytest.mark.skipif(
    os.getenv("ADAM_RUN_AGENT_TESTS") != "1",
    reason="Live agent integration tests are disabled.",
)


@pytest.fixture(scope="module")
def agent():
    return create_analytics_agent(create_chat_model())


@pytest.mark.parametrize(
    ("question", "expected_tool"),
    [
        (
            "Analyze NVIDIA's profitability over the last "
            "three fiscal years.",
            "analyze_profitability",
        ),
        (
            "Analyze NVIDIA's earnings quality over the last "
            "three fiscal years.",
            "analyze_earnings_quality",
        ),
        (
            "Estimate NVIDIA's owner earnings over the last "
            "three fiscal years using a maintenance CAPEX ratio "
            "of 60%.",
            "estimate_owner_earnings",
        ),
        (
            "Analyze NVIDIA's financial strength over the last "
            "three fiscal years.",
            "analyze_financial_strength",
        ),
        (
            "Calculate NVIDIA's historical revenue, net income "
            "and free cash flow growth over five fiscal years.",
            "analyze_long_term_growth",
        ),
        (
            "Estimate NVIDIA's intrinsic value using a DCF with "
            "10% annual growth, a 12% discount rate, 3% terminal "
            "growth and a 10-year forecast horizon.",
            "value_company",
        ),
    ],
)
def test_analytics_agent_tool_selection(
    agent,
    question,
    expected_tool,
):
    result = agent.invoke({
        "messages": [
            {"role": "user", "content": question}
        ]
    })

    messages = result["messages"]

    tool_results = [
        message
        for message in messages
        if message.type == "tool"
        and message.name == expected_tool
    ]

    assert tool_results, f"Expected tool: {expected_tool}"

    assert any(
        getattr(message, "status", None) != "error"
        for message in tool_results
    )

    assert messages[-1].type == "ai"
    assert messages[-1].content