"""Unit tests for the Structured Data Agent."""

import json
from unittest.mock import Mock

import pytest
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, ToolMessage

from adam.agents import structured_data_agent
from adam.agents.middleware import handle_tool_errors
from adam.prompts.structured_data_prompt import (
    STRUCTURED_DATA_SYSTEM_PROMPT,
)
from adam.tools.market_data import market_data_tools


class FakeToolCallingModel(FakeMessagesListChatModel):
    """Provide deterministic model responses with tool calling support."""

    def bind_tools(self, tools, **kwargs):
        return self


@pytest.fixture
def tool_call_message():
    """Create a representative market quote tool call."""
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "get_market_quote",
                "args": {"symbol": "NVDA"},
                "id": "call_001",
            }
        ],
    )


def test_registered_tools():
    expected_tools = {
        "get_financial_metric",
        "get_company_fundamentals",
        "get_market_quote",
        "get_price_history",
        "search_symbol",
        "get_exchange_rate",
    }

    actual_tools = [
        tool.name
        for tool in structured_data_agent.STRUCTURED_DATA_TOOLS
    ]

    assert set(actual_tools) == expected_tools
    assert len(actual_tools) == len(expected_tools)


def test_agent_configuration(monkeypatch):
    mock_create_agent = Mock()

    monkeypatch.setattr(
        structured_data_agent,
        "create_agent",
        mock_create_agent,
    )

    model = Mock()

    result = structured_data_agent.create_structured_data_agent(
        model
    )

    mock_create_agent.assert_called_once_with(
        model=model,
        tools=structured_data_agent.STRUCTURED_DATA_TOOLS,
        system_prompt=STRUCTURED_DATA_SYSTEM_PROMPT,
        middleware=[handle_tool_errors],
        name="structured_data_agent",
    )

    assert result is mock_create_agent.return_value


def test_agent_without_tool_call():
    model = FakeToolCallingModel(
        responses=[
            AIMessage(
                content="Financial calculations require the Analytics Agent."
            )
        ]
    )

    agent = structured_data_agent.create_structured_data_agent(
        model
    )

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Calculate intrinsic value.",
                }
            ]
        },
        config={"recursion_limit": 10},
    )

    messages = result["messages"]

    assert isinstance(messages[-1], AIMessage)
    assert not any(
        isinstance(message, ToolMessage)
        for message in messages
    )


def test_successful_tool_execution(
    monkeypatch,
    tool_call_message,
):
    payload = {
        "symbol": "NVDA",
        "close": "160.00",
        "currency": "USD",
    }

    mock_request = Mock(return_value=payload)

    monkeypatch.setattr(
        market_data_tools,
        "request",
        mock_request,
    )

    model = FakeToolCallingModel(
        responses=[
            tool_call_message,
            AIMessage(content="NVDA trades at 160.00 USD."),
        ]
    )

    agent = structured_data_agent.create_structured_data_agent(
        model
    )

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Retrieve the latest NVIDIA quote.",
                }
            ]
        },
        config={"recursion_limit": 10},
    )

    tool_messages = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ]

    assert len(tool_messages) == 1

    tool_message = tool_messages[0]

    assert tool_message.name == "get_market_quote"
    assert tool_message.tool_call_id == "call_001"
    assert tool_message.status == "success"
    assert json.loads(tool_message.content) == payload

    mock_request.assert_called_once_with(
        "quote",
        symbol="NVDA",
        exchange=None,
    )

    assert isinstance(result["messages"][-1], AIMessage)


def test_tool_failure_handling(
    monkeypatch,
    tool_call_message,
):
    mock_request = Mock(
        side_effect=RuntimeError("Data provider unavailable.")
    )

    monkeypatch.setattr(
        market_data_tools,
        "request",
        mock_request,
    )

    model = FakeToolCallingModel(
        responses=[
            tool_call_message,
            AIMessage(content="Market data could not be retrieved."),
        ]
    )

    agent = structured_data_agent.create_structured_data_agent(
        model
    )

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Retrieve the latest NVIDIA quote.",
                }
            ]
        },
        config={"recursion_limit": 10},
    )

    tool_messages = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ]

    assert len(tool_messages) == 1
    assert tool_messages[0].status == "error"
    assert tool_messages[0].tool_call_id == "call_001"

    assert (
        "could not complete the requested operation"
        in tool_messages[0].content
    )

    assert isinstance(result["messages"][-1], AIMessage)
    assert mock_request.call_count == 1