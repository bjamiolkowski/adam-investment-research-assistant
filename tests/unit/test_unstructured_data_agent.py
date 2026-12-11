"""Unit tests for the Unstructured Data Agent."""

from unittest.mock import Mock

from adam.agents import unstructured_data_agent
from adam.agents.middleware import handle_tool_errors
from adam.prompts.unstructured_data_prompt import (
    UNSTRUCTURED_DATA_SYSTEM_PROMPT,
)
from adam.tools.rag_tools import search_company_filings


def test_registered_tools():
    assert unstructured_data_agent.UNSTRUCTURED_DATA_TOOLS == [
        search_company_filings,
    ]


def test_agent_configuration(monkeypatch):
    mock_create_agent = Mock()

    monkeypatch.setattr(
        unstructured_data_agent,
        "create_agent",
        mock_create_agent,
    )

    model = Mock()

    result = (
        unstructured_data_agent.create_unstructured_data_agent(model)
    )

    mock_create_agent.assert_called_once_with(
        model=model,
        tools=unstructured_data_agent.UNSTRUCTURED_DATA_TOOLS,
        system_prompt=UNSTRUCTURED_DATA_SYSTEM_PROMPT,
        middleware=[handle_tool_errors],
        name="unstructured_data_agent",
    )

    assert result is mock_create_agent.return_value