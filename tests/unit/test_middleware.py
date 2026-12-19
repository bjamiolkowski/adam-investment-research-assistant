"""Unit tests for agent tool error-handling middleware."""

from unittest.mock import Mock

import httpx
import pytest
from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest

from adam.agents.middleware import handle_tool_errors


@pytest.fixture
def tool_request():
    """Create a representative tool execution request."""
    return ToolCallRequest(
        tool_call={
            "name": "get_market_quote",
            "args": {"symbol": "NVDA"},
            "id": "call_001",
            "type": "tool_call",
        },
        tool=Mock(),
        state={},
        runtime=Mock(),
    )


def test_successful_tool_call(tool_request):
    expected = ToolMessage(
        content="Successful result",
        tool_call_id="call_001",
    )

    handler = Mock(return_value=expected)

    result = handle_tool_errors.wrap_tool_call(
        tool_request,
        handler,
    )

    assert result is expected
    handler.assert_called_once_with(tool_request)


@pytest.mark.parametrize(
    ("status_code", "expected_message"),
    [
        (429, "rate limit"),
        (401, "Access"),
        (403, "Access"),
        (404, "HTTP 404"),
        (500, "HTTP 500"),
        (503, "HTTP 503"),
    ],
)
def test_http_status_error(
    tool_request,
    status_code,
    expected_message,
):
    request = httpx.Request(
        "GET",
        "https://example.com",
    )

    response = httpx.Response(
        status_code=status_code,
        request=request,
    )

    handler = Mock(
        side_effect=httpx.HTTPStatusError(
            "Provider error",
            request=request,
            response=response,
        )
    )

    result = handle_tool_errors.wrap_tool_call(
        tool_request,
        handler,
    )

    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert result.name == "get_market_quote"
    assert result.tool_call_id == "call_001"
    assert expected_message in result.content


@pytest.mark.parametrize(
    ("exception", "expected_message"),
    [
        (
            httpx.ConnectError("Connection failed"),
            "request to the data provider failed",
        ),
        (
            httpx.ReadTimeout("Request timed out"),
            "request to the data provider failed",
        ),
        (
            ValueError("Invalid arguments"),
            "could not process the request",
        ),
        (
            RuntimeError("API error"),
            "could not complete the requested operation",
        ),
    ],
)
def test_expected_tool_error(
    tool_request,
    exception,
    expected_message,
):
    handler = Mock(side_effect=exception)

    result = handle_tool_errors.wrap_tool_call(
        tool_request,
        handler,
    )

    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert result.name == "get_market_quote"
    assert result.tool_call_id == "call_001"
    assert expected_message in result.content


def test_unexpected_error_is_propagated(tool_request):
    handler = Mock(
        side_effect=TypeError("Unexpected programming error")
    )

    with pytest.raises(TypeError, match="Unexpected programming error"):
        handle_tool_errors.wrap_tool_call(
            tool_request,
            handler,
        )


def test_sensitive_error_details_are_not_exposed(tool_request):
    sensitive_value = "secret-api-key"

    handler = Mock(
        side_effect=ValueError(
            f"Invalid API key: {sensitive_value}"
        )
    )

    result = handle_tool_errors.wrap_tool_call(
        tool_request,
        handler,
    )

    assert result.status == "error"
    assert sensitive_value not in result.content

def test_preferred_valuation_error_exposes_specific_reason(tool_request):
    tool_request.tool_call["name"] = "value_company"
    reason = "Preferred equity and common share quotes require the same observation date."
    handler = Mock(side_effect=ValueError(reason))
    result = handle_tool_errors.wrap_tool_call(tool_request, handler)
    assert result.status == "error"
    assert result.content == reason
