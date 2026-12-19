"""Shared middleware for ADAM agents."""

import logging
from collections.abc import Callable

import httpx
from langchain.agents.middleware import wrap_tool_call
from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command


logger = logging.getLogger(__name__)


@wrap_tool_call
def handle_tool_errors(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    """Convert expected tool failures into controlled error messages.

    Args:
        request: Tool execution request.
        handler: Callable responsible for executing the tool.

    Returns:
        Tool execution result or an error message associated
        with the original tool call.
    """
    try:
        return handler(request)

    except httpx.HTTPStatusError as exc:
        status_code = exc.response.status_code

        if status_code == 429:
            message = (
                "The data provider's rate limit has been reached. "
                "Do not repeat the same request immediately."
            )
        elif status_code in (401, 403):
            message = (
                "Access to the requested data was denied. "
                "Check provider configuration or permissions."
            )
        else:
            message = f"The data provider returned HTTP {status_code}."

    except httpx.RequestError:
        message = "The request to the data provider failed."

    except ValueError as exc:
        if request.tool_call.get("name") == "value_company" and any(
            phrase in str(exc) for phrase in (
                "per-share basis", "different share class", "free cash flow",
                "financial observations", "shares outstanding", "issuer identity",
                "USD market quote", "valid closing price", "Cost of equity",
                "preferred equity", "Preferred equity", "Economic distribution rights",
                "cash flow is nonpositive", "cash flow after economic adjustments",
            )
        ):
            message = str(exc)
        else:
            message = (
                "The tool could not process the request. "
                "Check its arguments and configuration."
            )

    except RuntimeError:
        message = "The tool could not complete the requested operation."

    tool_name = request.tool_call["name"]

    logger.warning("Tool '%s' failed: %s", tool_name, message)

    return ToolMessage(
        content=message,
        name=tool_name,
        tool_call_id=request.tool_call["id"],
        status="error",
    )