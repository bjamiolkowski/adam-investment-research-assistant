"""Structured financial data agent."""

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph

from adam.agents.middleware import handle_tool_errors
from adam.prompts.structured_data_prompt import (
    STRUCTURED_DATA_SYSTEM_PROMPT,
)
from adam.tools.fundamental_data.fundamental_data_tools import (
    get_company_fundamentals,
    get_financial_metric,
)
from adam.tools.market_data.market_data_tools import (
    get_exchange_rate,
    get_market_quote,
    get_price_history,
    search_symbol,
)


STRUCTURED_DATA_TOOLS = [
    get_financial_metric,
    get_company_fundamentals,
    get_market_quote,
    get_price_history,
    search_symbol,
    get_exchange_rate,
]


def create_structured_data_agent(
    model: BaseChatModel,
) -> CompiledStateGraph:
    """Create an agent for structured financial data retrieval.

    Args:
        model: Chat model supporting tool calling.

    Returns:
        Compiled agent graph configured with financial data tools,
        system instructions, and error-handling middleware.
    """
    return create_agent(
        model=model,
        tools=STRUCTURED_DATA_TOOLS,
        system_prompt=STRUCTURED_DATA_SYSTEM_PROMPT,
        middleware=[handle_tool_errors],
        name="structured_data_agent",
    )