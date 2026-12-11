"""Unstructured financial data agent."""

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph

from adam.agents.middleware import handle_tool_errors
from adam.prompts.unstructured_data_prompt import (
    UNSTRUCTURED_DATA_SYSTEM_PROMPT,
)
from adam.tools.rag_tools import search_company_filings


UNSTRUCTURED_DATA_TOOLS = [
    search_company_filings,
]


def create_unstructured_data_agent(
    model: BaseChatModel,
) -> CompiledStateGraph:
    """Create an agent for financial document retrieval and synthesis.

    Args:
        model: Chat model supporting tool calling.

    Returns:
        Compiled agent graph configured with hierarchical retrieval
        tools, system instructions, and error-handling middleware.
    """
    return create_agent(
        model=model,
        tools=UNSTRUCTURED_DATA_TOOLS,
        system_prompt=UNSTRUCTURED_DATA_SYSTEM_PROMPT,
        middleware=[handle_tool_errors],
        name="unstructured_data_agent",
    )