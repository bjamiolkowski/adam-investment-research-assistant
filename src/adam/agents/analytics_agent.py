"""Analytics Agent for quantitative investment research."""

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph

from adam.agents.middleware import handle_tool_errors
from adam.prompts.analytics_prompt import ANALYTICS_SYSTEM_PROMPT
from adam.tools.analytics.analytics_tools import ANALYTICS_TOOLS


def create_analytics_agent(
    model: BaseChatModel,
) -> CompiledStateGraph:
    """Create the Analytics Agent.

    Args:
        model: Chat model used for reasoning and tool selection.

    Returns:
        Compiled agent graph with financial analysis tools.
    """
    return create_agent(
        model=model,
        tools=ANALYTICS_TOOLS,
        system_prompt=ANALYTICS_SYSTEM_PROMPT,
        middleware=[handle_tool_errors],
        name="analytics_agent",
    )