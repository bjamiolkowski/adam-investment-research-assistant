"""Supervisor Agent for research planning and task delegation."""

from typing import Literal

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field, model_validator

from adam.prompts.supervisor_prompt import SUPERVISOR_SYSTEM_PROMPT


class ResearchTask(BaseModel):
    """Research task assigned to a specialized agent."""

    agent: Literal[
        "structured_data",
        "unstructured_data",
        "analytics",
    ] = Field(
        description="Specialized agent responsible for the task."
    )

    question: str = Field(
        min_length=1,
        description="Self-contained research question for the agent.",
    )


class ResearchPlan(BaseModel):
    """Structured research plan produced by the Supervisor."""

    tasks: list[ResearchTask] = Field(
        description="Research tasks in their intended execution order."
    )

    dashboard_ticker: str | None = Field(
        default=None,
        description="Ticker only for an unrestricted, comprehensive single-company dashboard request. "
                    "Null for specific questions, comparisons, explicit valuation assumptions or time constraints.",
    )

    clarification: str | None = Field(
        default=None,
        description=(
            "Clarification or explanation when no research task "
            "can be created."
        ),
    )

    @model_validator(mode="after")
    def validate_plan(self) -> "ResearchPlan":
        has_tasks = bool(self.tasks)
        has_clarification = bool(
            self.clarification and self.clarification.strip()
        )

        if has_tasks == has_clarification:
            raise ValueError(
                "A research plan must contain either tasks "
                "or a clarification."
            )

        return self


def create_supervisor_agent(
    model: BaseChatModel,
) -> CompiledStateGraph:
    """Create the Supervisor Agent.

    Args:
        model: Chat model used for intent recognition and planning.

    Returns:
        Compiled agent graph producing structured research plans.
    """
    return create_agent(
        model=model,
        tools=[],
        system_prompt=SUPERVISOR_SYSTEM_PROMPT,
        response_format=ToolStrategy(ResearchPlan),
        name="supervisor_agent",
    )