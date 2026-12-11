"""Unit tests for Supervisor research planning."""

import pytest
from pydantic import ValidationError

from adam.agents.supervisor_agent import ResearchPlan, ResearchTask


def test_valid_research_plan():
    plan = ResearchPlan(
        tasks=[
            ResearchTask(
                agent="analytics",
                question="Analyze NVIDIA's profitability.",
            ),
            ResearchTask(
                agent="unstructured_data",
                question="Identify NVIDIA's competitive advantages.",
            ),
        ]
    )

    assert len(plan.tasks) == 2
    assert plan.clarification is None


def test_valid_clarification():
    plan = ResearchPlan(
        tasks=[],
        clarification="Which company should be analyzed?",
    )

    assert not plan.tasks
    assert plan.clarification


def test_invalid_agent():
    with pytest.raises(ValidationError):
        ResearchTask(
            agent="unknown_agent",
            question="Analyze NVIDIA.",
        )


def test_empty_question():
    with pytest.raises(ValidationError):
        ResearchTask(
            agent="analytics",
            question="",
        )


def test_empty_research_plan():
    with pytest.raises(ValidationError):
        ResearchPlan(tasks=[])


def test_tasks_and_clarification():
    with pytest.raises(ValidationError):
        ResearchPlan(
            tasks=[
                ResearchTask(
                    agent="analytics",
                    question="Analyze NVIDIA.",
                )
            ],
            clarification="Which company?",
        )