"""Unit tests for financial metric definitions."""

import pytest

from adam.tools.fundamental_data.financial_metrics import (
    FINANCIAL_METRICS,
    FinancialMetric,
)


@pytest.mark.parametrize("metric", FINANCIAL_METRICS)
def test_metric_definition(metric):
    definition = FINANCIAL_METRICS[metric]

    assert isinstance(definition, FinancialMetric)
    assert definition.tag
    assert definition.description
    assert definition.metric_type in {
        "additive",
        "non_additive",
        "instant",
    }
    assert definition.taxonomy in {"us-gaap", "dei"}
    assert definition.unit in {"USD", "USD/shares", "shares"}


@pytest.mark.parametrize("metric", FINANCIAL_METRICS)
def test_fallback_tags_are_unique(metric):
    definition = FINANCIAL_METRICS[metric]

    assert definition.tag not in definition.fallback_tags

    assert len(definition.fallback_tags) == len(
        set(definition.fallback_tags)
    )


def test_diluted_eps_definition():
    definition = FINANCIAL_METRICS["diluted_eps"]

    assert definition.metric_type == "non_additive"
    assert definition.unit == "USD/shares"


def test_shares_outstanding_definition():
    definition = FINANCIAL_METRICS["shares_outstanding"]

    assert definition.metric_type == "instant"
    assert definition.taxonomy == "dei"
    assert definition.unit == "shares"


def test_capital_expenditures_fallback():
    definition = FINANCIAL_METRICS["capital_expenditures"]

    assert (
        "PaymentsToAcquireProductiveAssets"
        in definition.fallback_tags
    )