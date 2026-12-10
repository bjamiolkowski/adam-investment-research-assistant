"""Integration tests for SEC EDGAR fundamental data tools."""

import os

import pytest

from adam.tools.fundamental_data.financial_metrics import FINANCIAL_METRICS
from adam.tools.fundamental_data.fundamental_data_tools import (
    get_financial_metric,
    get_company_fundamentals,
)


pytestmark = pytest.mark.skipif(
    os.getenv("ADAM_RUN_SEC_TESTS") != "1",
    reason="Live SEC EDGAR integration tests are disabled.",
)


@pytest.mark.parametrize("ticker", ["NVDA", "AAPL"])
def test_get_annual_revenue(ticker):
    result = get_financial_metric.invoke({
        "ticker": ticker,
        "metric": "revenue",
        "period": "annual",
        "limit": 3,
    })

    assert result["ticker"] == ticker
    assert result["source"] == "SEC EDGAR"
    assert result["observation_count"] == 3
    assert result["unit"] == "USD"

    observations = result["observations"]
    dates = [obs["end"] for obs in observations]

    assert dates == sorted(dates)
    assert len(dates) == len(set(dates))
    assert all(obs["val"] > 0 for obs in observations)


def test_get_historical_net_income():
    result = get_financial_metric.invoke({
        "ticker": "NVDA",
        "metric": "net_income",
        "period": "quarterly",
        "period_end": "2026-01-25",
    })

    assert result["observation_count"] == 1

    observation = result["observations"][0]

    assert observation["end"] == "2026-01-25"
    assert observation["val"] == 42_960_000_000


def test_get_company_fundamentals():
    result = get_company_fundamentals.invoke({
        "ticker": "NVDA",
        "period": "annual",
        "limit": 3,
    })

    assert result["company_name"]
    assert result["source"] == "SEC EDGAR"
    assert result["metric_count"] == len(FINANCIAL_METRICS)

    assert set(result["fundamentals"]) == set(FINANCIAL_METRICS)

    assert (
        result["available_metric_count"]
        + len(result["missing_metrics"])
        == result["metric_count"]
    )

    required_metrics = {
        "revenue",
        "net_income",
        "operating_cash_flow",
        "capital_expenditures",
        "total_assets",
        "stockholders_equity",
    }

    assert required_metrics.issubset(result["available_metrics"])