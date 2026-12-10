"""LangChain tools for retrieving structured company financial data."""

from typing import Literal

from langchain_core.tools import tool

from adam.tools.fundamental_data.financial_metrics import FINANCIAL_METRICS
from adam.tools.fundamental_data.sec_edgar_client import get_company_facts
from adam.tools.fundamental_data.xbrl_processing import (
    get_reporting_period_ends,
    process_financial_metric,
)


@tool
def get_financial_metric(
    ticker: str,
    metric: str,
    period: Literal["annual", "quarterly"] = "annual",
    limit: int | None = None,
    period_end: str | None = None,
) -> dict:
    """Retrieve a specific historical financial metric from SEC EDGAR.

    Use this tool when a particular financial value or historical
    series is required, rather than a complete fundamental dataset.

    Args:
        ticker: Stock ticker symbol, such as NVDA or AAPL.
        metric: Financial metric name, such as revenue, net_income,
            operating_cash_flow, diluted_eps, or total_assets.
        period: Reporting frequency, either annual or quarterly.
        limit: Maximum number of reporting periods. Defaults to
            10 annual or 8 quarterly periods.
        period_end: Optional exact observation end date in YYYY-MM-DD
            format.

    Returns:
        Financial observations with company metadata, source
        information, missing periods, and warnings.
    """
    ticker = ticker.strip().upper()
    metric = metric.strip().lower()

    if metric not in FINANCIAL_METRICS:
        raise ValueError(
            f"Unsupported financial metric: {metric}. "
            f"Available metrics: {', '.join(FINANCIAL_METRICS)}"
        )

    if limit is None:
        limit = 10 if period == "annual" else 8

    if limit <= 0:
        raise ValueError("Limit must be positive.")

    company_facts = get_company_facts(ticker)

    result = process_financial_metric(
        company_facts=company_facts,
        metric=metric,
        period=period,
        limit=limit,
        period_end=period_end,
    )

    return {
        "ticker": ticker,
        "company_name": company_facts.get("entityName"),
        "cik": company_facts.get("cik"),
        "source": "SEC EDGAR",
        **result,
    }


@tool
def get_company_fundamentals(
    ticker: str,
    period: Literal["annual", "quarterly"] = "annual",
    limit: int | None = None,
) -> dict:
    """Retrieve fundamental financial data for a publicly traded company.

    Use this tool for comprehensive fundamental analysis requiring
    income statement, cash flow, balance sheet, and share data.

    Retrieves company facts once and reuses the inferred reporting
    calendar across all supported financial metrics.

    Args:
        ticker: Stock ticker symbol, such as NVDA or AAPL.
        period: Reporting frequency, either annual or quarterly.
        limit: Maximum number of reporting periods per metric.
            Defaults to 10 annual or 8 quarterly periods.

    Returns:
        Company metadata, financial observations for all supported
        metrics, and information about unavailable data.
    """
    ticker = ticker.strip().upper()

    if limit is None:
        limit = 10 if period == "annual" else 8

    if limit <= 0:
        raise ValueError("Limit must be positive.")

    company_facts = get_company_facts(ticker)

    reporting_ends = get_reporting_period_ends(
        company_facts, period
    )

    fundamentals = {
        metric: process_financial_metric(
            company_facts=company_facts,
            metric=metric,
            period=period,
            limit=limit,
            reporting_ends=reporting_ends,
        )
        for metric in FINANCIAL_METRICS
    }

    available_metrics = [
        metric
        for metric, result in fundamentals.items()
        if result["observation_count"] > 0
    ]

    missing_metrics = [
        metric
        for metric, result in fundamentals.items()
        if result["observation_count"] == 0
    ]

    return {
        "ticker": ticker,
        "company_name": company_facts.get("entityName"),
        "cik": company_facts.get("cik"),
        "source": "SEC EDGAR",
        "period": period,
        "metric_count": len(FINANCIAL_METRICS),
        "available_metric_count": len(available_metrics),
        "available_metrics": available_metrics,
        "missing_metrics": missing_metrics,
        "fundamentals": fundamentals,
    }