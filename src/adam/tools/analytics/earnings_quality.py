"""Historical earnings quality and cash flow analysis."""

from adam.tools.analytics.common import (
    aligned_value,
    build_response,
    get_annual_facts,
    percentage,
    period_ends,
    unavailable_metrics,
)

_METRICS = (
    "revenue",
    "net_income",
    "operating_cash_flow",
    "capital_expenditures",
)


def analyze_earnings_quality(
    ticker: str,
    limit: int = 10,
) -> dict:
    """Analyze historical earnings quality and cash flow generation.

    Args:
        ticker: Company stock ticker.
        limit: Number of completed fiscal years to analyze.

    Returns:
        Annual operating cash flows, free cash flows, cash conversion,
        capital expenditure intensity, and data limitations.
    """
    data, facts = get_annual_facts(ticker, limit, _METRICS)
    observations = []
    warnings = [
        "Free cash flow is calculated as operating cash flow "
        "minus reported capital expenditures.",
        "Free cash flow is not equivalent to owner earnings.",
        "Missing financial observations are not treated as zero.",
    ]

    for end in period_ends(facts, _METRICS, limit):
        reference = next(
            facts[metric][end]
            for metric in (
                "operating_cash_flow", "net_income",
                "revenue", "capital_expenditures",
            )
            if end in facts[metric]
        )

        values = {
            metric: aligned_value(
                facts, metric, end, reference, warnings
            )
            for metric in _METRICS
        }
        revenue = values["revenue"]
        net_income = values["net_income"]
        ocf = values["operating_cash_flow"]
        capex = values["capital_expenditures"]

        if capex is not None and capex < 0:
            warnings.append(
                f"Unexpected negative capital expenditures for {end}."
            )
            capex = None
            values["capital_expenditures"] = None

        fcf = (
            ocf - capex
            if ocf is not None and capex is not None
            else None
        )
        accrual_gap = (
            net_income - ocf
            if net_income is not None and ocf is not None
            else None
        )
        metrics = {
            "free_cash_flow": fcf,
            "fcf_margin_pct": percentage(fcf, revenue),
            "operating_cash_conversion_pct": percentage(ocf, net_income),
            "fcf_conversion_pct": percentage(fcf, net_income),
            "accrual_gap": accrual_gap,
            "capex_intensity_pct": percentage(capex, revenue),
        }

        observations.append({
            "period_end": end,
            **values,
            **metrics,
            "unavailable_metrics": unavailable_metrics(metrics),
        })

    return build_response(data, limit, observations, warnings, _METRICS)
