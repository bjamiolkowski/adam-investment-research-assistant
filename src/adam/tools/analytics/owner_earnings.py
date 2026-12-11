"""Cash-flow-based owner earnings estimation."""

from adam.tools.analytics.common import (
    build_response,
    percentage,
    unavailable_metrics,
)
from adam.tools.analytics.earnings_quality import analyze_earnings_quality


def estimate_owner_earnings(
    ticker: str,
    maintenance_capex_ratio: float,
    limit: int = 10,
) -> dict:
    """Estimate historical owner earnings using operating cash flow.

    Args:
        ticker: Company stock ticker.
        maintenance_capex_ratio: Assumed maintenance share of total
            CAPEX, expressed as a decimal between zero and one.
        limit: Number of completed fiscal years to analyze.

    Returns:
        Estimated owner earnings, estimated maintenance and growth
        CAPEX, free cash flow, assumptions, and limitations.
    """
    if limit < 1:
        raise ValueError("Limit must be greater than zero.")
    if not 0 <= maintenance_capex_ratio <= 1:
        raise ValueError(
            "Maintenance CAPEX ratio must be between zero and one."
        )

    data = analyze_earnings_quality(ticker, limit)
    observations = []

    for row in data["observations"]:
        ocf = row["operating_cash_flow"]
        capex = row["capital_expenditures"]

        maintenance = (
            capex * maintenance_capex_ratio
            if capex is not None else None
        )
        growth = (
            capex - maintenance
            if capex is not None and maintenance is not None
            else None
        )
        owner_earnings = (
            ocf - maintenance
            if ocf is not None and maintenance is not None
            else None
        )

        metrics = {
            "estimated_maintenance_capex": maintenance,
            "estimated_growth_capex": growth,
            "estimated_owner_earnings": owner_earnings,
            "owner_earnings_margin_pct": percentage(
                owner_earnings, row["revenue"]
            ),
        }

        observations.append({
            "period_end": row["period_end"],
            "revenue": row["revenue"],
            "net_income": row["net_income"],
            "operating_cash_flow": ocf,
            "capital_expenditures": capex,
            "free_cash_flow": row["free_cash_flow"],
            **metrics,
            "unavailable_metrics": unavailable_metrics(metrics),
        })

    warnings = [
        *data["warnings"],
        "Owner earnings are approximated as operating cash flow "
        "minus estimated maintenance capital expenditures.",
        "Maintenance capital expenditures are based on a supplied "
        "assumption, not separately reported financial data.",
        "The same maintenance CAPEX ratio is applied to all periods.",
        "Operating cash flow includes actual working capital changes "
        "rather than normalized maintenance working capital needs.",
        "Stock-based compensation and other non-cash adjustments "
        "are not separately adjusted.",
        "This estimate is not an exact calculation of Buffett's "
        "owner earnings definition.",
    ]

    return {
        **build_response(data, limit, observations, warnings),
        "method": "operating_cash_flow_based_estimate",
        "assumptions": {
            "maintenance_capex_ratio": maintenance_capex_ratio,
        },
    }
