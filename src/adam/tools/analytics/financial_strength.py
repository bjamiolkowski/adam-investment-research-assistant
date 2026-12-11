"""Historical financial strength and debt analysis."""

from adam.tools.analytics.common import (
    aligned_value,
    build_response,
    get_annual_facts,
    period_ends,
    ratio,
    unavailable_metrics,
    value,
)

_METRICS = (
    "short_term_borrowings",
    "long_term_debt_current",
    "long_term_debt_noncurrent",
    "cash_and_equivalents",
    "stockholders_equity",
    "current_assets",
    "current_liabilities",
    "operating_income",
    "interest_expense",
)


def analyze_financial_strength(
    ticker: str,
    limit: int = 10,
) -> dict:
    """Analyze historical financial strength and debt levels.

    Args:
        ticker: Company stock ticker.
        limit: Number of completed fiscal years to analyze.

    Returns:
        Historical debt, liquidity and interest coverage metrics,
        financial inputs, and data limitations.
    """
    data, facts = get_annual_facts(ticker, limit, _METRICS)
    observations = []

    for end in period_ends(facts, _METRICS, limit):
        values = {
            metric: value(facts, metric, end)
            for metric in _METRICS
        }

        debt_components = [values[metric] for metric in _METRICS[:3]]
        total_debt = (
            sum(debt_components)
            if all(
                component is not None and component >= 0
                for component in debt_components
            )
            else None
        )
        cash = values["cash_and_equivalents"]
        net_debt = (
            total_debt - cash
            if total_debt is not None and cash is not None
            else None
        )

        interest = aligned_value(
            facts, "interest_expense", end,
            facts["operating_income"].get(end, {}),
        )
        metrics = {
            "total_debt": total_debt,
            "net_debt": net_debt,
            "debt_to_equity": ratio(
                total_debt, values["stockholders_equity"]
            ),
            "current_ratio": ratio(
                values["current_assets"], values["current_liabilities"]
            ),
            "interest_coverage": ratio(
                values["operating_income"], interest
            ),
        }

        observations.append({
            "period_end": end,
            **values,
            **metrics,
            "unavailable_metrics": unavailable_metrics(metrics),
        })

    return build_response(
        data, limit, observations,
        [
            "Total debt requires reported short-term borrowings "
            "and both current and noncurrent long-term debt components.",
            "Missing financial observations are not treated as zero.",
            "Debt-to-equity, current ratio and interest coverage "
            "are expressed as multiples, not percentages.",
        ],
        _METRICS,
    )
