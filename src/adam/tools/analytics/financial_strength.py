"""Historical financial strength and debt analysis."""

from adam.tools.analytics.common import (
    aligned_value,
    build_response,
    debt_at,
    get_annual_facts,
    period_ends,
    ratio,
    unavailable_metrics,
    value,
)

_METRICS = (
    "debt_and_capital_lease_obligations",
    "short_term_borrowings",
    "debt_current",
    "long_term_debt_current",
    "long_term_debt_noncurrent",
    "cash_and_equivalents",
    "stockholders_equity",
    "current_assets",
    "current_liabilities",
    "operating_income",
    "interest_expense",
    "interest_expense_nonoperating",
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
    interest_fallback_periods = []

    for end in period_ends(facts, _METRICS, limit):
        values = {
            metric: value(facts, metric, end)
            for metric in _METRICS
        }

        total_debt = debt_at(facts, end)

        cash = values["cash_and_equivalents"]
        net_debt = (
            total_debt - cash
            if total_debt is not None and cash is not None
            else None
        )

        operating_observation = facts["operating_income"].get(end, {})

        interest = aligned_value(
            facts,
            "interest_expense",
            end,
            operating_observation,
        )

        if interest is None:
            interest = aligned_value(
                facts,
                "interest_expense_nonoperating",
                end,
                operating_observation,
            )
            if interest is not None:
                interest_fallback_periods.append(end)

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

    warnings = [
        "Total debt requires non-overlapping reported debt components or a verified aggregate "
        "for the same period. Net debt subtracts cash and equivalents, not other investments.",
        "Missing financial observations are not treated as zero.",
        "Debt-to-equity, current ratio and interest coverage "
        "are expressed as multiples, not percentages.",
    ]

    missing_reasons = {
        "total_debt": "no complete reported debt components or verified aggregate",
        "net_debt": "requires consolidated debt and cash equivalents",
        "debt_to_equity": "requires consolidated debt and positive equity",
        "current_ratio": "requires classified current assets and positive current liabilities",
        "interest_coverage": "requires comparable operating income and positive interest expense",
    }
    for metric, reason in missing_reasons.items():
        dates = [row["period_end"] for row in observations if row[metric] is None]
        if dates:
            warnings.append(f"{metric}: N/A for {', '.join(dates)}; {reason}.")

    if interest_fallback_periods:
        warnings.append(
            "InterestExpenseNonoperating was used where InterestExpense "
            "was unavailable; comparability has not been independently "
            "established for periods: "
            f"{', '.join(interest_fallback_periods)}."
        )

    return build_response(
        data,
        limit,
        observations,
        warnings,
        _METRICS,
    )