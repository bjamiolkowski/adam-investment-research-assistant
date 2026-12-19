"""Historical profitability and return on capital analysis."""

from datetime import date, timedelta

from adam.tools.analytics.common import (
    aligned_value,
    build_response,
    debt_at,
    get_annual_facts,
    percentage,
    period_ends,
    unavailable_metrics,
    value,
)

_METRICS = (
    "revenue",
    "gross_profit",
    "operating_income",
    "net_income",
    "stockholders_equity",
    "income_before_tax",
    "income_tax_expense",
    "short_term_borrowings",
    "long_term_debt_current",
    "long_term_debt_noncurrent",
    "cash_and_equivalents",
    "debt_current",
    "debt_and_capital_lease_obligations",
)


def _average(
    first: float | None,
    second: float | None,
) -> float | None:
    if first is None or second is None:
        return None
    return (first + second) / 2


def _previous_period_end(observation: dict) -> str | None:
    start = observation.get("start")
    if not start:
        return None
    return (date.fromisoformat(start) - timedelta(days=1)).isoformat()


def _invested_capital(facts: dict, end: str | None) -> float | None:
    equity = value(facts, "stockholders_equity", end)
    cash = value(facts, "cash_and_equivalents", end)

    total_debt = debt_at(facts, end)

    if equity is None or total_debt is None or cash is None:
        return None

    return equity + total_debt - cash


def analyze_profitability(
    ticker: str,
    limit: int = 10,
    tax_rate: float | None = None,
) -> dict:
    """Analyze historical annual profitability and returns on capital.

    Args:
        ticker: Company stock ticker.
        limit: Number of completed fiscal years to analyze.
        tax_rate: Optional tax rate as a decimal between zero and one.
            Uses the reported effective tax rate when omitted.

    Returns:
        Historical margins, average-equity ROE, approximate ROIC,
        financial inputs, and data limitations.
    """
    if limit < 1:
        raise ValueError("Limit must be greater than zero.")
    if tax_rate is not None and not 0 <= tax_rate <= 1:
        raise ValueError("Tax rate must be between zero and one.")

    data, facts = get_annual_facts(
        ticker, limit, _METRICS, extra_periods=1
    )
    ends = period_ends(facts, _METRICS[:4], limit)
    observations = []

    for end in ends:
        revenue_observation = facts["revenue"].get(end, {})
        net_observation = facts["net_income"].get(end, {})
        operating_observation = facts["operating_income"].get(end, {})

        revenue = value(facts, "revenue", end)
        net_income = value(facts, "net_income", end)
        operating_income = value(facts, "operating_income", end)

        average_equity = _average(
            value(facts, "stockholders_equity", end),
            value(
                facts, "stockholders_equity",
                _previous_period_end(net_observation),
            ),
        )
        average_invested_capital = _average(
            _invested_capital(facts, end),
            _invested_capital(
                facts, _previous_period_end(operating_observation)
            ),
        )

        effective_tax_rate = tax_rate
        if effective_tax_rate is None:
            pretax = aligned_value(
                facts, "income_before_tax", end, operating_observation
            )
            tax = aligned_value(
                facts, "income_tax_expense", end, operating_observation
            )
            if pretax is not None and pretax > 0 and tax is not None:
                candidate = tax / pretax
                if 0 <= candidate <= 1:
                    effective_tax_rate = candidate

        nopat = (
            operating_income * (1 - effective_tax_rate)
            if operating_income is not None
            and effective_tax_rate is not None
            else None
        )

        gross_profit = aligned_value(
            facts, "gross_profit", end, revenue_observation
        )
        ratios = {
            "gross_margin_pct": percentage(gross_profit, revenue),
            "operating_margin_pct": percentage(
                aligned_value(
                    facts, "operating_income", end, revenue_observation
                ),
                revenue,
            ),
            "net_margin_pct": percentage(
                aligned_value(
                    facts, "net_income", end, revenue_observation
                ),
                revenue,
            ),
            "roe_pct": percentage(net_income, average_equity),
            "roic_pct": percentage(nopat, average_invested_capital),
        }

        observations.append({
            "period_end": end,
            "revenue": revenue,
            "net_income": net_income,
            "gross_profit": gross_profit,
            "operating_income": operating_income,
            "average_equity": average_equity,
            "average_invested_capital": average_invested_capital,
            "effective_tax_rate": effective_tax_rate,
            "nopat": nopat,
            **ratios,
            "unavailable_metrics": unavailable_metrics(ratios),
        })

    warnings = [
        "ROIC uses an approximate definition of invested capital.",
        "Missing financial observations are not treated as zero.",
    ]
    reasons = {
        "gross_margin_pct": "requires comparable consolidated gross profit and revenue",
        "operating_margin_pct": "requires comparable consolidated operating income and revenue",
        "net_margin_pct": "requires comparable net income and revenue",
        "roe_pct": "requires net income and positive average equity",
        "roic_pct": "requires operating income, a valid tax rate and positive average invested capital",
    }
    for metric, reason in reasons.items():
        dates = [row["period_end"] for row in observations if row[metric] is None]
        if dates:
            warnings.append(f"{metric}: N/A for {', '.join(dates)}; {reason}.")
    return build_response(data, limit, observations, warnings, _METRICS)
