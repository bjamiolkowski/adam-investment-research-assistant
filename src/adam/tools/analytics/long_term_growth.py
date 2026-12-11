"""Historical financial growth analysis."""

from datetime import date

from adam.tools.analytics.common import build_response, unavailable_metrics
from adam.tools.analytics.earnings_quality import analyze_earnings_quality

_METRICS = ("revenue", "net_income", "free_cash_flow")


def _consecutive_years(first: dict, second: dict) -> bool:
    days = (
        date.fromisoformat(second["period_end"])
        - date.fromisoformat(first["period_end"])
    ).days
    return 350 <= days <= 380


def _growth(previous: float | None, current: float | None) -> float | None:
    if previous is None or previous <= 0 or current is None:
        return None
    return (current / previous - 1) * 100


def analyze_long_term_growth(ticker: str, limit: int = 10) -> dict:
    """Analyze annual revenue, net income and free cash flow growth.

    Args:
        ticker: Company stock ticker.
        limit: Number of completed fiscal years to analyze (at least two).

    Returns:
        Annual historical growth rates, compound annual growth rates
        (CAGR), fiscal period dates, and data limitations.
    """
    if limit < 2:
        raise ValueError("At least two fiscal years are required.")

    data = analyze_earnings_quality(ticker, limit)
    rows = data["observations"]
    observations = []
    warnings = [
        *data["warnings"],
        "Annual growth requires consecutive fiscal periods and "
        "a positive starting value.",
        "Historical growth rates are not forecasts.",
    ]

    previous = None
    for row in rows:
        growth = {
            f"{metric}_growth_pct": (
                _growth(previous[metric], row[metric])
                if previous is not None
                and _consecutive_years(previous, row)
                else None
            )
            for metric in _METRICS
        }

        observations.append({
            "period_end": row["period_end"],
            **{metric: row[metric] for metric in _METRICS},
            **growth,
            "unavailable_metrics": unavailable_metrics(growth),
        })
        previous = row

    periods = len(rows) - 1
    consecutive = periods > 0 and all(
        _consecutive_years(first, second)
        for first, second in zip(rows, rows[1:])
    )

    cagr = dict.fromkeys(_METRICS)
    if consecutive:
        for metric in _METRICS:
            first, last = rows[0][metric], rows[-1][metric]
            if (
                first is not None and first > 0
                and last is not None and last > 0
            ):
                cagr[metric] = ((last / first) ** (1 / periods) - 1) * 100

    if not consecutive:
        warnings.append(
            "CAGR requires at least two consecutive annual observations."
        )

    return {
        **build_response(data, limit, observations, warnings),
        "cagr_pct": cagr,
        "cagr_start_period": rows[0]["period_end"] if rows else None,
        "cagr_end_period": rows[-1]["period_end"] if rows else None,
        "cagr_years": periods if consecutive else None,
    }
