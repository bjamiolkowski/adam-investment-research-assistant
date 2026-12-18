"""Shared financial data preparation and response helpers."""

from collections.abc import Iterable

from adam.tools.fundamental_data.fundamental_data_tools import (
    get_company_fundamentals,
)


def get_annual_facts(
    ticker: str,
    limit: int,
    metrics: tuple[str, ...],
    *,
    extra_periods: int = 0,
) -> tuple[dict, dict]:
    """Retrieve annual financial facts indexed by fiscal period end."""
    if limit < 1:
        raise ValueError("Limit must be greater than zero.")

    data = get_company_fundamentals.invoke({
        "ticker": ticker,
        "period": "annual",
        "limit": limit + extra_periods,
    })

    fundamentals = data["fundamentals"]
    facts = {
        metric: {
            observation["end"]: observation
            for observation in fundamentals.get(metric, {}).get(
                "observations", []
            )
        }
        for metric in metrics
    }

    return data, facts


def period_ends(
    facts: dict,
    metrics: Iterable[str],
    limit: int,
) -> list[str]:
    """Return the latest requested fiscal period ends in ascending order."""
    return sorted({
        end for metric in metrics for end in facts[metric]
    })[-limit:]


def value(
    facts: dict,
    metric: str,
    end: str | None,
) -> float | None:
    """Return a reported value without substituting missing data."""
    return facts[metric].get(end, {}).get("val")


def aligned_value(
    facts: dict,
    metric: str,
    end: str,
    reference: dict,
    warnings: list[str] | None = None,
) -> float | None:
    """Return a flow value only when its fiscal period matches."""
    observation = facts[metric].get(end)

    if observation is None:
        return None

    if (
        not reference.get("start")
        or observation.get("start") != reference["start"]
    ):
        if warnings is not None:
            warnings.append(
                f"{metric}: incompatible fiscal period ending {end}."
            )
        return None

    return observation.get("val")


def calculate_total_debt(
    *,
    debt_current: int | float | None,
    short_term_borrowings: int | float | None,
    long_term_debt_current: int | float | None,
    long_term_debt_noncurrent: int | float | None,
) -> int | float | None:
    """Calculate total debt from non-overlapping reported components."""
    if debt_current is not None:
        if long_term_debt_noncurrent is None:
            return None
        return debt_current + long_term_debt_noncurrent

    components = (
        short_term_borrowings,
        long_term_debt_current,
        long_term_debt_noncurrent,
    )
    if any(value is None for value in components):
        return None

    return sum(components)


def ratio(
    numerator: float | None,
    denominator: float | None,
) -> float | None:
    """Calculate a ratio when both inputs and a positive base exist."""
    if numerator is None or denominator is None or denominator <= 0:
        return None

    return numerator / denominator


def percentage(
    numerator: float | None,
    denominator: float | None,
) -> float | None:
    """Calculate a percentage with a positive denominator."""
    result = ratio(numerator, denominator)
    return result * 100 if result is not None else None


def unavailable_metrics(metrics: dict) -> list[str]:
    """Identify calculated metrics that could not be established."""
    return [name for name, result in metrics.items() if result is None]


def build_response(
    data: dict,
    limit: int,
    observations: list[dict],
    warnings: list[str],
    metrics: Iterable[str] = (),
) -> dict:
    """Build a consistent annual analysis response."""
    warnings = list(warnings)

    if len(observations) < limit:
        warnings.append(
            "Fewer fiscal periods were available than requested."
        )

    for metric in metrics:
        metric_data = data["fundamentals"].get(metric, {})
        warnings.extend(
            f"{metric}: {warning}"
            for warning in metric_data.get("warnings", [])
        )

    return {
        "ticker": data["ticker"],
        "company_name": data["company_name"],
        "period": "annual",
        "currency": "USD",
        "source": data["source"],
        "requested_periods": limit,
        "observation_count": len(observations),
        "observations": observations,
        "warnings": list(dict.fromkeys(warnings)),
    }
