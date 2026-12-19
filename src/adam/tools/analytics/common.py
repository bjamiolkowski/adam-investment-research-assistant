"""Shared financial data preparation and response helpers."""

from collections.abc import Iterable
from math import isfinite

import httpx

from adam.tools.fundamental_data.balance_sheet import recover_annual_balance_inputs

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

    if "debt_and_capital_lease_obligations" in facts:
        data = _recover_debt_inputs(data, facts, limit + extra_periods)
    return data, facts


_DEBT_COMPONENTS = ("debt_current", "short_term_borrowings",
                    "long_term_debt_current", "long_term_debt_noncurrent")
_AGGREGATE_DEBT = "debt_and_capital_lease_obligations"


def debt_at(facts, end):
    """Use the existing debt definition first, then a reported full aggregate."""
    total = calculate_total_debt(**{key: value(facts, key, end) for key in _DEBT_COMPONENTS})
    if total is not None:
        return total
    aggregate = value(facts, _AGGREGATE_DEBT, end)
    if isinstance(aggregate, (int, float)) and isfinite(aggregate) and aggregate >= 0:
        return aggregate
    return None


def _recover_debt_inputs(data, facts, limit):
    """Supplement missing annual debt/cash inputs from verified balance sheets."""
    data = dict(data)
    warnings, filings = [], {}
    fundamentals = data["fundamentals"]
    cik = str(data.get("cik") or "")
    ends = period_ends(facts, facts.keys(), limit)
    anchors = {
        key: {row["end"]: row.get("val")
              for row in fundamentals.get(key, {}).get("observations", [])}
        for key in ("total_assets", "total_liabilities")
    }
    requests = {}
    for end in ends:
        missing = []
        if debt_at(facts, end) is None:
            missing.append(_AGGREGATE_DEBT)
        if value(facts, "cash_and_equivalents", end) is None:
            missing.append("cash_and_equivalents")
        if missing and all(anchors[key].get(end) is not None for key in anchors):
            requests[end] = {"metrics": missing, "assets": anchors["total_assets"][end],
                             "liabilities": anchors["total_liabilities"][end]}
    if requests and cik.isdigit() and 0 < int(cik) <= 9999999999:
        try:
            recovered, retrieval_warnings = recover_annual_balance_inputs(cik.zfill(10), requests)
            warnings.extend(retrieval_warnings)
            for metric, observations in recovered.items():
                for end, observation in observations.items():
                    if metric not in requests.get(end, {}).get("metrics", []):
                        continue
                    if value(facts, metric, end) is not None:
                        continue
                    facts[metric][end] = observation
                    filing = observation["filing"]
                    filings[filing["accession_number"]] = filing
                    warnings.append(
                        f"{metric}: {end} recovered from a reconciled SEC annual balance sheet "
                        f"({filing['accession_number']})."
                    )
        except (httpx.HTTPError, ValueError, TypeError, KeyError) as error:
            warnings.append(f"SEC balance-sheet fallback unavailable ({type(error).__name__}).")
    for end in ends:
        conventional = calculate_total_debt(
            **{key: value(facts, key, end) for key in _DEBT_COMPONENTS})
        if conventional is None and debt_at(facts, end) is not None:
            warnings.append(
                f"Total debt at {end} uses reported DebtAndCapitalLeaseObligations "
                "(includes reported lease obligations); comparability to debt-only periods is limited."
            )
    data["financial_input_filings"] = list(filings.values())
    data["balance_sheet_warnings"] = warnings
    return data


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
    warnings = [*warnings, *data.get("balance_sheet_warnings", [])]

    if len(observations) < limit:
        warnings.append(
            "Fewer fiscal periods were available than requested."
        )

    for metric in metrics:
        metric_data = data["fundamentals"].get(metric, {})
        # The aggregate is an optional alternative to standard debt components.
        if metric == _AGGREGATE_DEBT and not metric_data.get("observations"):
            continue
        warnings.extend(
            f"{metric} (Company Facts): {warning}"
            for warning in metric_data.get("warnings", [])
        )

    return {
        "ticker": data["ticker"],
        "cik": data.get("cik"),
        "financial_input_filings": data.get("financial_input_filings", []),
        "company_name": data["company_name"],
        "period": "annual",
        "currency": "USD",
        "source": data["source"],
        "requested_periods": limit,
        "observation_count": len(observations),
        "observations": observations,
        "warnings": list(dict.fromkeys(warnings)),
    }
