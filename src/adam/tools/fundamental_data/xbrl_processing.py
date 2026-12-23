"""Extract and process financial observations from XBRL company facts."""

from datetime import date, timedelta
from math import isfinite

from adam.tools.fundamental_data.financial_metrics import FINANCIAL_METRICS

_ANNUAL_FORMS = frozenset({"10-K", "10-K/A"})
_QUARTERLY_FORMS = frozenset({"10-Q", "10-Q/A"})
_PERIODIC_FORMS = _ANNUAL_FORMS | _QUARTERLY_FORMS

_PERIOD_DURATION_RANGES = {
    "annual": (350, 380),
    "quarterly": (80, 100),
}

_CUMULATIVE_DURATION_RANGES = (
    (170, 200),
    (260, 290),
)


def extract_financial_fact(
    company_facts: dict,
    tag: str,
    unit: str = "USD",
    taxonomy: str = "us-gaap",
) -> list[dict]:
    """Extract financial observations for a specific XBRL concept.

    Navigates the SEC Company Facts structure to retrieve historical
    observations associated with the selected taxonomy, concept,
    and reporting unit.

    Args:
        company_facts: Company Facts document retrieved from SEC EDGAR.
        tag: XBRL concept identifier, such as NetIncomeLoss or Assets.
        unit: Reporting unit, such as USD, shares, or USD/shares.
        taxonomy: XBRL taxonomy containing the requested concept.

    Returns:
        Raw financial observations, or an empty list if the requested
        taxonomy, concept, or reporting unit is unavailable.
    """
    facts = company_facts.get("facts", {})
    taxonomy_data = facts.get(taxonomy, {})
    tag_data = taxonomy_data.get(tag, {})
    units = tag_data.get("units", {})

    return units.get(unit, [])


def _deduplicate_financial_observations(
    observations: list[dict],
) -> list[dict]:
    """Remove repeated observations for identical financial periods.

    Financial values for the same reporting period may appear in
    multiple SEC filings. Observations are identified by their start
    and end dates, retaining the most recently filed record to account
    for potential revisions and restatements.

    Point-in-time observations are identified by their end date alone.

    Args:
        observations: Raw financial observations for a single
            XBRL concept and reporting unit.

    Returns:
        Deduplicated observations without guaranteed chronological
        ordering.
    """
    unique_observations = {}

    for observation in observations:
        key = (observation.get("start"), observation["end"])

        if (
            key not in unique_observations
            or observation.get("filed", "")
            > unique_observations[key].get("filed", "")
        ):
            unique_observations[key] = observation

    return list(unique_observations.values())


def filter_financial_observations(
    observations: list[dict],
    period: str = "annual",
    limit: int = 10,
    period_ends: set[str] | None = None,
) -> list[dict]:
    """Select reported financial observations for a given reporting period.

    Filters observations by SEC filing type and reporting period
    duration. Quarterly observations may originate from both annual
    and quarterly filings, provided they represent a standalone
    fiscal quarter.

    Point-in-time observations, such as balance sheet values, are
    selected using explicitly provided reporting dates.

    Duplicate observations are removed, retaining the most recently
    filed record for each financial period.

    This function does not derive quarterly values from cumulative
    financial data or guarantee a continuous reporting history.

    Args:
        observations: Raw observations for a single XBRL concept
            and reporting unit.
        period: Reporting frequency, either annual or quarterly.
        limit: Maximum number of recent observations to return.
        period_ends: Optional set of reporting end dates in
            YYYY-MM-DD format. Required for selecting point-in-time
            observations.

    Returns:
        Selected financial observations ordered from oldest to newest.
        Fewer observations may be returned if matching data is
        unavailable.

    Raises:
        ValueError: If the reporting period is unsupported, the
            limit is not positive, or observation dates are invalid.
    """
    if period not in _PERIOD_DURATION_RANGES:
        raise ValueError(f"Unsupported reporting period: {period}")

    if limit <= 0:
        raise ValueError("Limit must be positive.")

    min_days, max_days = _PERIOD_DURATION_RANGES[period]

    allowed_forms = (
        _PERIODIC_FORMS
        if period == "quarterly" or period_ends is not None
        else _ANNUAL_FORMS
    )

    period_observations = []

    for observation in observations:
        if observation.get("form") not in allowed_forms:
            continue

        if not observation.get("end"):
            continue

        if period_ends is not None and observation["end"] not in period_ends:
            continue

        # Select point-in-time facts using explicit reporting dates.
        if not observation.get("start"):
            if period_ends is not None:
                period_observations.append(observation)

            continue

        start = date.fromisoformat(observation["start"])
        end = date.fromisoformat(observation["end"])

        duration = (end - start).days + 1

        if min_days <= duration <= max_days:
            period_observations.append(observation)

    unique_observations = _deduplicate_financial_observations(
        period_observations
    )

    sorted_observations = sorted(
        unique_observations,
        key=lambda observation: observation["end"],
    )

    return sorted_observations[-limit:]


def derive_quarterly_observations(
    observations: list[dict],
) -> list[dict]:
    """Obtain standalone quarterly values for additive financial concepts.

    Retains directly reported quarterly observations and derives
    missing quarters from cumulative financial data and preceding
    contiguous reporting periods.

    Directly reported values take precedence over derived values.
    Ambiguous quarterly periods and conflicting derivation results
    are excluded rather than resolved arbitrarily.

    This function assumes that observations represent the same
    XBRL concept, reporting unit, and comparable accounting basis.
    It must not be used for non-additive or point-in-time concepts.

    Args:
        observations: Raw financial observations for a single
            additive XBRL concept and reporting unit.

    Returns:
        Quarterly observations ordered from oldest to newest.
        Derived observations include the source records used
        in the calculation. The resulting history may be incomplete.
    """
    quarter_min, quarter_max = _PERIOD_DURATION_RANGES["quarterly"]

    period_ranges = (
        _PERIOD_DURATION_RANGES["quarterly"],
        *_CUMULATIVE_DURATION_RANGES,
        _PERIOD_DURATION_RANGES["annual"],
    )

    valid_observations = [
        observation
        for observation in observations
        if observation.get("form") in _PERIODIC_FORMS
        and observation.get("start")
        and observation.get("end")
    ]

    unique_observations = _deduplicate_financial_observations(
        valid_observations
    )

    periods_by_start = {}
    reported_by_end = {}
    cumulative_observations = []

    # Classify observations by the number of fiscal quarters covered.
    for observation in unique_observations:
        start = date.fromisoformat(observation["start"])
        end = date.fromisoformat(observation["end"])
        duration = (end - start).days + 1

        for count, (min_days, max_days) in enumerate(
            period_ranges, start=1
        ):
            if min_days <= duration <= max_days:
                periods_by_start.setdefault(start, []).append(
                    (end, count, observation)
                )

                if count == 1:
                    reported_by_end.setdefault(end, []).append(
                        observation
                    )
                else:
                    cumulative_observations.append(
                        (start, end, count, observation)
                    )

                break

    # Retain unambiguous directly reported quarterly values.
    results = {
        end: {**records[0], "derived": False}
        for end, records in reported_by_end.items()
        if len(records) == 1
    }

    derived_by_end = {}

    for start, end, count, current in cumulative_observations:
        # Never replace a directly reported quarter.
        if end in reported_by_end:
            continue

        target = count - 1

        # Find preceding periods that share the cumulative start date.
        prefixes = [
            (previous_end, previous_count, [record])
            for previous_end, previous_count, record
            in periods_by_start[start]
            if previous_count <= target
            and (
                previous_count != 1
                or len(reported_by_end[previous_end]) == 1
            )
        ]

        while prefixes:
            previous_end, covered, sources = prefixes.pop()

            if covered == target:
                duration = (end - previous_end).days

                if quarter_min <= duration <= quarter_max:
                    quarter_start = previous_end + timedelta(days=1)
                    source_records = [*sources, current]

                    derived_by_end.setdefault(end, []).append({
                        "start": quarter_start.isoformat(),
                        "end": end.isoformat(),
                        "val": current["val"] - sum(
                            source["val"] for source in sources
                        ),
                        "filed": max(
                            source["filed"]
                            for source in source_records
                        ),
                        "derived": True,
                        "sources": source_records,
                    })

                continue

            # Extend the preceding period using contiguous quarters.
            next_start = previous_end + timedelta(days=1)

            for next_end, next_count, record in periods_by_start.get(
                next_start, []
            ):
                if (
                    next_count == 1
                    and next_end < end
                    and len(reported_by_end[next_end]) == 1
                ):
                    prefixes.append(
                        (next_end, covered + 1, [*sources, record])
                    )

    # Accept derived values only when all available calculations agree.
    for end, candidates in derived_by_end.items():
        distinct_values = {
            (observation["start"], observation["val"])
            for observation in candidates
        }

        if len(distinct_values) == 1:
            results[end] = min(
                candidates,
                key=lambda observation: len(observation["sources"]),
            )

    return [results[end] for end in sorted(results)]


def get_reporting_period_ends(
    company_facts: dict,
    period: str = "annual",
) -> set[str]:
    """Infer fiscal reporting dates from core financial observations.

    Uses revenue, net income, and operating cash flow concepts
    to identify reporting dates without additional SEC requests.

    Args:
        company_facts: SEC Company Facts document.
        period: Reporting frequency, either annual or quarterly.

    Returns:
        Known reporting end dates in YYYY-MM-DD format.
        The inferred fiscal calendar may be incomplete.

    Raises:
        ValueError: If the reporting period is unsupported.
    """
    if period not in _PERIOD_DURATION_RANGES:
        raise ValueError(f"Unsupported reporting period: {period}")

    if period == "annual":
        allowed_forms = _ANNUAL_FORMS
        duration_ranges = (_PERIOD_DURATION_RANGES["annual"],)
    else:
        allowed_forms = _PERIODIC_FORMS
        duration_ranges = (
            _PERIOD_DURATION_RANGES["quarterly"],
            *_CUMULATIVE_DURATION_RANGES,
            _PERIOD_DURATION_RANGES["annual"],
        )

    period_ends = set()

    for metric in ("revenue", "net_income", "operating_cash_flow"):
        definition = FINANCIAL_METRICS[metric]

        for tag in (definition.tag, *definition.fallback_tags):
            observations = extract_financial_fact(
                company_facts,
                tag=tag,
                unit=definition.unit,
                taxonomy=definition.taxonomy,
            )

            for observation in observations:
                if (
                    observation.get("form") not in allowed_forms
                    or not observation.get("start")
                    or not observation.get("end")
                ):
                    continue

                start = date.fromisoformat(observation["start"])
                end = date.fromisoformat(observation["end"])
                duration = (end - start).days + 1

                if any(
                    minimum <= duration <= maximum
                    for minimum, maximum in duration_ranges
                ):
                    period_ends.add(observation["end"])

    return period_ends


def _gross_profit_fallback(company_facts, period, expected_ends):
    """Derive gross profit only from matching, unambiguous reported facts.

    Keep the selected revenue series as the reference. Never combine amounts
    from different accessions, even if their fiscal dates happen to match.
    Cumulative-to-quarter derivations are intentionally not used here.
    """
    if not expected_ends:
        return {}

    revenue = process_financial_metric(
        company_facts, "revenue", period, limit=len(expected_ends),
        period_end=next(iter(expected_ends)), reporting_ends=expected_ends,
    )
    cost_tags = ("CostOfRevenue", "CostOfGoodsAndServicesSold")
    costs = {
        tag: extract_financial_fact(company_facts, tag)
        for tag in cost_tags
    }

    def context(row):
        return tuple(row.get(key) for key in ("accn", "start", "end", "form", "filed"))

    def valid_number(value):
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and isfinite(value))

    results = {}
    for row in revenue["observations"]:
        key = context(row)
        tag = row["xbrl_tag"]
        if (row["end"] not in expected_ends or row.get("derived")
                or not all(key) or not valid_number(row.get("val"))
                or row["val"] <= 0):
            continue
        # The source itself must be unambiguous, not just the deduplicated
        # result. Conflicting revenue concepts in this filing are unsafe too.
        revenue_definition = FINANCIAL_METRICS["revenue"]
        matching_revenues = [
            item.get("val")
            for candidate in (revenue_definition.tag, *revenue_definition.fallback_tags)
            for item in extract_financial_fact(company_facts, candidate)
            if context(item) == key
        ]
        if (not matching_revenues or any(not valid_number(v) or v != row["val"]
                                         for v in matching_revenues)):
            continue
        matches = [
            {**item, "xbrl_tag": cost_tag}
            for cost_tag, observations in costs.items()
            for item in observations if context(item) == key
        ]
        if not matches or any(not valid_number(m.get("val")) or m["val"] < 0
                              for m in matches):
            continue
        if len({m["val"] for m in matches}) != 1:
            continue
        cost = matches[0]
        results[row["end"]] = {
            **row, "val": row["val"] - cost["val"], "derived": True,
            "xbrl_tag": None, "calculation": "revenue_minus_cost_of_revenue",
            "sources": [{**row, "xbrl_tag": tag}, cost],
        }
    return results


def process_financial_metric(
    company_facts: dict,
    metric: str,
    period: str = "annual",
    limit: int = 10,
    period_end: str | None = None,
    reporting_ends: set[str] | None = None,
) -> dict:
    """Retrieve and process observations for a defined financial metric.

    Selects the appropriate processing method based on the metric
    type. Alternative XBRL concepts are considered when the primary
    concept has no unambiguous observation for a requested period.

    Preserves source metadata and reports missing or ambiguous
    observations without substituting unavailable values with zeros.

    Args:
        company_facts: SEC Company Facts document.
        metric: Financial metric defined in FINANCIAL_METRICS.
        period: Reporting frequency, either annual or quarterly.
        limit: Maximum number of recent reporting periods.
        period_end: Optional exact observation end date.
        reporting_ends: Previously inferred fiscal reporting dates.

    Returns:
        Financial observations, metric metadata, missing reporting
        dates, and relevant warnings.

    Raises:
        ValueError: If the metric, period, limit, or date is invalid.
    """
    if metric not in FINANCIAL_METRICS:
        raise ValueError(f"Unsupported financial metric: {metric}")

    if period not in _PERIOD_DURATION_RANGES:
        raise ValueError(f"Unsupported reporting period: {period}")

    if limit <= 0:
        raise ValueError("Limit must be positive.")

    if period_end is not None:
        if date.fromisoformat(period_end).isoformat() != period_end:
            raise ValueError("period_end must use YYYY-MM-DD format.")

    definition = FINANCIAL_METRICS[metric]

    warnings = []
    candidates_by_tag = {}
    expected_ends = set()

    is_share_count = metric == "shares_outstanding"

    if not is_share_count:
        if reporting_ends is None:
            reporting_ends = get_reporting_period_ends(
                company_facts, period
            )

        if not reporting_ends:
            warnings.append(
                "Fiscal reporting dates could not be inferred."
            )

    for tag in (definition.tag, *definition.fallback_tags):
        observations = extract_financial_fact(
            company_facts,
            tag=tag,
            unit=definition.unit,
            taxonomy=definition.taxonomy,
        )

        if not observations:
            continue

        if is_share_count:
            allowed_forms = (
                _ANNUAL_FORMS
                if period == "annual"
                else _PERIODIC_FORMS
            )

            records = [
                observation
                for observation in observations
                if observation.get("form") in allowed_forms
                and observation.get("end")
                and not observation.get("start")
            ]

            records = sorted(
                _deduplicate_financial_observations(records),
                key=lambda observation: observation["end"],
            )

        elif definition.metric_type == "instant":
            records = filter_financial_observations(
                observations,
                period=period,
                limit=len(observations),
                period_ends=reporting_ends,
            )

        elif (
            definition.metric_type == "additive"
            and period == "quarterly"
        ):
            records = derive_quarterly_observations(observations)

        else:
            records = filter_financial_observations(
                observations,
                period=period,
                limit=len(observations),
            )

        if records:
            candidates_by_tag[tag] = records

    # Determine the requested calendar once, across all alternative concepts.
    # A legacy tag with a few old observations must not hide newer filings.
    available_ends = (set() if is_share_count else reporting_ends or set()) | {
        record["end"]
        for records in candidates_by_tag.values()
        for record in records
    }
    expected_ends = (
        {period_end} if period_end is not None
        else set(sorted(available_ends)[-limit:])
    )
    results_by_end = {}
    selected_tags = set()
    ambiguous_ends = set()

    for tag, records in candidates_by_tag.items():
        by_end = {}
        for record in records:
            if record["end"] in expected_ends:
                by_end.setdefault(record["end"], []).append(record)

        for end, matches in by_end.items():
            if end in results_by_end or end in ambiguous_ends:
                continue
            if len(matches) != 1:
                ambiguous_ends.add(end)
                continue
            results_by_end[end] = {**matches[0], "xbrl_tag": tag}
            selected_tags.add(tag)

    derived_gross_profit = False
    if metric == "gross_profit":
        missing = expected_ends - results_by_end.keys() - ambiguous_ends
        # Request each missing date independently: the set can be noncontiguous.
        # The helper uses the latest comparable reference filing for each date.
        for end in sorted(missing):
            recovered = _gross_profit_fallback(company_facts, period, {end})
            if end in recovered:
                results_by_end[end] = recovered[end]
                derived_gross_profit = True
        if derived_gross_profit:
            warnings.append(
                "Missing gross profit calculated as reported revenue minus cost "
                "of revenue in the same filing and fiscal period; see sources."
            )

    results = [results_by_end[end] for end in sorted(results_by_end)]
    selected_tag = next(iter(selected_tags)) if len(selected_tags) == 1 and not derived_gross_profit else None
    if len(selected_tags) > 1:
        warnings.append(
            "Multiple XBRL concepts used across periods; check comparability "
            "before interpreting historical growth. See each observation's xbrl_tag."
        )
    for tag in (definition.tag, *definition.fallback_tags):
        if tag in selected_tags and tag != definition.tag:
            warnings.append(
                f"Alternative XBRL concept used: {tag}. "
                "Economic equivalence to the primary concept has not been established."
            )
    if ambiguous_ends:
        warnings.append("Ambiguous financial observations excluded.")

    missing_period_ends = sorted(
        expected_ends - {record["end"] for record in results}
    )

    if missing_period_ends:
        warnings.append("Missing financial reporting periods.")

    if not results:
        warnings.append("No matching financial observations available.")
    elif period_end is None and len(results) < limit:
        warnings.append("Incomplete financial history.")

    if metric in {"diluted_eps", "shares_outstanding"}:
        warnings.append(
            "Historical values may not be comparable across stock splits."
        )

    if is_share_count:
        warnings.append(
            "Share count dates may differ from fiscal period ends "
            "and may not represent all share classes."
        )

    return {
        "metric": metric,
        "description": definition.description,
        "xbrl_tag": selected_tag,
        "xbrl_tags": [tag for tag in candidates_by_tag if tag in selected_tags],
        "taxonomy": definition.taxonomy,
        "unit": definition.unit,
        "metric_type": definition.metric_type,
        "period": period,
        "requested_period_end": period_end,
        "observation_count": len(results),
        "observations": results,
        "missing_period_ends": missing_period_ends,
        "warnings": warnings,
    }