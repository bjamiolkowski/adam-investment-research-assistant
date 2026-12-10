"""Extract and process financial observations from XBRL company facts."""

from datetime import date, timedelta

_ANNUAL_FORMS = frozenset({"10-K", "10-K/A"})
_QUARTERLY_FORMS = frozenset({"10-Q", "10-Q/A"})
_PERIODIC_FORMS = _ANNUAL_FORMS | _QUARTERLY_FORMS

_PERIOD_DURATION_RANGES = {
    "annual": (350, 380),
    "quarterly": (80, 100),
}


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
        (170, 200),
        (260, 290),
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