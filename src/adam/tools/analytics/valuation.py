"""Equity discounted cash flow valuation."""

import re
from copy import deepcopy
from datetime import date, timedelta
from math import isfinite
from statistics import median

import httpx

from adam.clients.sec_edgar_client import (
    download_filing, get_company_facts, get_company_submissions, resolve_cik_from_ticker,
)
from adam.tools.analytics.share_basis import normalize, resolve_share_basis
from adam.tools.fundamental_data.fundamental_data_tools import get_company_fundamentals
from adam.tools.fundamental_data.financial_metrics import FINANCIAL_METRICS
from adam.tools.fundamental_data.xbrl_processing import derive_quarterly_observations, extract_financial_fact
from adam.tools.market_data.market_data_tools import get_market_quote


def _validate_assumptions(
    growth_rate: float,
    discount_rate: float,
    terminal_growth_rate: float,
    years: int,
) -> None:
    if not all(
        isfinite(rate)
        for rate in (growth_rate, discount_rate, terminal_growth_rate)
    ):
        raise ValueError("Valuation rates must be finite.")
    if growth_rate <= -1 or terminal_growth_rate <= -1:
        raise ValueError("Growth rates must be greater than -1.")
    if discount_rate <= 0 or discount_rate <= terminal_growth_rate:
        raise ValueError(
            "Cost of equity must be positive and exceed terminal growth."
        )
    if (
        not isinstance(years, int)
        or isinstance(years, bool)
        or not 1 <= years <= 50
    ):
        raise ValueError("Forecast years must be an integer from 1 to 50.")


def calculate_intrinsic_value(
    base_cash_flow: float,
    shares_outstanding: float,
    growth_rate: float,
    discount_rate: float,
    terminal_growth_rate: float,
    years: int = 10,
    market_price: float | None = None,
    fade_growth: bool = False,
    recovery_cash_flow: float | None = None,
    recovery_years: int = 5,
) -> dict:
    """Estimate equity intrinsic value using a two-stage DCF.

    Args:
        base_cash_flow: Annual cash flow to equity, or an explicitly
            identified proxy. Nonpositive only with an explicit recovery scenario.
        shares_outstanding: Positive number of outstanding shares.
        growth_rate: Annual forecast cash flow growth as a decimal.
        discount_rate: Cost of equity as a positive decimal.
        terminal_growth_rate: Perpetual growth as a decimal, below
            the discount rate.
        years: Number of forecast years, between 1 and 50.
        market_price: Optional positive price per share, in the same
            currency and share basis as the valuation.
        fade_growth: Linearly converge from initial growth to terminal
            growth by the last forecast year (constant growth if false).
        recovery_cash_flow: Optional positive cash flow target for a
            nonpositive starting cash flow, in the same currency.
        recovery_years: Years to reach the target, at least two; the
            first forecast year retains the starting cash flow.

    Returns:
        Present values of cash flows and terminal value, estimated
        equity value per share, margin of safety, and assumptions.
    """
    _validate_assumptions(
        growth_rate, discount_rate, terminal_growth_rate, years
    )
    recovery = recovery_cash_flow is not None
    if not isfinite(base_cash_flow) or (base_cash_flow <= 0 and not recovery):
        raise ValueError("Base cash flow must be finite and positive unless a recovery scenario is supplied.")
    if recovery and (
        base_cash_flow > 0 or not isfinite(recovery_cash_flow)
        or recovery_cash_flow <= 0 or not isinstance(recovery_years, int)
        or isinstance(recovery_years, bool) or not 2 <= recovery_years < years
    ):
        raise ValueError("A recovery scenario requires nonpositive starting cash flow, a positive target and 2 or more recovery years followed by at least one growth year.")
    if not isfinite(shares_outstanding) or shares_outstanding <= 0:
        raise ValueError("Shares outstanding must be finite and positive.")
    if market_price is not None and (
        not isfinite(market_price) or market_price <= 0
    ):
        raise ValueError("Market price must be finite and positive.")

    cash_flow = base_cash_flow
    pv_cash_flows = 0.0
    discount_factor = 1.0

    growth_years = years - recovery_years if recovery else years
    growth_schedule = [
        ((1 - i / (growth_years - 1)) * growth_rate + i / (growth_years - 1) * terminal_growth_rate)
        if fade_growth and growth_years > 1 else growth_rate
        for i in range(growth_years)
    ]
    if recovery:
        growth_schedule = [None] * recovery_years + growth_schedule
    forecast = []
    for i, annual_growth in enumerate(growth_schedule):
        if recovery and i < recovery_years:
            fraction = i / (recovery_years - 1)
            cash_flow = (1 - fraction) * base_cash_flow + fraction * recovery_cash_flow
        else:
            cash_flow *= 1 + annual_growth
        forecast.append(cash_flow)
        discount_factor /= 1 + discount_rate
        pv_cash_flows += cash_flow * discount_factor
    if not isfinite(cash_flow) or cash_flow <= 0:
        raise ValueError("Terminal cash flow must be finite and positive.")

    terminal_value = (
        cash_flow * (1 + terminal_growth_rate)
        / (discount_rate - terminal_growth_rate)
    )
    pv_terminal_value = terminal_value * discount_factor
    equity_value = pv_cash_flows + pv_terminal_value
    intrinsic_value = equity_value / shares_outstanding

    if not all(
        isfinite(number) and number > 0
        for number in (equity_value, intrinsic_value)
    ):
        raise ValueError(
            "Valuation produced a non-finite or nonpositive value."
        )

    margin_of_safety = (
        (1 - market_price / intrinsic_value) * 100
        if market_price is not None else None
    )
    if margin_of_safety is not None and not isfinite(margin_of_safety):
        raise ValueError("Margin of safety is not finite.")

    return {
        "method": "equity_dcf",
        "assumptions": {
            "base_cash_flow": base_cash_flow,
            "shares_outstanding": shares_outstanding,
            "growth_rate": growth_rate,
            "discount_rate": discount_rate,
            "terminal_growth_rate": terminal_growth_rate,
            "years": years,
            "growth_schedule": growth_schedule,
            "fade_growth": fade_growth,
            **({"recovery_cash_flow": recovery_cash_flow, "recovery_years": recovery_years,
                "forecast_cash_flows": forecast} if recovery else {}),
        },
        "pv_forecast_cash_flows": pv_cash_flows,
        "terminal_value": terminal_value,
        "pv_terminal_value": pv_terminal_value,
        "terminal_value_share_pct": pv_terminal_value / equity_value * 100,
        "intrinsic_equity_value": equity_value,
        "intrinsic_value_per_share": intrinsic_value,
        "market_price": market_price,
        "margin_of_safety_pct": margin_of_safety,
        "warnings": [
            "The estimate depends on supplied cash flow and discount "
            "rate assumptions; terminal growth is assumed perpetual.",
            "Margin of safety is measured relative to intrinsic value, "
            "not as a percentage of market price.",
            *(["Recovery from nonpositive cash flow is an explicit conditional scenario, not a forecast or an established reduction in maintenance CAPEX."] if recovery else []),
        ],
    }


# These are transparent ADAM scenario rules, not rates prescribed by Buffett.
_AUTO_GROWTH_CAP = 0.25
_AUTO_GROWTH_FLOOR = -0.10
_FLOW_METRICS = ("operating_cash_flow", "capital_expenditures", "revenue",
                 "stock_based_compensation", "depreciation", "depreciation_and_amortization",
                 "operating_income", "nonoperating_interest_income")


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value) else None


def _flow_rows(data, quarterly):
    """Align USD duration facts to the same start/end; preserve gaps and tags."""
    fundamentals = data["fundamentals"]
    facts = {}
    ends = set()
    for metric in _FLOW_METRICS:
        result = fundamentals.get(metric, {})
        facts[metric] = {r["end"]: r for r in result.get("observations", [])
                         if result.get("unit") == "USD"}
        if metric in _FLOW_METRICS[:3]:
            ends.update(facts[metric])
            ends.update(result.get("missing_period_ends", []))
    rows = []
    for end in sorted(ends):
        reference = facts["operating_cash_flow"].get(end, {})
        start = reference.get("start")
        if not start:
            rows.append({"period_end": end})
            continue
        days = (date.fromisoformat(end) - date.fromisoformat(start)).days + 1
        lo, hi = (80, 100) if quarterly else (350, 380)
        if not lo <= days <= hi:
            rows.append({"period_end": end})
            continue
        row = {"period_end": end, "period_start": start, "tags": {}}
        for metric in _FLOW_METRICS:
            fact = facts[metric].get(end, {})
            val = _number(fact.get("val")) if fact.get("start") == start else None
            if metric in ("capital_expenditures", "stock_based_compensation", "depreciation", "depreciation_and_amortization", "nonoperating_interest_income") and val is not None and val < 0:
                val = None
            row[metric] = val
            if val is not None:
                row["tags"][metric] = fact.get("xbrl_tag")
        ocf, capex = row["operating_cash_flow"], row["capital_expenditures"]
        row["free_cash_flow"] = ocf - capex if ocf is not None and capex is not None else None
        rows.append(row)
    return rows


def _contiguous(rows):
    return all(
        a.get("period_start") and b.get("period_start")
        and date.fromisoformat(a["period_end"]) + timedelta(days=1)
        == date.fromisoformat(b["period_start"])
        for a, b in zip(rows, rows[1:])
    )


def _comparable(rows, metrics):
    return all(
        all(row.get(metric) is not None and row.get("tags", {}).get(metric) for row in rows)
        and len({row["tags"][metric] for row in rows}) == 1
        for metric in metrics
    )


def _ttm(rows):
    last = rows[-4:]
    if len(last) != 4 or not _contiguous(last) or not _comparable(last, _FLOW_METRICS[:2]):
        return None
    duration = (date.fromisoformat(last[-1]["period_end"])
                - date.fromisoformat(last[0]["period_start"])).days + 1
    if not 350 <= duration <= 380:
        return None
    result = {"period_start": last[0]["period_start"], "period_end": last[-1]["period_end"], "tags": {}}
    for metric in _FLOW_METRICS:
        if _comparable(last, (metric,)):
            result[metric] = sum(row[metric] for row in last)
            result["tags"][metric] = last[0]["tags"][metric]
        else:
            result[metric] = None
    result["free_cash_flow"] = result["operating_cash_flow"] - result["capital_expenditures"]
    return result


def _recover_ttm_revenue(quarterly, company_facts):
    """Retry one complete SEC revenue concept on the exact cash flow periods.

    Do not splice unrelated concepts or replace conflicting selected values.
    """
    rows = _flow_rows(quarterly, True)[-4:]
    ttm = _ttm(rows)
    if not ttm or ttm.get("revenue") is not None:
        return quarterly
    definition = FINANCIAL_METRICS["revenue"]
    for tag in (definition.tag, *definition.fallback_tags):
        raw = extract_financial_fact(company_facts, tag, definition.unit, definition.taxonomy)
        observations = derive_quarterly_observations(raw)
        by_period = {(fact["start"], fact["end"]): fact for fact in observations}
        selected = []
        for row in rows:
            fact = by_period.get((row["period_start"], row["period_end"]))
            val = _number(fact.get("val")) if fact else None
            if (val is None or val <= 0
                    or (row.get("revenue") is not None and row["revenue"] != val)):
                break
            selected.append({**fact, "xbrl_tag": tag})
        if len(selected) != 4:
            continue
        revised = deepcopy(quarterly)
        old = revised["fundamentals"].get("revenue", {})
        revised["fundamentals"]["revenue"] = {
            **old, "unit": "USD", "observations": selected, "observation_count": 4,
            "missing_period_ends": [], "xbrl_tag": tag, "xbrl_tags": [tag],
            "warnings": [*old.get("warnings", []),
                         f"TTM revenue recovered using one consistent SEC concept ({tag}) on the exact cash flow periods."],
        }
        revised["revenue_recovery_tag"] = tag
        return revised
    return quarterly


def _investment_inputs(recent, current, operating):
    """Estimate physical investment intensity, not a causal return on capital.

    Use three aligned annual CAPEX/OCF and depreciation observations.
    Scaling a historical net investment burden to a bounded reference growth
    rate avoids dividing cash gains by tiny net CAPEX amounts. The reference
    is a scenario convention, not a measured productivity coefficient.
    """
    rows = recent[-3:]
    if len(rows) < 3 or not _contiguous(rows):
        return {"investment_model": "historical_intensity_fallback"}
    reference = (operating(rows[-1])/operating(rows[0]))**.5-1
    if (_comparable(rows, ("revenue",)) and all(row["revenue"] > 0 for row in rows)):
        reference = min(reference, (rows[-1]["revenue"]/rows[0]["revenue"])**.5-1)
    if not isfinite(reference) or reference < .05:
        return {"investment_model": "historical_intensity_fallback"}
    reference_growth = min(_AUTO_GROWTH_CAP, reference)
    for metric in ("depreciation", "depreciation_and_amortization"):
        if not _comparable(rows, (metric,)):
            continue
        ratios = [row[metric] / operating(row) for row in rows]
        same_current = _comparable([rows[-1], current], (metric,))
        if same_current:
            ratios.append(current[metric] / operating(current))
        maintenance = max(median(ratios[:3]), ratios[-1])
        net = [(row["capital_expenditures"]-row[metric])/operating(row) for row in rows]
        # Include all three observations. Do not select only positive years
        # or use a different depreciation concept to rescue the estimate.
        if (not all(isfinite(v) and v > 0 for v in net)
                or not isfinite(maintenance) or not 0 <= maintenance < 1):
            break
        low, middle, high = sorted(net)
        # Interpolated quartiles keep one exceptional investment year from
        # defining a complete downside or upside scenario.
        return {
            "investment_model": "growth_linked_intensity",
            "depreciation_metric": metric,
            "depreciation_observation": current[metric] if same_current else rows[-1][metric],
            "depreciation_period_end": current["period_end"] if same_current else rows[-1]["period_end"],
            "maintenance_capex_ratio": maintenance,
            "historical_net_capex_burdens": net,
            "net_capex_burdens": {"Bear": (middle+high)/2, "Base": middle, "Bull": (low+middle)/2},
            "investment_reference_historical_growth": reference,
            "investment_reference_growth": reference_growth,
            "investment_observation_periods": [row["period_end"] for row in rows],
        }
    return {"investment_model": "historical_intensity_fallback"}


def _aligned_balance_metric(annual, quarterly, metric, end):
    """Use a same-date USD instant fact; conflicting observations are withheld."""
    matches = []
    for dataset in (annual, quarterly):
        result = dataset["fundamentals"].get(metric, {})
        if result.get("unit") != "USD":
            continue
        for obs in result.get("observations", []):
            value = _number(obs.get("val"))
            if (obs.get("end") == end and not obs.get("start")
                    and value is not None and value >= 0 and obs.get("xbrl_tag")):
                matches.append((value, obs["xbrl_tag"]))
    if not matches or len(set(matches)) != 1:
        return None
    return matches[0][0]


def _liquid_asset_inputs(annual, quarterly, history, current, deduct_sbc, enabled):
    """Conservative cash/debt-security separation for a levered equity proxy.

    No market price, ticker-specific rule, or inferred unreported zero is used.
    Remove the *full* reported gross nonoperating interest from OCF rather
    than assume a tax rate or that reported accrual interest equals cash.
    """
    def unavailable(reason):
        return {"status": "not_applied", "reason": reason}
    if not enabled:
        return unavailable("Financial-sector or unclassified issuer; separate cash valuation not supported.")
    end = current["period_end"]
    latest = history[-3:]
    required = ("operating_cash_flow", "nonoperating_interest_income")
    if deduct_sbc:
        required += ("stock_based_compensation",)
    if (len(latest) < 3 or not _contiguous(latest)
            or not _comparable([*latest, current], required)):
        return unavailable("Comparable annual and current nonoperating interest data unavailable.")
    for row in [*latest, current]:
        if row["operating_cash_flow"] - row["nonoperating_interest_income"] - (
                row["stock_based_compensation"] if deduct_sbc else 0) <= 0:
            return unavailable("Adjusted operating cash is not positive after interest separation.")
    revenue, ebit = current.get("revenue"), current.get("operating_income")
    if revenue is None or ebit is None or revenue <= 0 or ebit >= revenue:
        return unavailable("Aligned revenue and operating income needed for liquidity reserve.")
    cash = _aligned_balance_metric(annual, quarterly, "cash_and_equivalents", end)
    assets = _aligned_balance_metric(annual, quarterly, "current_assets", end)
    investments = _aligned_balance_metric(annual, quarterly, "short_term_investments", end)
    securities = _aligned_balance_metric(annual, quarterly, "current_afs_debt_securities", end)
    if cash is None or assets is None or cash > assets:
        return unavailable("Same-date cash and classified current assets unavailable or inconsistent.")
    # Only add a separately reported debt-security subset when it reconciles
    # to the classified short-term investment balance. Do not add equity
    # investments, long-term holdings, or potentially overlapping amounts.
    include_securities = (investments is not None and securities is not None
                          and securities <= investments and cash + investments <= assets)
    eligible_securities = securities if include_securities else None
    reserve = (revenue - ebit) / 4
    liquid = cash + (eligible_securities if eligible_securities is not None else 0)
    excess = liquid - reserve
    if excess <= 0:
        return unavailable("No positive surplus after the assumed three-month operating expense reserve.")
    return {
        "status": "applied", "period_end": end,
        "reported_cash": cash, "reported_current_assets": assets,
        "reported_short_term_investments": investments,
        "included_debt_securities": eligible_securities,
        "operating_revenue": revenue, "operating_income": ebit,
        "reserve": reserve, "reserve_months": 3,
        "nonoperating_interest_removed": current["nonoperating_interest_income"],
        "interest_tag": current["tags"]["nonoperating_interest_income"],
        "excess_liquid_assets": excess,
        "debt_treatment": "existing_interest_retained_constant_net_borrowing_zero",
    }


def _normalization_inputs(recent, current, operating):
    """Historical OCF conversion sensitivity, not a forecast of working capital."""
    rows = recent[-3:]
    if (len(rows) < 3 or not _comparable([*rows, current], ("revenue",))
            or any(row["revenue"] <= 0 for row in [*rows, current])):
        return {"ocf_normalization": "not_applied"}
    current_margin = operating(current)/current["revenue"]
    margins = [operating(row)/row["revenue"] for row in rows]
    if current_margin <= 0 or any(not isfinite(m) or m <= 0 for m in margins):
        return {"ocf_normalization": "not_applied"}
    targets = {"Bear": min(margins), "Base": median(margins), "Bull": max(margins)}
    return {"ocf_normalization": "historical_margin_convergence",
            "current_ocf_margin": current_margin, "historical_ocf_margins": margins,
            "normalized_ocf_margins": targets,
            "ocf_normalization_periods": [row["period_end"] for row in rows],
            "normalized_ocf_multipliers": {name: margin/current_margin for name, margin in targets.items()}}


def _scenario_growth(recent, operating, base):
    """Keep annual changes as evidence, not extreme scenario endpoints."""
    observed = []
    for prior, following in zip(recent, recent[1:]):
        rate = operating(following)/operating(prior)-1
        if (_comparable([prior, following], ("revenue",))
                and prior["revenue"] > 0 and following["revenue"] > 0):
            rate = min(rate, following["revenue"]/prior["revenue"]-1)
        if isfinite(rate):
            observed.append(rate)
    # Symmetric sensitivity in growth assumptions, not in resulting values.
    # Only the historical automatic Base is capped at 25%, and a manual
    # Base near -100% must not generate an impossible lower case.
    width = min(.05, (1+base)/2)
    return {"growth_scenario_source": "centered_five_point_sensitivity",
            "observed_annual_growth_rates": observed,
            "scenario_growth_width": width,
            "scenario_growth_rates": {"Bear": base-width, "Base": base,
                                      "Bull": base+width}}


def _operating_inputs(annual, quarterly, growth_rate, terminal_growth, *, allow_liquid_assets=False, normalize_ocf=True):
    """Model operating cash generation and total investment separately."""
    history = _flow_rows(annual, False)
    quarters = _flow_rows(quarterly, True)
    if not history:
        raise ValueError("No annual financial observations available.")
    latest, trailing = history[-1], _ttm(quarters)
    use_ttm = bool(trailing and (trailing["period_end"] > latest["period_end"]
                         or (trailing["period_end"] == latest["period_end"]
                             and latest.get("free_cash_flow") is None)))
    current = trailing if use_ttm else latest
    if current.get("free_cash_flow") is None:
        raise ValueError("Latest free cash flow is unavailable.")
    warnings = []
    if not use_ttm and quarters and quarters[-1]["period_end"] > latest["period_end"]:
        warnings.append("Newer quarterly facts did not form a verified four-quarter cash flow; using latest fiscal year.")
    deduct_sbc = current.get("stock_based_compensation") is not None
    metrics = ("operating_cash_flow", "capital_expenditures")
    if deduct_sbc:
        metrics += ("stock_based_compensation",)
    else:
        warnings.append("SBC unavailable for the current period; it is not separately deducted. The proxy may overstate owner cash flow.")

    liquid = _liquid_asset_inputs(annual, quarterly, history, current, deduct_sbc, allow_liquid_assets)
    separated = liquid["status"] == "applied"
    if separated:
        metrics += ("nonoperating_interest_income",)
        warnings.append("Separate liquid assets are a conditional estimate. The full reported gross nonoperating interest is removed from historical and current OCF as a conservative accrual proxy; debt interest remains in OCF and net borrowing is assumed zero.")
        warnings.append("Liquidity reserve equals three months of reported operating expense (including noncash expense); only verified cash and reconciled current debt securities are eligible. Equity holdings and other nonoperating assets are not separately added.")
    else:
        warnings.append("Separate liquid asset adjustment not applied: " + liquid["reason"])

    def operating(row):
        return (row["operating_cash_flow"] - (row["stock_based_compensation"] if deduct_sbc else 0)
                - (row["nonoperating_interest_income"] if separated else 0))

    adjusted_operating = operating(current)
    if adjusted_operating <= 0 or not isfinite(adjusted_operating):
        raise ValueError("Nonpositive adjusted operating cash flow requires an explicit turnaround model.")
    current_burden = current["capital_expenditures"] / adjusted_operating
    adjusted_fcf = adjusted_operating - current["capital_expenditures"]
    # A contiguous, same-concept suffix; no stitching unrelated XBRL facts.
    recent = history[-5:]
    while len(recent) >= 3 and not (
        _contiguous(recent) and _comparable([*recent, current], metrics)
        and all(operating(row) > 0 for row in recent)
        and 0 <= (date.fromisoformat(current["period_end"])
                  - date.fromisoformat(recent[-1]["period_end"])).days <= 380
    ):
        recent = recent[1:]
    comparable = len(recent) >= 3
    ocf_cagr = revenue_cagr = None
    if comparable:
        ocf_cagr = (operating(recent[-1]) / operating(recent[0])) ** (1 / (len(recent)-1)) - 1
        revenue_history = recent[:]
        while len(revenue_history) >= 3 and not (
            _comparable(revenue_history, ("revenue",))
            and all(row["revenue"] > 0 for row in revenue_history)
        ):
            revenue_history = revenue_history[1:]
        if len(revenue_history) >= 3:
            revenue_cagr = (revenue_history[-1]["revenue"] / revenue_history[0]["revenue"]) ** (1/(len(revenue_history)-1)) - 1
        ratios = [row["capital_expenditures"] / operating(row) for row in recent[-3:]]
        # Historical-intensity fallback targets; linked cases use the separate sensitivity.
        low, middle, high = sorted(ratios)
        burdens = {"Bear": (middle+high)/2, "Base": middle, "Bull": (low+middle)/2}
    else:
        ratios = []
        burdens = dict.fromkeys(("Bear", "Base", "Bull"), current_burden)
        warnings.append("Three comparable annual investment observations unavailable; projected CAPEX intensity remains at the observed current ratio.")
        if adjusted_fcf <= 0:
            raise ValueError("Nonpositive cash flow with insufficient comparable investment history; no supported positive terminal cash flow.")
    investment = _investment_inputs(recent if comparable else [], current, operating)
    linked = investment["investment_model"] == "growth_linked_intensity"
    if linked:
        warnings.append("Depreciation (or total D&A) is a proxy for replacement investment, not observed maintenance CAPEX. Historical net CAPEX relative to adjusted OCF is scaled to next-year growth using a bounded historical reference growth rate. This is a physical investment intensity scenario, not a return on capital or a complete reinvestment model; growth also depends on expensed investments and working capital.")
        if investment["depreciation_period_end"] != current["period_end"]:
            warnings.append("Comparable current depreciation unavailable; replacement-cost proxy uses historical annual depreciation.")
    else:
        warnings.append("Comparable positive net CAPEX, historical reference growth of at least 5%, or depreciation observations were insufficient for a growth-linked investment intensity estimate. Historical total CAPEX intensity scenarios are used instead.")
    if growth_rate is None:
        if ocf_cagr is None:
            growth_rate, growth_source = terminal_growth, "terminal_growth_assumption"
            warnings.append("Comparable historical operating cash growth unavailable; initial growth uses the terminal assumption, not an inferred rate.")
        else:
            growth_rate = max(_AUTO_GROWTH_FLOOR, min(_AUTO_GROWTH_CAP,
                min(ocf_cagr, revenue_cagr if revenue_cagr is not None else ocf_cagr)))
            growth_source = "comparable_operating_growth"
    else:
        growth_source = "explicit"
    if revenue_cagr is None:
        warnings.append("Comparable historical revenue CAGR unavailable; revenue growth is not inferred.")
    if current.get("revenue") is None:
        warnings.append("Current-period comparable revenue unavailable; cash and CAPEX projections use verified operating cash instead.")
    if adjusted_fcf <= 0:
        warnings.append("Current adjusted free cash flow is nonpositive. Investment-intensity normalization is conditional; negative forecast cash flows are retained and discounted, not replaced with positive historical FCF.")
    normalization = (_normalization_inputs(recent if comparable else [], current, operating)
                     if normalize_ocf else {"ocf_normalization": "not_applied"})
    if normalization["ocf_normalization"] == "historical_margin_convergence":
        warnings.append("Adjusted OCF conversion gradually converges to the low/median/high comparable three-year margin. This is a conditional normalization of cash conversion, not observed future working capital.")
    else:
        warnings.append("Comparable current and historical revenue conversion unavailable; no OCF margin normalization applied.")
    growth_cases = _scenario_growth(recent if comparable else [], operating, growth_rate)
    return {
        "base_cash_flow": adjusted_fcf, "growth_rate": growth_rate,
        "cash_flow_period_end": current["period_end"],
        "cash_flow_basis": ("ttm" if use_ttm else "annual") + "_owner_earnings_proxy",
        "cash_flow_inputs": {
            **investment, **normalization, **growth_cases,
            "liquid_asset_adjustment": liquid,
            "reported_free_cash_flow": current["free_cash_flow"],
            "stock_based_compensation": current.get("stock_based_compensation"),
            "stock_based_compensation_deducted": deduct_sbc,
            "adjusted_cash_flow": adjusted_fcf,
            "adjusted_operating_cash_flow": adjusted_operating,
            "current_capex": current["capital_expenditures"],
            "current_capex_burden": current_burden,
            "historical_capex_burden": median(ratios) if ratios else None,
            "historical_capex_burdens": ratios,
            "normalized_capex_burdens": burdens,
            "normalization_periods": [r["period_end"] for r in recent[-3:]] if comparable else [],
            "historical_operating_cagr": ocf_cagr,
            "historical_revenue_cagr": revenue_cagr,
            "growth_source": growth_source,
            "revenue": current.get("revenue"),
            "revenue_recovery_tag": quarterly.get("revenue_recovery_tag") if use_ttm else None,
            "base_observation": current,
            "annual_observations": history[-5:],
            "quarterly_observations": quarters[-4:] if use_ttm else [],
        },
        "warnings": warnings,
    }


def _operating_scenario(inputs, name, growth, discount, terminal, years, shares, price):
    """Conditional equity DCF from a consistent OCF/CAPEX projection."""
    _validate_assumptions(growth, discount, terminal, years)
    if not isfinite(shares) or shares <= 0 or not isfinite(price) or price <= 0:
        raise ValueError("Shares and market price must be finite and positive.")
    a = inputs["cash_flow_inputs"]
    operating = a["adjusted_operating_cash_flow"]
    cash_driver = operating
    multiplier = a.get("normalized_ocf_multipliers", {}).get(name, 1.0)
    current = a["current_capex_burden"]
    intensity_linked = a.get("investment_model") == "growth_linked_intensity"
    # Preserve the old path for restored diagnostic fixtures/records.
    legacy_linked = a.get("investment_model") == "growth_linked"
    linked = intensity_linked or legacy_linked
    maintenance = a.get("maintenance_capex_ratio") if linked else None
    net_burden = a["net_capex_burdens"][name] if intensity_linked else None
    reference_growth = a.get("investment_reference_growth") if intensity_linked else None
    efficiency = a["incremental_cash_yields"][name] if legacy_linked else None
    def growth_burden(rate):
        if intensity_linked:
            return net_burden * max(rate, 0)/reference_growth
        return max(rate, 0)/efficiency
    target = maintenance + growth_burden(terminal) if linked else a["normalized_capex_burdens"][name]
    first_next_rate = growth + (terminal-growth)/(years-1) if years > 1 else terminal
    transition = max(0.0, current-maintenance-growth_burden(first_next_rate)) if linked else None
    normalized = bool(a["historical_capex_burdens"])
    if target >= 1:
        raise ValueError("Historical investment intensity does not support positive terminal cash flow in this scenario.")
    rows, pv = [], 0.0
    for i in range(years):
        fraction = i/(years-1) if years > 1 else 0.0
        rate = growth + (terminal-growth)*fraction
        cash_driver *= 1 + rate
        conversion_factor = 1 + fraction*(multiplier-1)
        operating = cash_driver * conversion_factor
        # Additional investment for above-terminal growth: explicit scenario
        # rule, not a measured maintenance/growth CAPEX split or inferred ROIC.
        # Apply only when comparable history permits intensity normalization.
        investment_components = {}
        if linked:
            next_rate = growth + (terminal-growth)*(i+1)/(years-1) if i+1 < years else terminal
            maintenance_capex = operating * maintenance
            growth_capex = operating * growth_burden(next_rate)
            transition_capex = operating * transition * (1-fraction)
            capex = maintenance_capex + growth_capex + transition_capex
            burden = capex / operating
            investment_components = {
                "maintenance_capex_proxy": maintenance_capex,
                "growth_capex_proxy": growth_capex,
                "transition_capex": transition_capex,
                "next_growth_rate": next_rate,
            }
        else:
            uplift = max(0.0, rate-terminal) if normalized else 0.0
            burden = (1-fraction)*current + fraction*(target+uplift)
            capex = operating * burden
        cash = operating - capex
        pv_cash = cash/(1+discount)**(i+1)
        if not all(isfinite(v) for v in (operating, capex, cash, pv_cash)):
            raise ValueError("Nonfinite projected cash flows.")
        pv += pv_cash
        rows.append({"year": i+1, "operating_cash_flow_after_sbc": operating,
                     "capex": capex, "capex_burden": burden,
                     "growth_rate": rate, "cash_flow": cash, "ocf_normalization_factor": conversion_factor,
                     **investment_components})
    # For one forecast year, do not jump investment intensity at the terminal.
    terminal_burden = rows[-1]["capex_burden"]
    terminal_cash = operating * (1+terminal) * (1-terminal_burden)
    if terminal_cash <= 0 or not isfinite(terminal_cash):
        raise ValueError("Terminal cash flow is nonpositive; longer or explicit investment assumptions required.")
    terminal_value = terminal_cash/(discount-terminal)
    pv_terminal = terminal_value/(1+discount)**years
    liquid = a.get("liquid_asset_adjustment", {})
    surplus = liquid["excess_liquid_assets"] if liquid.get("status") == "applied" else 0.0
    equity = pv+pv_terminal+surplus
    per_share = equity/shares
    if not all(isfinite(v) and v > 0 for v in (equity, per_share, pv_terminal)):
        raise ValueError("No positive equity value in this scenario.")
    margin = (1-price/per_share)*100
    if not isfinite(margin):
        raise ValueError("Nonfinite margin of safety.")
    return {
        "scenario": name, "status": "success", "method": "equity_dcf",
        "assumptions": {
            "base_cash_flow": inputs["base_cash_flow"], "shares_outstanding": shares,
            "growth_rate": growth, "discount_rate": discount,
            "terminal_growth_rate": terminal, "years": years,
            "growth_schedule": [row["growth_rate"] for row in rows],
            "fade_growth": True, "capex_target_ratio": target,
            "investment_model": a.get("investment_model", "historical_intensity_fallback"),
            "normalized_ocf_multiplier": multiplier,
            "maintenance_capex_ratio": maintenance,
            "incremental_cash_yield": efficiency,
            "net_capex_burden": net_burden,
            "investment_reference_growth": reference_growth,
            "transition_capex_ratio": transition,
            "terminal_capex_ratio": terminal_burden,
            "forecast_cash_flows": [row["cash_flow"] for row in rows],
            "forecast_operating_cash_flows": rows,
        },
        "pv_forecast_cash_flows": pv, "terminal_value": terminal_value,
        "pv_terminal_value": pv_terminal, "terminal_value_share_pct": pv_terminal/equity*100,
        "intrinsic_equity_value": equity, "intrinsic_value_per_share": per_share,
        "excess_liquid_asset_value": surplus,
        "market_price": price, "margin_of_safety_pct": margin,
        "warnings": [],
    }


def _preferred_market_observations(claims, common_quote):
    """Allocate the pre-preferred-distribution equity proxy using traded claims.

    The market price of a convertible preferred instrument already reflects
    expected dividends and conversion. Do not separately deduct dividends or
    add conversion shares to the existing common-share denominator.
    """
    if not claims:
        return []
    try:
        quote_date = date.fromisoformat(common_quote["datetime"])
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError("Preferred equity requires a dated common-share market quote.") from error
    observed = []
    for claim in claims:
        symbol = claim["symbol"]
        quote = get_market_quote.invoke({"symbol": symbol})
        if normalize(str(quote.get("symbol") or "")) != normalize(symbol):
            raise ValueError("Preferred equity market quote refers to a different share class.")
        if quote.get("currency") != "USD":
            raise ValueError("A USD market quote is required for each preferred equity claim.")
        try:
            price = float(quote["close"])
            observed_date = date.fromisoformat(quote["datetime"])
            quantity_date = date.fromisoformat(claim["quantity_date"])
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError("Preferred equity has no valid closing price or observation date.") from error
        if observed_date != quote_date or observed_date < quantity_date:
            raise ValueError("Preferred equity and common share quotes require the same observation date, on or after the share-count date.")
        quantity = claim["quoted_units"]
        market_value = price * quantity
        if not isfinite(market_value) or market_value <= 0 or price <= 0 or quantity <= 0:
            raise ValueError("Preferred equity market value must be finite and positive.")
        observed.append({
            **claim, "quote_date": observed_date.isoformat(), "market_price": price,
            "currency": "USD", "market_value": market_value, "quote_source": "Twelve Data",
        })
    return observed


def _apply_preferred_market_claims(result, claims, common_quote, *, observed=None):
    if observed is None:
        observed = _preferred_market_observations(claims, common_quote)
    if not observed:
        return
    preferred_value = sum(item["market_value"] for item in observed)
    total_equity = result["intrinsic_equity_value"]
    common_equity = total_equity - preferred_value
    intrinsic = common_equity / result["assumptions"]["shares_outstanding"]
    if not isfinite(intrinsic) or intrinsic <= 0:
        raise ValueError("Preferred equity claims exhaust the estimated total equity value; no positive common-share DCF estimate.")
    margin = (1 - result["market_price"] / intrinsic) * 100
    if not isfinite(margin):
        raise ValueError("Preferred equity adjustment produced a non-finite margin of safety.")
    result.update({
        "total_equity_value_before_preferred": total_equity,
        "preferred_market_value": preferred_value,
        "preferred_valuation": observed,
        "intrinsic_equity_value": common_equity,
        "intrinsic_value_per_share": intrinsic,
        "margin_of_safety_pct": margin,
    })
    result["warnings"].extend([
        "Common equity is estimated by subtracting the observed market value of listed preferred claims from the total pre-distribution equity DCF proxy. Preferred market prices are not independently estimated intrinsic values.",
        "Preferred quantities may be rounded and dated earlier than quotes. Where issued depositary quantities reconcile with rounded outstanding shares and equal allocations, those issued quantities are used as an outstanding estimate; intervening conversions or small changes may not be captured.",
        "Preferred conversion and dividend entitlements are represented by traded preferred claims; no separate dividend deduction or conversion-share addition is made. Market-based allocation is a proxy, not a fully modeled conversion or capped-call valuation.",
    ])

def value_company(
    ticker: str,
    growth_rate: float | None = None,
    discount_rate: float = 0.10,
    terminal_growth_rate: float = 0.02,
    years: int = 10,
) -> dict:
    """Estimate intrinsic equity value with an owner-earnings-inspired DCF.

    Projects adjusted operating cash generation and total CAPEX separately.
    Returns Bear, Base and Bull conditional cases with verified share basis.

    Args:
        ticker: Company stock ticker.
        growth_rate: Explicit Base initial operating cash growth as a decimal,
            or None for the lower comparable operating cash and revenue
            CAGRs, bounded at -10% and 25%. Uses terminal growth if history
            is unavailable. Bear and Bull vary this initial assumption.
        discount_rate: Assumed cost of equity as a positive decimal.
        terminal_growth_rate: Perpetual growth as a decimal.
        years: Number of forecast years, between 1 and 50.

    Returns:
        Conditional DCF, share-class-verified market comparison, documented
        cash flow inputs, growth schedule, assumptions and limitations.
    """
    _validate_assumptions(
        growth_rate if growth_rate is not None else 0.0,
        discount_rate, terminal_growth_rate, years
    )
    ticker = ticker.strip().upper()
    if not ticker:
        raise ValueError("Ticker cannot be empty.")
    annual = get_company_fundamentals.invoke({"ticker": ticker, "period": "annual", "limit": 5})
    quarterly = get_company_fundamentals.invoke({"ticker": ticker, "period": "quarterly", "limit": 4})
    cik = resolve_cik_from_ticker(ticker)
    for dataset in (annual, quarterly):
        if (normalize(str(dataset.get("ticker") or "")) != normalize(ticker)
                or str(dataset.get("cik") or "").zfill(10) != str(cik).zfill(10)):
            raise ValueError("Cash flow inputs refer to a different issuer.")
    quarter_ttm = _ttm(_flow_rows(quarterly, True))
    if quarter_ttm and quarter_ttm.get("revenue") is None:
        # SEC company facts are cached by the client. Never combine issuers.
        try:
            facts = get_company_facts(ticker)
            if str(facts.get("cik") or "").zfill(10) == str(cik).zfill(10):
                quarterly = _recover_ttm_revenue(quarterly, facts)
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            # Revenue is optional for investment-intensity scenarios.
            pass
    submissions = get_company_submissions(cik)
    sic = str(submissions.get("sic") or "")
    limited_sector = sic.isdigit() and 6000 <= int(sic) <= 6799
    inputs = _operating_inputs(annual, quarterly, growth_rate, terminal_growth_rate,
                               allow_liquid_assets=sic.isdigit() and not limited_sector,
                               normalize_ocf=not limited_sector)
    growth_rate = inputs.pop("growth_rate")
    input_warnings = inputs.pop("warnings")
    for dataset in (annual, quarterly):
        for metric in _FLOW_METRICS:
            input_warnings.extend(
                f"{dataset.get('period', 'financial')} {metric}: {warning}"
                for warning in dataset["fundamentals"].get(metric, {}).get("warnings", [])
            )
    basis = resolve_share_basis(ticker, cik, submissions, download_filing)

    shares = basis.pop("shares")
    basis_warnings = basis.pop("warnings")
    quote_symbol = ticker.replace("-", ".") if re.fullmatch(r"[A-Z0-9]+-[A-Z]", ticker) else ticker
    quote = get_market_quote.invoke({"symbol": quote_symbol})
    if normalize(str(quote.get("symbol") or "")) != normalize(ticker):
        raise ValueError("Market quote refers to a different share class.")
    if quote.get("currency") != "USD":
        raise ValueError("A USD market quote is required for this valuation.")

    try:
        market_price = float(quote["close"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Market quote has no valid closing price.") from error

    observed = _preferred_market_observations(basis.get("preferred_share_claims"), quote)
    case_rates = inputs["cash_flow_inputs"]["scenario_growth_rates"]
    scenarios = []
    result = None
    for name, rate in case_rates.items():
        try:
            case = _operating_scenario(inputs, name, rate, discount_rate,
                                       terminal_growth_rate, years, shares, market_price)
            _apply_preferred_market_claims(case, basis.get("preferred_share_claims"), quote,
                                          observed=observed)
        except ValueError as error:
            if name == "Base":
                raise
            scenarios.append({"scenario": name, "status": "unavailable", "reason": str(error)})
            continue
        if name == "Base":
            result = case
        # Share issuer/input evidence once in the parent, not three times.
        scenarios.append({k: v for k, v in case.items() if k not in ("warnings", "preferred_valuation")})
    return {
        **result,
        "ticker": ticker,
        "cik": cik,
        "company_name": annual["company_name"],
        "currency": "USD",
        "source": "SEC EDGAR; Twelve Data",
        **inputs,
        "valuation_model": "operating_cash_flow_dcf_v5",
        "valuation_scenarios": scenarios,
        "recovery_scenario": False,
        "financial_sector_proxy_only": limited_sector,
        "share_listing_checked": True,
        **basis,
        "market_price_date": quote.get("datetime"),
        "warnings": list(dict.fromkeys([
            *input_warnings,
            *basis_warnings,
            *result["warnings"],
            "Operating cash flow less all reported CAPEX is an owner-earnings-inspired proxy, not exact owner earnings or full FCFE. Maintenance CAPEX and normalized working capital are not separately established; "
            "net borrowing and other equity cash flow adjustments are omitted.",
            "For insurers, financial institutions and conglomerates, a consolidated FCF "
            "proxy may be particularly limited and does not value business units separately.",
            "Cash flow, reported shares and market price may have "
            "different observation dates.",
            "ADAM scenario rules, not Buffett/Graham formulas: Bear/Base/Bull initial growth uses a centered -5/0/+5 percentage-point sensitivity around the Base (narrowed near -100%); only the automatic historical Base is capped at 25%. For growth-linked cases, replacement investment is approximated by depreciation relative to adjusted OCF; net physical investment intensity is the upper quartile/median/lower quartile of the three comparable annual net CAPEX/OCF ratios, scaled to next-year positive growth divided by the historical reference growth capped at 25%; below 5% historical reference growth, use the historical-total-CAPEX fallback rather than extrapolate near-zero growth. Any unexplained excess current CAPEX burden fades linearly over the forecast horizon. If evidence is insufficient, historical total CAPEX intensity scenarios are used instead.",
            "All projected CAPEX is deducted. Separate liquid asset adjustments require matched data; omitted assets are not treated as worthless. Scenario values are not price targets or statistically calibrated confidence bounds.",
            "Share classes, ADR ratios and stock splits must be checked "
            "before interpreting per-share values.",
        ])),
    }
