"""Prepare the remaining research dashboards from recorded tool results."""

from datetime import date
from math import isclose, isfinite
import re
from urllib.parse import quote, urlsplit

ANALYTICS = {
    "analyze_profitability", "analyze_earnings_quality",
    "analyze_financial_strength", "analyze_long_term_growth",
}
FUNDAMENTALS = {"get_company_fundamentals", "get_financial_metric"}
MARKET = {"get_market_quote", "get_price_history", "get_exchange_rate"}
AMOUNTS = ("revenue", "gross_profit", "operating_income", "net_income",
           "free_cash_flow", "operating_cash_flow", "capital_expenditures")
RATIOS = ("gross_margin_pct", "operating_margin_pct", "net_margin_pct",
          "roe_pct", "roic_pct", "debt_to_equity", "interest_coverage",
          "current_ratio", "net_debt")
METRICS = set(AMOUNTS + RATIOS)


def number(value):
    """Return a finite numeric value without turning missing data into zero."""
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
        return value if isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None


def iso_date(value):
    """Return an exact ISO calendar date, or None."""
    if not isinstance(value, str):
        return None
    try:
        return value if date.fromisoformat(value).isoformat() == value else None
    except ValueError:
        return None


def normalize(symbol):
    return str(symbol or "").strip().upper().replace(".", "-")


def company_records(records, symbol):
    """Do not combine data from different issuers."""
    if not symbol:
        return []
    return [
        record for record in records
        if normalize(record["data"].get("ticker") or record["data"].get("symbol"))
        == normalize(symbol)
    ]


def _annual_observations(records):
    """Enumerate recorded annual metric values and their reporting currency."""
    for record in records:
        data = record["data"]
        tool = record.get("tool")
        if data.get("period") != "annual":
            continue
        if tool in ANALYTICS:
            currency = data.get("currency")
            for row in data.get("observations", []):
                for key in METRICS.intersection(row):
                    yield currency, row.get("period_end"), key, row[key], None
                if tool == "analyze_profitability" and "gross_profit" not in row:
                    revenue, margin = number(row.get("revenue")), number(row.get("gross_margin_pct"))
                    if revenue is not None and revenue > 0 and margin is not None:
                        yield currency, row.get("period_end"), "gross_profit", revenue * margin / 100, "derived"
        elif tool in FUNDAMENTALS:
            metrics = (data.get("fundamentals", {}) if tool == "get_company_fundamentals"
                       else {data.get("metric"): data})
            for key, metric in metrics.items():
                if key not in AMOUNTS:
                    continue
                currency = metric.get("unit")
                for row in metric.get("observations", []):
                    yield currency, row.get("end"), key, row.get("val"), row.get("start")


def financial_snapshot(records, symbol):
    """Merge matching annual records, withhold conflicts and preserve period gaps."""
    candidates = list(_annual_observations(company_records(records, symbol)))
    currencies = {
        currency for currency, end, _, value, _ in candidates
        if currency and iso_date(end) and number(value) is not None
    }
    if len(currencies) != 1:
        return {"currency": "", "rows": {}, "conflicts": [],
                "reason": "No single reporting currency could be established."
                if currencies else "No annual financial observations were recorded."}
    currency = next(iter(currencies))
    rows, conflicts, starts, derived = {}, set(), {}, set()
    for unit, end, key, raw, start in candidates:
        value = number(raw)
        if unit != currency or not iso_date(end):
            continue
        values = rows.setdefault(end, {})
        if value is None:
            continue
        if start == "derived":
            derived.add(end)
        elif start:
            starts.setdefault((end, key), set()).add(start)
        if (end, key) in conflicts:
            continue
        if key in values and not isclose(values[key], value, rel_tol=1e-10, abs_tol=0.01):
            conflicts.add((end, key))
            del values[key]
        else:
            values[key] = value

    def aligned(end, *keys):
        # Only derive from same-period raw facts, not from loosely aligned
        # historical summaries or values withheld due to source conflicts.
        periods = [starts.get((end, key), set()) for key in keys]
        return bool(periods and len(periods[0]) == 1 and all(p == periods[0] for p in periods))

    for end, row in rows.items():
        for key in tuple(row):
            if len(starts.get((end, key), set())) > 1:
                conflicts.add((end, key))
                row.pop(key)
        ocf, capex = row.get("operating_cash_flow"), row.get("capital_expenditures")
        if ("free_cash_flow" not in row and (end, "free_cash_flow") not in conflicts
                and ocf is not None and capex is not None and capex >= 0
                and aligned(end, "operating_cash_flow", "capital_expenditures")):
            row["free_cash_flow"] = ocf - capex
        revenue = row.get("revenue")
        for key, margin in (("gross_profit", "gross_margin_pct"),
                            ("operating_income", "operating_margin_pct"),
                            ("net_income", "net_margin_pct")):
            if (margin not in row and (end, margin) not in conflicts
                    and revenue is not None and revenue > 0 and key in row
                    and aligned(end, key, "revenue")):
                row[margin] = row[key] / revenue * 100

    # Keep a maximum of five observed annual period ends. Do not invent fiscal
    # dates or silently backfill the latest missing ratio with a prior year.
    rows = dict(sorted(rows.items())[-5:])
    return {"currency": currency, "rows": rows, "conflicts": sorted(conflicts),
            "gross_profit_derived": any(end in rows and "gross_profit" in rows[end] for end in derived),
            "reason": "" if rows else "No annual financial observations were recorded."}


def annual_cagr(rows, key):
    """Calculate CAGR only over consecutive, positive-ended recorded years."""
    dates = sorted(rows)
    if len(dates) < 2:
        return None
    if not all(350 <= (date.fromisoformat(b) - date.fromisoformat(a)).days <= 380
               for a, b in zip(dates, dates[1:])):
        return None
    values = [number(rows[end].get(key)) for end in dates]
    if any(v is None for v in values) or values[0] <= 0 or values[-1] <= 0:
        return None
    try:
        return number(((values[-1] / values[0]) ** (1 / (len(dates) - 1)) - 1) * 100)
    except (OverflowError, ZeroDivisionError):
        return None


def valuation_options(records, symbol):
    """Keep distinct, valid company-specific valuations; never guess a scenario."""
    options = []
    for record in company_records(records, symbol):
        if record.get("tool") != "value_company":
            continue
        data = record["data"]
        value = number(data.get("intrinsic_value_per_share"))
        if value is None or value <= 0 or not data.get("share_listing_checked"):
            continue
        if data.get("method") != "equity_dcf" or not data.get("currency"):
            continue
        if ("preferred_market_value" in data or "preferred_share_claims" in data
                or "preferred_valuation" in data) and not preferred_equity_bridge(data):
            continue
        if data.get("valuation_model") in ("operating_cash_flow_dcf_v2", "operating_cash_flow_dcf_v3", "operating_cash_flow_dcf_v4", "operating_cash_flow_dcf_v5") and not cash_flow_projection(data):
            continue
        if data not in options:
            options.append(data)
    return options


def _operating_projection(data):
    """Reconcile the recorded OCF and investment path and discounted value."""
    a, inputs = data.get("assumptions", {}), data.get("cash_flow_inputs", {})
    years, discount, terminal, growth, base, current, target = (
        number(v) for v in (a.get("years"), a.get("discount_rate"),
                            a.get("terminal_growth_rate"), a.get("growth_rate"),
                            inputs.get("adjusted_operating_cash_flow"),
                            inputs.get("current_capex_burden"), a.get("capex_target_ratio")))
    rows = a.get("forecast_operating_cash_flows")
    if (None in (years, discount, terminal, growth, base, current, target)
            or not years.is_integer() or not 1 <= years <= 50
            or discount <= max(0, terminal) or min(terminal, growth) <= -1
            or base <= 0 or current < 0 or not 0 <= target < 1
            or not isinstance(rows, list) or len(rows) != years):
        return []
    def agrees(value, expected):
        parsed = number(value)
        return parsed is not None and expected is not None and isclose(parsed, expected, rel_tol=1e-8, abs_tol=1e-8)
    # Reconcile the reported base with an absolute tolerance for cancellation
    # at billion-dollar scale, while retaining tighter checks for ratios.
    raw_base = number(a.get("base_cash_flow"))
    if raw_base is None or not isclose(raw_base, base*(1-current), rel_tol=1e-8, abs_tol=.01):
        return []
    v5 = data.get("valuation_model") == "operating_cash_flow_dcf_v5"
    v4 = v5 or data.get("valuation_model") == "operating_cash_flow_dcf_v4"
    v3 = v4 or data.get("valuation_model") == "operating_cash_flow_dcf_v3"
    intensity_linked = v5 and inputs.get("investment_model") == "growth_linked_intensity"
    legacy_linked = v3 and not v5 and inputs.get("investment_model") == "growth_linked"
    linked = intensity_linked or legacy_linked
    allowed_model = "growth_linked_intensity" if v5 else "growth_linked"
    if v3 and (inputs.get("investment_model") not in (allowed_model, "historical_intensity_fallback")
               or a.get("investment_model") != inputs.get("investment_model")):
        return []
    if v5:
        rates = inputs.get("scenario_growth_rates", {})
        center = number(rates.get("Base"))
        if center is None or center <= -1:
            return []
        width = min(.05, (1+center)/2)
        if (inputs.get("growth_scenario_source") != "centered_five_point_sensitivity"
                or not agrees(inputs.get("scenario_growth_width"), width)
                or not agrees(rates.get("Bear"), center-width)
                or not agrees(rates.get("Bull"), center+width)
                or not agrees(rates.get(data.get("scenario")), growth)):
            return []
    if linked:
        maint = number(inputs.get("maintenance_capex_ratio"))
        if maint is None or not 0 <= maint < 1 or not agrees(a.get("maintenance_capex_ratio"), maint):
            return []
        if intensity_linked:
            net_burden = number(inputs.get("net_capex_burdens", {}).get(data.get("scenario")))
            ref = number(inputs.get("investment_reference_growth"))
            raw_ref = number(inputs.get("investment_reference_historical_growth"))
            historical = inputs.get("historical_net_capex_burdens")
            if (net_burden is None or net_burden <= 0 or ref is None or raw_ref is None or raw_ref < .05
                    or not agrees(ref, min(.25, raw_ref))
                    or not isinstance(historical, list) or len(historical) != 3):
                return []
            observed = [number(v) for v in historical]
            if any(v is None or v <= 0 for v in observed):
                return []
            low, middle, high = sorted(observed)
            targets = {"Bear": (middle+high)/2, "Base": middle, "Bull": (low+middle)/2}
            if (not agrees(net_burden, targets.get(data.get("scenario")))
                    or not agrees(a.get("net_capex_burden"), net_burden)
                    or not agrees(a.get("investment_reference_growth"), ref)):
                return []
            def growth_burden(rate):
                return net_burden * max(rate, 0)/ref
        else:
            efficiency = number(inputs.get("incremental_cash_yields", {}).get(data.get("scenario")))
            if efficiency is None or efficiency <= 0 or not agrees(a.get("incremental_cash_yield"), efficiency):
                return []
            def growth_burden(rate):
                return max(rate, 0)/efficiency
        if not agrees(target, maint + growth_burden(terminal)):
            return []
        first_next = growth+(terminal-growth)/(years-1) if years > 1 else terminal
        transition = max(0, current-maint-growth_burden(first_next))
        if not agrees(a.get("transition_capex_ratio"), transition):
            return []
    elif v3 and target != number(inputs.get("normalized_capex_burdens", {}).get(data.get("scenario"))):
        return []
    elif v5:
        historical = inputs.get("historical_capex_burdens")
        if not isinstance(historical, list) or len(historical) not in (0, 3):
            return []
        if historical:
            observed = [number(v) for v in historical]
            if any(v is None or v < 0 for v in observed):
                return []
            low, middle, high = sorted(observed)
            expected = {"Bear": (middle+high)/2, "Base": middle, "Bull": (low+middle)/2}
            if not agrees(target, expected.get(data.get("scenario"))):
                return []
        elif not agrees(target, current):
            return []
    surplus = _liquid_asset_value(data)
    if surplus is None:
        return []
    multiplier = 1.0
    if v4:
        status = inputs.get("ocf_normalization")
        if status == "historical_margin_convergence":
            margin = number(inputs.get("current_ocf_margin"))
            target_margin = number(inputs.get("normalized_ocf_margins", {}).get(data.get("scenario")))
            if margin is None or margin <= 0 or target_margin is None or target_margin <= 0:
                return []
            multiplier = target_margin/margin
            if not agrees(inputs.get("normalized_ocf_multipliers", {}).get(data.get("scenario")), multiplier):
                return []
        elif status != "not_applied":
            return []
        if not agrees(a.get("normalized_ocf_multiplier"), multiplier):
            return []
    driver = base
    total_pv, projection = 0.0, []
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or row.get("year") != i+1:
            return []
        frac = i/(years-1) if years > 1 else 0
        rate = growth + (terminal-growth)*frac
        driver *= 1+rate
        factor = 1+frac*(multiplier-1)
        base = driver*factor
        if v4 and not agrees(row.get("ocf_normalization_factor"), factor):
            return []
        if linked:
            next_rate = growth+(terminal-growth)*(i+1)/(years-1) if i+1 < years else terminal
            components = (
                ("maintenance_capex_proxy", base*maint),
                ("growth_capex_proxy", base*growth_burden(next_rate)),
                ("transition_capex", base*transition*(1-frac)),
            )
            if not all(agrees(row.get(key), expected) for key, expected in components) or not agrees(row.get("next_growth_rate"), next_rate):
                return []
            capex = sum(value for _, value in components)
            burden = capex/base
        else:
            uplift = max(0, rate-terminal) if inputs.get("historical_capex_burdens") else 0
            burden = (1-frac)*current + frac*(target+uplift)
            capex = base*burden
        cash = base-capex
        if not all(agrees(row.get(key), expected) for key, expected in (
            ("operating_cash_flow_after_sbc", base), ("capex", capex),
            ("capex_burden", burden), ("growth_rate", rate), ("cash_flow", cash))):
            return []
        total_pv += cash/(1+discount)**(i+1)
        projection.append((f"Year {i+1}", cash))
    if cash <= 0 or not agrees(a.get("terminal_capex_ratio"), burden):
        return []
    terminal_value = cash*(1+terminal)/(discount-terminal)
    pv_terminal = terminal_value/(1+discount)**years
    equity = total_pv+pv_terminal+surplus - (number(data.get("preferred_market_value")) or 0)
    shares, price = number(a.get("shares_outstanding")), number(data.get("market_price"))
    if shares is None or shares <= 0 or price is None or price <= 0 or equity <= 0:
        return []
    if not all(agrees(data.get(key), expected) for key, expected in (
        ("pv_forecast_cash_flows", total_pv), ("terminal_value", terminal_value),
        ("pv_terminal_value", pv_terminal), ("intrinsic_equity_value", equity),
        ("intrinsic_value_per_share", equity/shares),
        ("margin_of_safety_pct", (1-price/(equity/shares))*100))):
        return []
    path = a.get("forecast_cash_flows")
    if not isinstance(path, list) or len(path) != years or any(
        not agrees(raw, expected) for raw, (_, expected) in zip(path, projection)
    ):
        return []
    return projection


def valuation_scenarios(data):
    """Restore individual cases from one issuer-verified result."""
    if data.get("valuation_model") not in ("operating_cash_flow_dcf_v2", "operating_cash_flow_dcf_v3", "operating_cash_flow_dcf_v4", "operating_cash_flow_dcf_v5"):
        return []
    records = data.get("valuation_scenarios")
    if not isinstance(records, list):
        return []
    cases = []
    for name in ("Bear", "Base", "Bull"):
        matching = [r for r in records if isinstance(r, dict) and r.get("scenario") == name]
        if len(matching) != 1 or matching[0].get("status") != "success":
            cases.append({"scenario": name, "status": "unavailable",
                          "reason": matching[0].get("reason", "No validated scenario.") if matching else "No recorded scenario."})
            continue
        merged = {**data, **matching[0]}
        shared = ("shares_outstanding", "discount_rate", "terminal_growth_rate", "years", "base_cash_flow")
        parent, child = data.get("assumptions", {}), matching[0].get("assumptions", {})
        targets = data.get("cash_flow_inputs", {}).get("normalized_capex_burdens", {})
        if (any(child.get(key) != parent.get(key) for key in shared)
                or (data.get("valuation_model") == "operating_cash_flow_dcf_v2"
                    and child.get("capex_target_ratio") != targets.get(name))
                or (data.get("valuation_model") in ("operating_cash_flow_dcf_v4", "operating_cash_flow_dcf_v5") and (
                    child.get("growth_rate") != data.get("cash_flow_inputs", {}).get("scenario_growth_rates", {}).get(name)
                    or merged.get("excess_liquid_asset_value") != data.get("excess_liquid_asset_value")))
                or merged.get("market_price") != data.get("market_price")
                or merged.get("preferred_market_value") != data.get("preferred_market_value")
                or not _operating_projection(merged)
                or ("preferred_market_value" in merged and not preferred_equity_bridge(merged))):
            cases.append({"scenario": name, "status": "unavailable", "reason": "Recorded components do not reconcile."})
            continue
        cases.append(merged)
    return cases


def cash_flow_projection(data):
    """Reproduce the exact deterministic DCF cash flow growth assumptions."""
    if data.get("valuation_model") in ("operating_cash_flow_dcf_v2", "operating_cash_flow_dcf_v3", "operating_cash_flow_dcf_v4", "operating_cash_flow_dcf_v5"):
        return _operating_projection(data)
    a = data.get("assumptions", {})
    base, growth, discount, years = (number(a.get(key)) for key in
                                       ("base_cash_flow", "growth_rate", "discount_rate", "years"))
    recovery_target = number(a.get("recovery_cash_flow"))
    recovery = recovery_target is not None
    if (base is None or (base <= 0 and not recovery) or growth is None or growth <= -1
            or discount is None or discount <= 0 or years is None
            or not years.is_integer() or not 1 <= years <= 50):
        return []
    recovery_years = number(a.get("recovery_years")) if recovery else 0
    if recovery and (base > 0 or recovery_target <= 0 or recovery_years is None
                     or not recovery_years.is_integer() or not 2 <= recovery_years < years):
        return []
    cash_flow, pv, discount_factor = base, 0.0, 1.0
    projection = []
    schedule = a.get("growth_schedule")
    if schedule is None:  # Older saved constant-growth valuations.
        schedule = [growth] * int(years)
    if not isinstance(schedule, list) or len(schedule) != int(years):
        return []
    for year, rate in enumerate(schedule, 1):
        if recovery and year <= recovery_years:
            if rate is not None:
                return []
            fraction = (year - 1) / (recovery_years - 1)
            cash_flow = (1 - fraction) * base + fraction * recovery_target
        else:
            rate = number(rate)
            if rate is None or rate <= -1:
                return []
            cash_flow *= 1 + rate
        discount_factor /= 1 + discount
        pv += cash_flow * discount_factor
        if not isfinite(cash_flow) or not isfinite(pv):
            return []
        projection.append((f"Year {year}", cash_flow))
    if recovery:
        path = a.get("forecast_cash_flows")
        if not isinstance(path, list) or len(path) != len(projection):
            return []
        if any(number(recorded) is None or not isclose(number(recorded), value, rel_tol=1e-8, abs_tol=.01)
               for recorded, (_, value) in zip(path, projection)):
            return []
    recorded = number(data.get("pv_forecast_cash_flows"))
    if recorded is None or not isclose(pv, recorded, rel_tol=1e-8, abs_tol=0.01):
        return []
    return projection



def _liquid_asset_value(data):
    """Validate the balance-sheet bridge without treating missing assets as zero."""
    if data.get("valuation_model") not in ("operating_cash_flow_dcf_v4", "operating_cash_flow_dcf_v5"):
        return 0.0
    value = number(data.get("excess_liquid_asset_value"))
    inputs = data.get("cash_flow_inputs", {})
    bridge = inputs.get("liquid_asset_adjustment", {})
    if bridge.get("status") == "not_applied":
        return 0.0 if value == 0 else None
    if bridge.get("status") != "applied" or value is None or value <= 0:
        return None
    cash, assets, reserve, rev, ebit, interest, excess = (number(bridge.get(key)) for key in
        ("reported_cash", "reported_current_assets", "reserve", "operating_revenue",
         "operating_income", "nonoperating_interest_removed", "excess_liquid_assets"))
    base = inputs.get("base_observation", {})
    if (None in (cash, assets, reserve, rev, ebit, interest, excess)
            or not 0 <= cash <= assets or not 0 <= interest or not rev > max(0, ebit)
            or bridge.get("reserve_months") != 3
            or bridge.get("period_end") != base.get("period_end")
            or bridge.get("period_end") != data.get("cash_flow_period_end", base.get("period_end"))
            or interest != number(base.get("nonoperating_interest_income"))
            or rev != number(base.get("revenue")) or ebit != number(base.get("operating_income"))
            or bridge.get("debt_treatment") != "existing_interest_retained_constant_net_borrowing_zero"
            or data.get("financial_sector_proxy_only")):
        return None
    securities = number(bridge.get("included_debt_securities"))
    investments = number(bridge.get("reported_short_term_investments"))
    if bridge.get("included_debt_securities") is not None and (
            securities is None or investments is None or not 0 <= securities <= investments
            or cash+investments > assets):
        return None
    raw = number(base.get("operating_cash_flow"))
    sbc = number(base.get("stock_based_compensation")) if inputs.get("stock_based_compensation_deducted") else 0
    adjusted = number(inputs.get("adjusted_operating_cash_flow"))
    if None in (raw, sbc, adjusted):
        return None
    if not all(isclose(a, b, rel_tol=1e-8, abs_tol=.01) for a, b in (
        (reserve, (rev-ebit)/4), (value, excess),
        (value, cash+(securities or 0)-reserve), (adjusted, raw-sbc-interest),
    )):
        return None
    return value


def preferred_equity_bridge(data):
    """Validate the signed total-equity to common-equity reconciliation."""
    forecast, terminal, total, preferred, common = (number(data.get(key)) for key in
        ("pv_forecast_cash_flows", "pv_terminal_value", "total_equity_value_before_preferred",
         "preferred_market_value", "intrinsic_equity_value"))
    if (None in (forecast, terminal, total, preferred, common)
            or min(terminal, total, preferred, common) <= 0):
        return []
    def agrees(a, b):
        return isclose(a, b, rel_tol=1e-8, abs_tol=.01)
    surplus = _liquid_asset_value(data)
    if surplus is None or not agrees(forecast + terminal + surplus, total) or not agrees(total - preferred, common):
        return []
    rows = data.get("preferred_valuation")
    if not isinstance(rows, list) or not rows:
        return []
    seen, amounts = set(), []
    for row in rows:
        if not isinstance(row, dict):
            return []
        symbol = row.get("symbol")
        price, quantity, amount = (number(row.get(k)) for k in ("market_price", "quoted_units", "market_value"))
        if (not isinstance(symbol, str) or not symbol or symbol in seen
                or None in (price, quantity, amount) or min(price, quantity, amount) <= 0
                or not agrees(price * quantity, amount)
                or row.get("quote_date") != data.get("market_price_date")
                or row.get("currency") != data.get("currency")):
            return []
        seen.add(symbol)
        amounts.append(amount)
    if not agrees(sum(amounts), preferred):
        return []
    return [("Total Equity Before Preferred Claims", total),
            ("Less: Preferred Market Value", -preferred), ("Common Equity Value", common)]

def valuation_breakdown(data):
    forecast, terminal, total = (number(data.get(key)) for key in
                                ("pv_forecast_cash_flows", "pv_terminal_value", "intrinsic_equity_value"))
    surplus = _liquid_asset_value(data)
    if (surplus is None or forecast is None or terminal is None or total is None or forecast < 0
            or terminal < 0 or total <= 0
            or not isclose(forecast + terminal + surplus, total, rel_tol=1e-8, abs_tol=0.01)):
        return []
    return [("Forecast Cash Flows", forecast), ("Terminal Value", terminal)] + ([("Excess Liquid Assets", surplus)] if surplus else [])


def sec_url(value):
    """Only allow genuine HTTPS SEC document URLs."""
    if not isinstance(value, str):
        return ""
    try:
        parsed = urlsplit(value)
        if (parsed.scheme == "https" and parsed.hostname in {"www.sec.gov", "sec.gov", "data.sec.gov"}
                and not parsed.username and not parsed.password and parsed.port in (None, 443)):
            return value
    except ValueError:
        pass
    return ""


def _filing_url(row):
    cik = str(row.get("cik") or "")
    accession = str(row.get("accession_number") or "")
    document = row.get("primary_document")
    if (cik.isdigit() and re.fullmatch(r"\d{10}-\d{2}-\d{6}", accession)
            and isinstance(document, str) and re.fullmatch(r"[\w.\-]+", document)
            and document not in {".", ".."}):
        return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{quote(document)}"
    return ""


def document_register(records):
    """List SEC filings used for retrieval or verified financial and valuation inputs."""
    documents = {}
    for record in records:
        data = record["data"]
        if record.get("tool") == "search_company_filings":
            metadata = {row.get("accession_number"): row for row in data.get("filings", [])
                        if isinstance(row, dict)}
            chunks = data.get("results", [])
        elif record.get("tool") == "value_company" and data.get("share_listing_checked"):
            metadata = {}
            chunks = [filing for filing in (data.get("share_basis_filing"), data.get("share_rights_filing"))
                      if isinstance(filing, dict) and sec_url(filing.get("source"))]
        elif record.get("tool") in ANALYTICS:
            metadata = {}
            chunks = [filing for filing in data.get("financial_input_filings", [])
                      if isinstance(filing, dict) and sec_url(filing.get("source"))]
        else:
            continue
        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            accession = chunk.get("accession_number")
            if not isinstance(accession, str) or not accession:
                continue
            row = {**metadata.get(accession, {}), **chunk}
            item = {"form": row.get("form"), "report_date": row.get("report_date"),
                    "filing_date": row.get("filing_date"), "accession_number": accession,
                    "ticker": row.get("ticker") or data.get("ticker"),
                    "url": sec_url(row.get("source")) or _filing_url(row)}
            if accession not in documents or (item["url"] and not documents[accession]["url"]):
                documents[accession] = item
    return sorted(documents.values(), key=lambda row: (row["filing_date"] or "", row["accession_number"]),
                  reverse=True)


def source_details(records):
    """Describe only providers and limitations present in recorded results."""
    financial, market, valuation = [], [], []
    ciks = set()
    warnings = []
    for record in records:
        tool, data = record.get("tool"), record["data"]
        if tool in ANALYTICS | FUNDAMENTALS or (tool == "value_company" and "SEC EDGAR" in str(data.get("source"))):
            if "SEC EDGAR" in str(data.get("source")):
                financial.append(tool)
        if tool in MARKET or (tool == "value_company" and "Twelve Data" in str(data.get("source"))):
            market.append(tool)
        if tool == "value_company":
            valuation.append(tool)
        if tool in ANALYTICS | FUNDAMENTALS | {"value_company", "search_company_filings"}:
            cik = str(data.get("cik") or "")
            if cik.isdigit() and 0 < int(cik) <= 9999999999:
                ciks.add(cik.zfill(10))
            if tool == "search_company_filings":
                for row in data.get("filings", []):
                    cik = str(row.get("cik") or "")
                    if cik.isdigit() and 0 < int(cik) <= 9999999999:
                        ciks.add(cik.zfill(10))
            for warning in data.get("warnings", []):
                if isinstance(warning, str) and warning not in warnings:
                    warnings.append(warning)
    return {"financial": bool(financial), "market": bool(market),
            "valuation": bool(valuation), "warnings": warnings,
            "company_facts_url": (
                f"https://data.sec.gov/api/xbrl/companyfacts/CIK{next(iter(ciks))}.json"
                if len(ciks) == 1 else ""
            )}
