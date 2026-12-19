"""Render recorded, share-basis-validated equity DCF estimates."""

from html import escape

from adam.ui.dashboard_components import (
    card, chart, donut, fmt_money, fmt_pct, grid, link, metric_table, paragraph,
)
from adam.ui.dashboard_data import (
    cash_flow_projection, number, preferred_equity_bridge, sec_url, valuation_breakdown, valuation_options, valuation_scenarios,
)


def _rate(value):
    value = number(value)
    return fmt_pct(value * 100 if value is not None else None)


def _years(value):
    value = number(value)
    return f"{int(value)} years" if value is not None and value.is_integer() else "N/A"


def valuation_html(data):
    """Build the five approved DCF cards using a single recorded scenario."""
    data = data or {}
    currency = data.get("currency", "")
    assumptions = data.get("assumptions", {})
    inputs = data.get("cash_flow_inputs", {})
    new_model = data.get("valuation_model") == "owner_earnings_proxy_dcf_v1"
    operating_model = data.get("valuation_model") in ("operating_cash_flow_dcf_v2", "operating_cash_flow_dcf_v3", "operating_cash_flow_dcf_v4", "operating_cash_flow_dcf_v5")
    v5 = data.get("valuation_model") == "operating_cash_flow_dcf_v5"
    v4 = v5 or data.get("valuation_model") == "operating_cash_flow_dcf_v4"
    v3 = v4 or data.get("valuation_model") == "operating_cash_flow_dcf_v3"
    proxy = data.get("financial_sector_proxy_only")
    value_label = "Illustrative Proxy per Share" if proxy else "Intrinsic Value per Share"
    surplus = number(data.get("excess_liquid_asset_value")) if v4 else None
    liquid_rows = [("Add: Excess Liquid Assets", fmt_money(surplus, currency))] if surplus else []
    intensity_linked = v5 and inputs.get("investment_model") == "growth_linked_intensity"
    linked = intensity_linked or (v3 and inputs.get("investment_model") == "growth_linked")
    cases = valuation_scenarios(data)
    def money(key, compact=True):
        return fmt_money(data.get(key), currency, compact=compact)
    margin = number(data.get("margin_of_safety_pct"))
    cls = "adam-positive" if margin is not None and margin > 0 else (
        "adam-negative" if margin is not None and margin < 0 else "")
    summary = '<div class="adam-valuation-hero">'
    for label, value, color in (
        (value_label, money("intrinsic_value_per_share", False), "adam-detail-gold"),
        ("Price Used in DCF", money("market_price", False), ""),
        ("Proxy Gap (not MoS)" if proxy else "Margin of Safety", fmt_pct(margin), "" if proxy else cls),
    ):
        if value == "N/A":
            color = "adam-na"
        summary += f'<div><span>{escape(label)}</span><strong class="{color}">{escape(value)}</strong></div>' 
    summary += "</div>"
    if operating_model:
        summary += paragraph(f"{data.get('scenario', 'Base')} scenario · conditional owner-earnings-inspired DCF, not a price target.", "adam-detail-note")
        summary += metric_table([
            (f"{case['scenario']} · " + ("Proxy / Share" if proxy else "Intrinsic Value / Share"),
             fmt_money(case.get("intrinsic_value_per_share"), currency, compact=False)
             + (f" · {fmt_pct(case.get('margin_of_safety_pct'))} MoS" if case.get("status") == "success" and not proxy else ""))
            for case in cases
        ])
        for case in cases:
            if case.get("status") != "success":
                summary += paragraph(f"{case['scenario']}: {case.get('reason')}", "adam-detail-note")
    if new_model:
        summary += paragraph("Owner-earnings-inspired DCF · conditional scenario, not an exact intrinsic value.", "adam-detail-note")
    if data.get("recovery_scenario"):
        summary += paragraph("Conditional CAPEX recovery scenario: reported negative starting cash flow is retained; recovery is not guaranteed.", "adam-detail-note")
    if data.get("financial_sector_proxy_only"):
        summary += paragraph("Financial-sector cash flow proxy only. This is not a complete valuation of financial assets, insurance liabilities, or separate businesses.", "adam-detail-note")
    if data.get("market_price_date"):
        summary += paragraph("Market price observation: " + str(data["market_price_date"]), "adam-detail-note")
    if not data:
        summary += paragraph("No validated company DCF was recorded for this analysis.", "adam-detail-note")
    share_label = {
        "class_a_equivalent": "Equivalent Class A Shares",
        "class_b_equivalent": "Equivalent Class B Shares",
    }.get(data.get("share_basis"), "Shares Outstanding")
    share_note = ""
    if data.get("share_basis") == "class_equivalent":
        share_label = f"Equivalent {data.get('share_target_class') or 'Common'} Shares"
        counts = data.get("share_class_counts", {})
        weights = data.get("share_economic_weights", {})
        details = []
        for label, count in sorted(counts.items()):
            v, w = number(count), number(weights.get(label))
            if v is not None and v >= 0:
                item = f"{label}: {v:,.0f}"
                if w is not None and w > 0:
                    item += f" × {w:,.8g}"
                details.append(item)
        share_note += paragraph("Reported classes · " + " · ".join(details), "adam-detail-note")
        share_note += paragraph("Weights use the requested class as one economic unit.", "adam-detail-note")
    elif data.get("share_basis") in {"class_a_equivalent", "class_b_equivalent"}:
        # Keep older saved Berkshire analyses readable without migration.
        counts = data.get("share_class_counts", {})
        def count_label(value):
            v = number(value)
            return f"{v:,.0f}" if v is not None and v > 0 else "N/A"
        share_note = paragraph(
            f"Reported Class A: {count_label(counts.get('BRK.A'))} · "
            f"Class B: {count_label(counts.get('BRK.B'))} · "
            f"1 A = {count_label(data.get('share_conversion_ratio'))} B (economic rights).",
            "adam-detail-note",
        )
    seen_urls = set()
    for field, label in (("share_basis_filing", "Share counts · SEC filing"),
                         ("share_rights_filing", "Economic rights · SEC filing")):
        filing = data.get(field) or {}
        url = sec_url(filing.get("source"))
        if url and url not in seen_urls:
            seen_urls.add(url)
            share_note += '<div class="adam-source-link">' + link(url, label) + '</div>'
    if data.get("share_basis") in {"class_equivalent", "class_a_equivalent", "class_b_equivalent"}:
        summary += paragraph(
            "Share-class weights reflect a going-concern distribution basis, not voting "
            "control or liquidation rights. Future recapitalizations are not modeled.",
            "adam-detail-note",
        )
    bridge = preferred_equity_bridge(data)
    if bridge:
        summary += paragraph("Common-equity estimate after deducting the observed market value of listed preferred claims.", "adam-detail-note")
        for claim in data["preferred_valuation"]:
            share_note += paragraph(
                f"{claim['symbol']} · {claim['quoted_units']:,.0f} quoted units × "
                f"{fmt_money(claim['market_price'], currency, compact=False)} = "
                f"{fmt_money(claim['market_value'], currency)} · {claim['quote_date']}",
                "adam-detail-note")
        share_note += paragraph("Preferred quantities are reported or estimated at the filing date; market quotes are subtracted once. No separate conversion-share adjustment or dividend deduction. Capped-call value is not separately modeled.", "adam-detail-note")
    equity_rows = [(label, fmt_money(amount, currency)) for label, amount in bridge] if bridge else [
        ("Equity Value", money("intrinsic_equity_value"))]
    dcf = card("DCF Valuation", "layers", metric_table([
        ("Present Value of Cash Flows", money("pv_forecast_cash_flows")),
        ("Present Value of Terminal Value", money("pv_terminal_value")),
        *liquid_rows,
        *equity_rows,
        (share_label, fmt_money(assumptions.get("shares_outstanding"))),
        (value_label, money("intrinsic_value_per_share", False)),
    ], emphasize_last=True) + share_note)
    base_rows = []
    detail = ""
    if new_model:
        basis = "TTM" if str(data.get("cash_flow_basis", "")).startswith("ttm") else "Annual"
        base_rows = [(f"{basis} Reported Free Cash Flow", fmt_money(inputs.get("reported_free_cash_flow"), currency)),
                     ("SBC Deducted", fmt_money(inputs.get("stock_based_compensation"), currency) if inputs.get("stock_based_compensation_deducted") else "N/A"),
                     ("Median Historical Cash Flow Margin", _rate(inputs.get("normalized_margin")))]
        recovery = data.get("recovery_scenario")
        if recovery:
            base_rows = base_rows[:2] + [
                ("Historical Recovery Target", fmt_money(inputs.get("recovery_cash_flow"), currency)),
                ("Current CAPEX / Adjusted Operating CF", _rate(inputs.get("current_capex_burden"))),
                ("Median Historical CAPEX / Adjusted Operating CF", _rate(inputs.get("historical_capex_burden"))),
                ("Recovery Period", _years(inputs.get("recovery_years"))),
            ]
            detail += paragraph("Year 1 retains the nonpositive adjusted cash flow. Cash flow then recovers linearly to the median nominal adjusted cash flow of three preceding comparable annual periods by the end of the recovery period. This is a scenario, not a maintenance CAPEX estimate.", "adam-detail-note")
        if inputs.get("revenue") is None:
            detail += paragraph("Comparable revenue for this cash flow period unavailable.", "adam-detail-note")
        source = inputs.get("growth_source")
        if source == "recovery_conservative":
            detail += paragraph("After recovery, initial growth is assumed 0% and converges to terminal growth.", "adam-detail-note")
        elif source == "damped_historical_growth":
            base_rows += [("Historical Cash Flow CAGR", _rate(inputs.get("historical_fcf_cagr"))),
                          ("Historical Revenue CAGR", _rate(inputs.get("historical_revenue_cagr")))]
            detail += paragraph("Initial growth = half the lower historical CAGR, bounded −10% to 25%; fades linearly to terminal growth.", "adam-detail-note")
        elif source == "no_comparable_history":
            detail += paragraph("Insufficient comparable history: initial growth assumed 0%; not a forecast.", "adam-detail-note")
        else:
            detail += paragraph("Explicit initial growth assumption" + (" after recovery" if recovery else "") + "; fades linearly to terminal growth.", "adam-detail-note")
        detail += paragraph("All reported CAPEX deducted; maintenance CAPEX and normalized working capital are not separately established. Positive base cash flow is capped at the recent median cash flow margin × current revenue when comparable.", "adam-detail-note")
        if not inputs.get("stock_based_compensation_deducted"):
            detail += paragraph("SBC unavailable; no separate adjustment. Cash flow may be overstated.", "adam-detail-note")
    if operating_model:
        base_rows = [
            ("Reported Free Cash Flow", fmt_money(inputs.get("reported_free_cash_flow"), currency)),
            ("SBC Deducted", fmt_money(inputs.get("stock_based_compensation"), currency) if inputs.get("stock_based_compensation_deducted") else "N/A"),
            ("Adjusted Operating CF", fmt_money(inputs.get("adjusted_operating_cash_flow"), currency)),
            ("Current Total CAPEX", fmt_money(inputs.get("current_capex"), currency)),
            ("Current CAPEX / Adjusted OCF", _rate(inputs.get("current_capex_burden"))),
            ("Scenario Normalized CAPEX / OCF", _rate(assumptions.get("capex_target_ratio"))),
            ("Terminal CAPEX / OCF", _rate(assumptions.get("terminal_capex_ratio"))),
            ("Historical Adjusted OCF CAGR", _rate(inputs.get("historical_operating_cagr"))),
            ("Historical Revenue CAGR", _rate(inputs.get("historical_revenue_cagr"))),
        ]
        detail = paragraph("Operating cash grows separately from CAPEX. Initial growth fades toward the terminal rate. Bear/Base/Bull vary initial growth by −5/0/+5 pp and use the highest/median/lowest of the last three comparable annual investment ratios. Higher growth adds investment intensity during the transition. All projected CAPEX is deducted.", "adam-detail-note")
        detail += paragraph("The investment ratio converges over the forecast horizon; this is a scenario assumption, not a verified maintenance CAPEX split. Negative projected cash flows are retained. The model does not separately value excess assets.", "adam-detail-note")
        if v3 and linked:
            label = "Depreciation" if inputs.get("depreciation_metric") == "depreciation" else "Total D&A"
            base_rows[5:6] = [
                (label + " Observation", fmt_money(inputs.get("depreciation_observation"), currency)),
                ("Replacement CAPEX / OCF (Proxy)", _rate(assumptions.get("maintenance_capex_ratio"))),
                *(
                    [("Scenario Net CAPEX / OCF", _rate(assumptions.get("net_capex_burden"))),
                     ("Investment Reference Growth", _rate(assumptions.get("investment_reference_growth")))]
                    if intensity_linked else
                    [("Incremental OCF / Net CAPEX", _rate(assumptions.get("incremental_cash_yield")))]
                ),
                ("Initial Excess CAPEX / OCF", _rate(assumptions.get("transition_capex_ratio"))),
            ]
            detail = paragraph("CAPEX combines replacement investment approximated by depreciation, incremental physical investment for next-year OCF growth, and a declining excess current investment burden. All projected CAPEX is deducted; negative cash flows are retained.", "adam-detail-note")
            if intensity_linked:
                detail += paragraph("Net CAPEX intensity uses the upper quartile, median and lower quartile of three comparable annual (CAPEX minus depreciation) / adjusted OCF ratios. It scales with next-year positive growth relative to historical reference growth (capped at 25%; below 5% use the intensity fallback). These are physical investment sensitivity assumptions, not causal ROIC or measured maintenance CAPEX.", "adam-detail-note")
            else:
                detail += paragraph("Incremental cash sensitivity uses low/median/high observed gains per prior-year net CAPEX in Bear/Base/Bull. It is not causal ROIC. Depreciation is not measured maintenance CAPEX; the decline in excess CAPEX is a scenario, not an observed forecast. No separate excess asset valuation.", "adam-detail-note")
            detail += paragraph("Depreciation period: " + str(inputs.get("depreciation_period_end", "N/A")), "adam-detail-note")
        elif v3:
            detail += paragraph(
                "Growth-linked investment estimate unavailable: comparable depreciation, positive net CAPEX and historical reference growth of at least 5% are required. Historical total CAPEX intensity is a fallback, not an estimated maintenance/growth split."
                if v5 else "Growth-linked investment estimate unavailable: comparable depreciation, positive net CAPEX and subsequent cash gains are required. Historical total CAPEX intensity is a fallback, not an estimated maintenance/growth split.",
                "adam-detail-note")
        if v3:
            detail += paragraph("Automatic Base initial growth uses the lower comparable adjusted OCF and revenue CAGR (−10% to 25%); manual assumptions override it. Growth fades to the terminal rate.", "adam-detail-note")
        if v4:
            detail = detail.replace("No separate excess asset valuation.", "").replace("The model does not separately value excess assets.", "")
            detail = detail.replace("Bear/Base/Bull vary initial growth by −5/0/+5 pp", "Bear/Base/Bull vary initial growth")
            if v5:
                detail = detail.replace("the highest/median/lowest of the last three comparable annual investment ratios", "the upper quartile/median/lower quartile of the last three comparable annual investment ratios")
                detail += paragraph("All cases use centered initial growth sensitivity (−5/0/+5 percentage points, narrowed near −100%). The historical Base growth cap does not cap Bull. No market-price calibration.", "adam-detail-note")
            elif inputs.get("growth_scenario_source") == "comparable_annual_range":
                detail += paragraph("Bear/Bull initial growth use the bounded historical annual range around the Base CAGR. No market-price calibration.", "adam-detail-note")
            else:
                detail += paragraph("Manual or limited-history growth scenarios use −5/0/+5 percentage-point sensitivity.", "adam-detail-note")
            if inputs.get("ocf_normalization") == "historical_margin_convergence":
                base_rows += [
                    ("Current Adjusted OCF / Revenue", _rate(inputs.get("current_ocf_margin"))),
                    ("Scenario OCF / Revenue Target", _rate(inputs.get("normalized_ocf_margins", {}).get(data.get("scenario")))),
                ]
                detail += paragraph("Cash conversion gradually converges to the selected historical margin. This is not a forecast of working capital.", "adam-detail-note")
            liquid = inputs.get("liquid_asset_adjustment", {})
            if liquid.get("status") == "applied":
                base_rows += [
                    ("Cash and Equivalents", fmt_money(liquid.get("reported_cash"), currency)),
                    ("Eligible Current Debt Securities", fmt_money(liquid.get("included_debt_securities"), currency)),
                    ("Operating Liquidity Reserve", fmt_money(liquid.get("reserve"), currency)),
                    ("Gross Interest Removed from OCF", fmt_money(liquid.get("nonoperating_interest_removed"), currency)),
                ]
                detail += paragraph("Only reconciled surplus liquid assets are added. Reserve = three months of reported operating expense. Gross nonoperating interest is removed from OCF as a conservative accrual proxy; debt interest is retained and net borrowing assumed zero. Other assets are not separately valued.", "adam-detail-note")
            else:
                detail += paragraph("Separate liquid assets not added: " + str(liquid.get("reason", "Unverified inputs.")), "adam-detail-note")
        if not inputs.get("historical_capex_burdens"):
            detail += paragraph("Insufficient comparable investment history; current CAPEX ratio is held constant.", "adam-detail-note")
        if not inputs.get("stock_based_compensation_deducted"):
            detail += paragraph("SBC unavailable; no separate adjustment. Cash flow may be overstated.", "adam-detail-note")
    key = card("DCF Key Assumptions", "settings", metric_table(base_rows + [
        ("Base Cash Flow Proxy" if new_model or operating_model else "Base Free Cash Flow", fmt_money(assumptions.get("base_cash_flow"), currency)),
        ("Post-recovery Initial Growth" if data.get("recovery_scenario") else "Initial Operating CF Growth" if operating_model else "Initial Cash Flow Growth" if new_model else "Annual FCF Growth", _rate(assumptions.get("growth_rate"))),
        ("Terminal Growth", _rate(assumptions.get("terminal_growth_rate"))),
        ("Cost of Equity", _rate(assumptions.get("discount_rate"))),
        ("Forecast Period", _years(assumptions.get("years"))),
    ]) + detail + (paragraph("Cash flow is a proxy for FCFE. Estimates depend on assumptions.", "adam-detail-note")
          if data else "")
        + (paragraph("Cash flow period: " + str(data["cash_flow_period_end"]), "adam-detail-note")
           if data.get("cash_flow_period_end") else "")
        + (paragraph("Shares observation: " + str(data["shares_outstanding_date"]), "adam-detail-note")
           if data.get("shares_outstanding_date") else ""))
    projection = cash_flow_projection(data)
    series = [("Projected Cash Flow" if new_model or operating_model else "Projected FCF", [value/1e9 for _, value in projection])]
    if operating_model and projection:
        path = assumptions["forecast_operating_cash_flows"]
        series = [("Adjusted Operating CF", [row["operating_cash_flow_after_sbc"]/1e9 for row in path]),
                  ("CAPEX", [row["capex"]/1e9 for row in path]), *series]
    projected = card("Projected Cash Flows", "bars",
                     chart([label for label, value in projection], series,
                           f"{currency}, billions" if currency else "Billions")
                     if projection else paragraph("No reconciled cash flow assumptions were recorded.",
                                                  "adam-detail-muted"))
    components = valuation_breakdown(data)
    if bridge:
        breakdown_body = metric_table([
            ("Forecast Cash Flows", money("pv_forecast_cash_flows")),
            ("Terminal Value", money("pv_terminal_value")),
            *liquid_rows,
        *equity_rows,
        ], emphasize_last=True) + paragraph("Signed common-equity reconciliation; a proportional donut is not applicable.", "adam-detail-note")
    elif (data.get("recovery_scenario") or operating_model) and not components and number(data.get("pv_forecast_cash_flows")) is not None:
        # A donut cannot faithfully represent negative discounted components.
        breakdown_body = metric_table([
            ("Forecast Cash Flows", money("pv_forecast_cash_flows")),
            ("Terminal Value", money("pv_terminal_value")),
            *liquid_rows,
            ("Present Value", money("intrinsic_equity_value")),
        ], emphasize_last=True) + paragraph("Signed components; a proportional donut is not applicable.", "adam-detail-note")
    else:
        breakdown_body = donut(components, "Present Value", money("intrinsic_equity_value"))
    breakdown = card("Valuation Breakdown", "pie", breakdown_body)
    return ('<div class="adam-detail-dashboard">' + card("Valuation Summary", "calculator", summary)
            + grid([dcf, key]) + grid([projected, breakdown]) + "</div>")


def render_valuation(result):
    import streamlit as st
    from adam.ui.session import company_quote, successful_records

    records = successful_records(result)
    identity = company_quote(result)
    options = valuation_options(records, identity.get("symbol"))
    selected = None
    if options:
        selected = options[0]
        if len(options) > 1:
            def label(index):
                data = options[index]
                assumptions = data.get("assumptions", {})
                return (f"Scenario {index+1} · Growth {_rate(assumptions.get('growth_rate'))}"
                        f" · Cost of equity {_rate(assumptions.get('discount_rate'))}"
                        f" · Terminal {_rate(assumptions.get('terminal_growth_rate'))}")
            index = st.selectbox("DCF scenario", range(len(options)), format_func=label,
                                 key="valuation-scenario-" + str(st.session_state.active_research))
            selected = options[index]
    elif any(record.get("tool") == "value_company" and not record["data"].get("share_listing_checked")
             for record in records):
        st.caption("Saved valuation predates share-basis validation. Run a new analysis to verify it.")
    elif any(record.get("tool") == "value_company" and record.get("status") != "success"
             for record in result.get("tool_records", [])):
        st.caption("The valuation tool could not establish a valid result. See the saved research report for details.")
        for record in result.get("tool_records", []):
            if record.get("tool") == "value_company" and record.get("status") != "success":
                error = record.get("content")
                if isinstance(error, str) and error:
                    st.caption(error[:300])
    elif not options:
        st.caption("No DCF tool result is recorded. Run a full company analysis with an approved DCF scenario, "
                   "or request valuation with explicit assumptions.")
    if selected:
        cases = [case for case in valuation_scenarios(selected) if case.get("status") == "success"]
        if cases:
            names = [case["scenario"] for case in cases]
            name = st.selectbox("Valuation case", names, index=names.index("Base") if "Base" in names else 0,
                                key="valuation-case-" + str(st.session_state.active_research))
            selected = cases[names.index(name)]
    st.html(valuation_html(selected))
