"""Render recorded, share-basis-validated equity DCF estimates."""

from html import escape

from adam.ui.dashboard_components import (
    card, chart, donut, fmt_money, fmt_pct, grid, metric_table, paragraph,
)
from adam.ui.dashboard_data import (
    cash_flow_projection, number, valuation_breakdown, valuation_options,
)


def _rate(value):
    value = number(value)
    return fmt_pct(value * 100 if value is not None else None)


def _years(value):
    value = number(value)
    return f"{int(value)} years" if value is not None and value.is_integer() else "—"


def valuation_html(data):
    """Build the five approved DCF cards using a single recorded scenario."""
    data = data or {}
    currency = data.get("currency", "")
    assumptions = data.get("assumptions", {})
    def money(key, compact=True):
        return fmt_money(data.get(key), currency, compact=compact)
    margin = number(data.get("margin_of_safety_pct"))
    cls = "adam-positive" if margin is not None and margin > 0 else (
        "adam-negative" if margin is not None and margin < 0 else "")
    summary = '<div class="adam-valuation-hero">'
    for label, value, color in (
        ("Intrinsic Value per Share", money("intrinsic_value_per_share", False), "adam-detail-gold"),
        ("Price Used in DCF", money("market_price", False), ""),
        ("Margin of Safety", fmt_pct(margin), cls),
    ):
        summary += f'<div><span>{escape(label)}</span><strong class="{color}">{escape(value)}</strong></div>'
    summary += "</div>"
    if data.get("market_price_date"):
        summary += paragraph("Market price observation: " + str(data["market_price_date"]), "adam-detail-note")
    if not data:
        summary += paragraph("No validated company DCF was recorded for this analysis.", "adam-detail-note")
    dcf = card("DCF Valuation", "layers", metric_table([
        ("Present Value of Cash Flows", money("pv_forecast_cash_flows")),
        ("Present Value of Terminal Value", money("pv_terminal_value")),
        ("Equity Value", money("intrinsic_equity_value")),
        ("Shares Outstanding", fmt_money(assumptions.get("shares_outstanding"))),
        ("Intrinsic Value per Share", money("intrinsic_value_per_share", False)),
    ], emphasize_last=True))
    key = card("DCF Key Assumptions", "settings", metric_table([
        ("Base Free Cash Flow", fmt_money(assumptions.get("base_cash_flow"), currency)),
        ("Annual FCF Growth", _rate(assumptions.get("growth_rate"))),
        ("Terminal Growth", _rate(assumptions.get("terminal_growth_rate"))),
        ("Cost of Equity", _rate(assumptions.get("discount_rate"))),
        ("Forecast Period", _years(assumptions.get("years"))),
    ]) + (paragraph("Cash flow is a proxy for FCFE. Estimates depend on assumptions.", "adam-detail-note")
          if data else "")
        + (paragraph("Cash flow period: " + str(data["cash_flow_period_end"]), "adam-detail-note")
           if data.get("cash_flow_period_end") else "")
        + (paragraph("Shares observation: " + str(data["shares_outstanding_date"]), "adam-detail-note")
           if data.get("shares_outstanding_date") else ""))
    projection = cash_flow_projection(data)
    projected = card("Projected Cash Flows", "bars",
                     chart([label for label, value in projection],
                           [("Projected FCF", [value/1e9 for _, value in projection])],
                           f"{currency}, billions" if currency else "Billions")
                     if projection else paragraph("No reconciled cash flow assumptions were recorded.",
                                                  "adam-detail-muted"))
    breakdown = card("Valuation Breakdown", "pie", donut(
        valuation_breakdown(data), "Present Value", money("intrinsic_equity_value")
    ))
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
    st.html(valuation_html(selected))
