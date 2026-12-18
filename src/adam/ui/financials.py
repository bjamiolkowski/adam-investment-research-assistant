"""Financials dashboard: annual results, cash flows and calculated ratios."""

from adam.ui.dashboard_components import (
    card, chart, data_table, fmt_money, fmt_pct, fmt_ratio, grid, metric_table, paragraph,
)
from adam.ui.dashboard_data import annual_cagr, financial_snapshot, number


def _year_labels(dates):
    years = [end[:4] for end in dates]
    return [year if years.count(year) == 1 else end for year, end in zip(years, dates)]


def financials_html(snapshot):
    """Render five cards from one consistent set of period-end observations."""
    currency, rows = snapshot["currency"], snapshot["rows"]
    dates = list(rows)
    labels = _year_labels(dates)
    latest = rows[dates[-1]] if dates else {}
    def values(key):
        return [rows[end].get(key) for end in dates]
    def billions(key):
        return [value / 1e9 if value is not None else None for value in values(key)]
    def amount(value):
        return "—" if value is None else f"{value / 1e9:,.1f}"
    headers = ["Metric", *labels, f"CAGR ({len(dates)-1}Y)" if len(dates)>1 else "CAGR"]
    metrics = [("Revenue", "revenue"), ("Gross Profit", "gross_profit"),
               ("Operating Income", "operating_income"), ("Net Income", "net_income"),
               ("Free Cash Flow", "free_cash_flow")]
    table = data_table(headers, [
        [label, *[amount(v) for v in values(key)], fmt_pct(annual_cagr(rows, key), signed=True)]
        for label, key in metrics
    ], signed_last=True) if dates else paragraph(snapshot["reason"], "adam-detail-muted")
    if dates:
        table = paragraph(f"Fiscal year end · {currency}, billions · Latest: {dates[-1]}", "adam-detail-subtitle") + table
        if snapshot.get("conflicts"):
            table += paragraph("Conflicting recorded values are withheld.", "adam-detail-note")
        if "gross_profit_derived" in snapshot and snapshot["gross_profit_derived"]:
            table += paragraph("Legacy gross profit reconstructed from recorded gross margin and revenue.",
                               "adam-detail-note")
    financial = card("Key Financials — Annual", "table", table)
    unit = f"{currency}, billions" if currency else "Billions"
    earnings = card("Revenue & Net Income", "growth",
                    chart(labels, [("Revenue", billions("revenue")),
                                   ("Net Income", billions("net_income"))], unit, label_first=True))
    margins = card("Margins", "percent", chart(labels, [
        ("Gross Margin", values("gross_margin_pct")),
        ("Operating Margin", values("operating_margin_pct")),
        ("Net Margin", values("net_margin_pct")),
    ], "%", line=True, height=235, legend_last=True))
    cash = card("Cash Flow Analysis", "layers", chart(labels, [
        ("Operating CF", billions("operating_cash_flow")),
        ("Free Cash Flow", billions("free_cash_flow")),
    ], unit))
    debt = number(latest.get("net_debt"))
    ratios = card("Key Ratios", "calculator",
                  paragraph(f"FY ended {dates[-1]}" if dates else "No annual data", "adam-detail-subtitle")
                  + metric_table([
                     ("ROE", fmt_pct(latest.get("roe_pct"))),
                     ("ROIC", fmt_pct(latest.get("roic_pct"))),
                     ("Debt / Equity", fmt_ratio(latest.get("debt_to_equity"))),
                     ("Interest Coverage", fmt_ratio(latest.get("interest_coverage"))),
                     ("Current Ratio", fmt_ratio(latest.get("current_ratio"))),
                     ("Net Cash / (Debt)", fmt_money(-debt if debt is not None else None, currency)),
                  ]))
    return ('<div class="adam-detail-dashboard">'
            + grid([financial, earnings], "financial-top") + grid([margins, cash, ratios], "three") + "</div>")


def render_financials(result):
    import streamlit as st
    from adam.ui.session import company_quote, successful_records

    identity = company_quote(result)
    snapshot = financial_snapshot(successful_records(result), identity.get("symbol"))
    st.html(financials_html(snapshot))
