"""Show the provenance actually present in a saved research result."""

from html import escape

from adam.ui.dashboard_components import card, data_table, grid, link, paragraph, bullets
from adam.ui.dashboard_data import document_register, source_details, sec_url


def sources_html(records, failed_tools=(), display_quote=None):
    docs = document_register(records)
    details = source_details(records)
    table = (data_table(
        ["Form", "Reporting Period End", "Filing Date", "Accession Number", "Source"],
        [[doc["form"] or "—", doc["report_date"] or "—", doc["filing_date"] or "—",
          doc["accession_number"], link(doc["url"], "View filing")] for doc in docs],
        links=True,
    ) if docs else paragraph("No SEC filing passages were retrieved in this analysis.", "adam-detail-muted"))
    register = card("Document Register (SEC)", "document",
                    paragraph("Filings with recorded retrieved passages.", "adam-detail-subtitle") + table,
                    "adam-document-table")
    if details["financial"]:
        financial = paragraph("SEC Company Facts (XBRL)") + paragraph(
            "Reported financial observations and financial metrics.", "adam-detail-note")
        url = sec_url(details["company_facts_url"])
        if url:
            financial += '<div class="adam-source-link">' + link(url, "Company Facts") + '</div>'
        else:
            financial += '<div class="adam-source-link">' + link("https://www.sec.gov/edgar/sec-api-documentation",
                                                                 "SEC API documentation") + '</div>'
    else:
        financial = paragraph("No recorded SEC Company Facts results.", "adam-detail-muted")
    if details["market"]:
        market = (paragraph("Twelve Data")
                  + paragraph("Recorded market quotes, prices or exchange rates.", "adam-detail-note")
                  + '<div class="adam-source-link">' + link("https://twelvedata.com/", "Provider") + '</div>')
    else:
        market = paragraph("No market data recorded by research tools.", "adam-detail-muted")
    if display_quote:
        date = display_quote.get("datetime")
        market += paragraph("Header quote: Twelve Data (display only)"
                            + (f" · {date}" if date else "") + ".", "adam-detail-note")
        if not details["market"]:
            market += '<div class="adam-source-link">' + link("https://twelvedata.com/", "Provider") + '</div>' 
    notes = []
    if docs:
        notes.append("Filings: hierarchical retrieval of relevant source passages. Retrieval does not establish claim-level citation coverage.")
    if details["financial"]:
        notes.append("Financials: reported SEC XBRL observations and deterministic financial calculations.")
    if details["valuation"]:
        notes.append("Valuation: equity DCF using a free cash flow proxy, conditional on explicit assumptions.")
    notes.append("Unavailable or conflicting figures are withheld. Saved research results are historical snapshots; header quotes may refresh separately.")
    if failed_tools:
        notes.append("Tools without successful results: " + ", ".join(sorted(set(failed_tools))) + ".")
    method = bullets(notes, "No methodology recorded.")
    warnings = details["warnings"]
    if warnings:
        method += ('<details class="adam-detail-warnings"><summary>Recorded data warnings ('
                   + str(len(warnings)) + ')</summary><ul>'
                   + "".join(f'<li>{escape(value)}</li>' for value in warnings) + '</ul></details>')
    return ('<div class="adam-detail-dashboard">' + register
            + grid([card("Financial Data", "database", financial), card("Market Data", "bars", market)])
            + card("Methodology & Limitations", "info", method) + "</div>")


def render_sources(result, display_quote=None):
    import streamlit as st
    from adam.ui.session import successful_records

    failed = [str(record.get("tool")) for record in result.get("tool_records", [])
              if record.get("tool") and (record.get("status") != "success"
                 or (isinstance(record.get("data"), dict) and record["data"].get("status") == "error"))]
    st.html(sources_html(successful_records(result), failed, display_quote))
