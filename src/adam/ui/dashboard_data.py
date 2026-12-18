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
        if data not in options:
            options.append(data)
    return options


def cash_flow_projection(data):
    """Reproduce the exact deterministic DCF cash flow growth assumptions."""
    a = data.get("assumptions", {})
    base, growth, discount, years = (number(a.get(key)) for key in
                                       ("base_cash_flow", "growth_rate", "discount_rate", "years"))
    if (base is None or base <= 0 or growth is None or growth <= -1
            or discount is None or discount <= 0 or years is None
            or not years.is_integer() or not 1 <= years <= 50):
        return []
    cash_flow, pv, discount_factor = base, 0.0, 1.0
    projection = []
    for year in range(1, int(years) + 1):
        cash_flow *= 1 + growth
        discount_factor /= 1 + discount
        pv += cash_flow * discount_factor
        if not isfinite(cash_flow) or not isfinite(pv):
            return []
        projection.append((f"Year {year}", cash_flow))
    recorded = number(data.get("pv_forecast_cash_flows"))
    if recorded is None or not isclose(pv, recorded, rel_tol=1e-8, abs_tol=0.01):
        return []
    return projection


def valuation_breakdown(data):
    forecast, terminal, total = (number(data.get(key)) for key in
                                ("pv_forecast_cash_flows", "pv_terminal_value", "intrinsic_equity_value"))
    if (forecast is None or terminal is None or total is None or forecast < 0
            or terminal < 0 or total <= 0
            or not isclose(forecast + terminal, total, rel_tol=1e-8, abs_tol=0.01)):
        return []
    return [("Forecast Cash Flows", forecast), ("Terminal Value", terminal)]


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
    """List retrieved filing passages by actual accession, not guessed usage."""
    documents = {}
    for record in records:
        if record.get("tool") != "search_company_filings":
            continue
        data = record["data"]
        metadata = {row.get("accession_number"): row for row in data.get("filings", [])
                    if isinstance(row, dict)}
        for chunk in data.get("results", []):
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
