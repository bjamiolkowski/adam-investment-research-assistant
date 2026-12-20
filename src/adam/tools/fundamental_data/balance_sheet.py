"""Recover consolidated balance-sheet inputs from reconciled SEC iXBRL groups.

Company Facts excludes many dimensional facts. Only aggregate an explicitly
reported, complete business partition in the consolidated balance sheets.
Never infer missing debt or cash components as zero.
"""

from collections import defaultdict
from datetime import date
from decimal import Decimal
from functools import lru_cache
from adam.config import public_demo_enabled
import re

import httpx
from bs4 import BeautifulSoup

from adam.clients.sec_edgar_client import download_filing, get_company_submissions

_CONCEPTS = {
    "us-gaap:assets": "assets",
    "us-gaap:liabilities": "liabilities",
    "us-gaap:debtandcapitalleaseobligations": "debt_and_capital_lease_obligations",
    "us-gaap:cashandcashequivalentsatcarryingvalue": "cash_and_equivalents",
}
_AXES = {"srt:productorserviceaxis", "us-gaap:statementbusinesssegmentsaxis"}
_INPUTS = ("debt_and_capital_lease_obligations", "cash_and_equivalents")


def _local(name):
    return str(name).split(":")[-1].lower()


def _tags(node, name):
    return node.find_all(lambda tag: _local(tag.name) == name)


def _text(node):
    return " ".join(node.get_text(" ", strip=True).split())


def _amount(fact):
    if fact.get("xsi:nil") in {"true", "1"} or fact.get("sign") == "-":
        return None
    fmt = _local(fact.get("format", "")).replace("-", "")
    raw = re.sub(r"\s", "", _text(fact))
    if fmt in {"zerodash", "numdash", "fixedzero"} and raw in {"-", "—", "–", "0"}:
        raw = "0"
    elif fmt not in {"", "numdotdecimal", "numdotdecimalus", "numcommadot"}:
        return None
    if not re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", raw):
        return None
    try:
        scale = int(fact.get("scale", "0"))
        if not -6 <= scale <= 12:
            return None
        value = Decimal(raw.replace(",", "")) * Decimal(10) ** scale
        return float(value) if 0 <= value <= 10**16 else None
    except (ArithmeticError, ValueError):
        return None


def _one(values):
    return next(iter(values)) if len(values) == 1 and None not in values else None


def _tables(html, cik):
    soup = BeautifulSoup(html, "html.parser")
    contexts = {}
    for context in _tags(soup, "context"):
        ids, dates = _tags(context, "identifier"), _tags(context, "instant")
        if len(ids) != 1 or len(dates) != 1 or _text(ids[0]).zfill(10) != cik:
            continue
        members = _tags(context, "explicitmember")
        if _tags(context, "typedmember") or len(members) > 1:
            continue
        axis = members[0].get("dimension", "").lower() if members else ""
        if members and axis not in _AXES:
            continue
        member = _text(members[0]) if members else ""
        if axis and not member:
            continue
        contexts[context.get("id")] = (_text(dates[0]), axis, member)

    units = set()
    for unit in _tags(soup, "unit"):
        measures = _tags(unit, "measure")
        if (len(measures) == 1 and not _tags(unit, "divide")
                and _text(measures[0]).lower() == "iso4217:usd"):
            units.add(unit.get("id"))

    tables = defaultdict(lambda: defaultdict(set))
    for fact in _tags(soup, "nonfraction"):
        concept = _CONCEPTS.get(fact.get("name", "").lower())
        context = contexts.get(fact.get("contextref"))
        if concept is None or context is None or fact.get("unitref") not in units:
            continue
        table = fact.find_parent("table")
        if table is not None:
            tables[id(table)][(*context, concept)].add(_amount(fact))
    return list(tables.values())


def recover_balance_inputs(tables, end, assets, liabilities):
    """Use exact same-period USD anchors from Company Facts to qualify tables."""
    if not isinstance(assets, (int, float)) or not isinstance(liabilities, (int, float)):
        return {}
    if assets <= 0 or liabilities < 0:
        return {}
    asset_tables = [table for table in tables
                    if _one(table.get((end, "", "", "assets"), set())) == assets]
    debt_tables = [table for table in tables
                   if _one(table.get((end, "", "", "liabilities"), set())) == liabilities]
    results = defaultdict(set)
    # An explicitly reported undimensioned value in a qualified statement
    # requires no aggregation.
    for metric, relevant in zip(_INPUTS, (debt_tables, asset_tables)):
        for table in relevant:
            value = _one(table.get((end, "", "", metric), set()))
            bound = liabilities if metric == "debt_and_capital_lease_obligations" else assets
            if value is not None and value <= bound:
                results[metric].add(value)

    for asset_table in asset_tables:
        for axis in _AXES:
            groups = {
                member: _one(values)
                for (observed, dimension, member, concept), values in asset_table.items()
                if observed == end and dimension == axis and concept == "assets"
            }
            if (len(groups) < 2 or any(v is None or v <= 0 for v in groups.values())
                    or sum(groups.values()) != assets):
                continue
            # A complete, disjoint asset partition must reconcile exactly.
            # Each corresponding balance item must be explicitly present.
            for metric, relevant in zip(_INPUTS, (debt_tables, [asset_table])):
                for table in relevant:
                    components = {
                        member: _one(values)
                        for (observed, dimension, member, concept), values in table.items()
                        if observed == end and dimension == axis and concept == metric
                    }
                    if components.keys() != groups.keys() or None in components.values():
                        continue
                    if metric == "cash_and_equivalents" and any(
                        amount > groups[member] for member, amount in components.items()
                    ):
                        continue
                    amount = sum(components.values())
                    if metric == "debt_and_capital_lease_obligations" and amount > liabilities:
                        continue
                    results[metric].add(amount)
    return {
        metric: _one(values) for metric, values in results.items()
        if _one(values) is not None
    }


@lru_cache(maxsize=4 if public_demo_enabled() else 24)
def _annual_tables(cik, accession, document):
    url, html = download_filing(cik, accession, document)
    return url, _tables(html, cik)


def recover_annual_balance_inputs(cik, requests):
    """Recover requested fiscal dates from recent annual filings, newest first.

    Each request specifies the missing metrics and reported consolidated
    asset/liability anchors. Only aligned current/comparative annual dates
    are considered; a failed fetch leaves the data unavailable.
    """
    recent = get_company_submissions(cik).get("filings", {}).get("recent", {})
    fields = ("form", "reportDate", "filingDate", "accessionNumber", "primaryDocument")
    filings = sorted(
        ((report, filed, form, accession, doc)
         for form, report, filed, accession, doc in zip(
             *(recent.get(field, []) for field in fields), strict=True)
         if form in {"10-K", "10-K/A"} and report and filed >= report),
        reverse=True,
    )
    pending = {end: set(request["metrics"]) for end, request in requests.items()}
    observations, warnings = {}, []
    for report, filed, form, accession, doc in filings:
        dates = []
        try:
            for end, missing in pending.items():
                lag = (date.fromisoformat(report) - date.fromisoformat(end)).days
                if missing and (lag == 0 or 350 <= lag <= 380):
                    dates.append(end)
        except ValueError:
            continue
        if not dates:
            continue
        try:
            url, tables = _annual_tables(cik, accession, doc)
        except (httpx.HTTPError, ValueError) as error:
            warnings.append(f"SEC balance-sheet retrieval failed for {accession} ({type(error).__name__}).")
            continue
        for end in dates:
            request = requests[end]
            values = recover_balance_inputs(tables, end, request["assets"], request["liabilities"])
            for metric in pending[end] & values.keys():
                observations.setdefault(metric, {})[end] = {
                    "end": end, "val": values[metric],
                    "xbrl_tag": ("DebtAndCapitalLeaseObligations"
                                 if metric == "debt_and_capital_lease_obligations"
                                 else "CashAndCashEquivalentsAtCarryingValue"),
                    "derived": True,
                    "filing": {"form": form, "report_date": report, "filing_date": filed,
                               "accession_number": accession, "source": url, "cik": cik},
                }
            pending[end] -= values.keys()
        if not any(pending.values()):
            break
    return observations, warnings
