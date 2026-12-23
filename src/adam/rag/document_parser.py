"""Parse SEC financial filings into structured text sections."""

import re
import warnings
from collections import Counter
from dataclasses import dataclass

from bs4 import (
    BeautifulSoup,
    Comment,
    NavigableString,
    Tag,
    XMLParsedAsHTMLWarning,
)

from adam.rag.document_loader import FilingDocument, FilingMetadata


@dataclass(frozen=True)
class FilingSection:
    """Text section extracted from a financial filing."""

    metadata: FilingMetadata
    source: str
    part: str | None
    item: str | None
    section: str
    text: str


_ANNUAL_SECTIONS = {
    "1": ("I", "Business"),
    "1A": ("I", "Risk Factors"),
    "1B": ("I", "Unresolved Staff Comments"),
    "1C": ("I", "Cybersecurity"),
    "2": ("I", "Properties"),
    "3": ("I", "Legal Proceedings"),
    "4": ("I", "Mine Safety Disclosures"),
    "5": (
        "II",
        "Market for Registrant's Common Equity, Related "
        "Stockholder Matters and Issuer Purchases of Equity Securities",
    ),
    "6": ("II", "Reserved"),
    "7": (
        "II",
        "Management's Discussion and Analysis of Financial "
        "Condition and Results of Operations",
    ),
    "7A": (
        "II",
        "Quantitative and Qualitative Disclosures About Market Risk",
    ),
    "8": ("II", "Financial Statements and Supplementary Data"),
    "9": (
        "II",
        "Changes in and Disagreements with Accountants on "
        "Accounting and Financial Disclosure",
    ),
    "9A": ("II", "Controls and Procedures"),
    "9B": ("II", "Other Information"),
    "9C": (
        "II",
        "Disclosure Regarding Foreign Jurisdictions that "
        "Prevent Inspections",
    ),
    "10": (
        "III",
        "Directors, Executive Officers and Corporate Governance",
    ),
    "11": ("III", "Executive Compensation"),
    "12": (
        "III",
        "Security Ownership of Certain Beneficial Owners and "
        "Management and Related Stockholder Matters",
    ),
    "13": (
        "III",
        "Certain Relationships and Related Transactions, "
        "and Director Independence",
    ),
    "14": ("III", "Principal Accountant Fees and Services"),
    "15": ("IV", "Exhibits and Financial Statement Schedules"),
    "16": ("IV", "Form 10-K Summary"),
}


_QUARTERLY_SECTIONS = {
    ("I", "1"): "Financial Statements",
    ("I", "2"): (
        "Management's Discussion and Analysis of Financial "
        "Condition and Results of Operations"
    ),
    ("I", "3"): (
        "Quantitative and Qualitative Disclosures About Market Risk"
    ),
    ("I", "4"): "Controls and Procedures",
    ("II", "1"): "Legal Proceedings",
    ("II", "1A"): "Risk Factors",
    ("II", "2"): "Unregistered Sales of Equity Securities and Use of Proceeds",
    ("II", "3"): "Defaults Upon Senior Securities",
    ("II", "4"): "Mine Safety Disclosures",
    ("II", "5"): "Other Information",
    ("II", "6"): "Exhibits",
}


_BLOCK_TAGS = {
    "address", "article", "blockquote", "div", "footer",
    "h1", "h2", "h3", "h4", "h5", "h6",
    "header", "li", "p", "pre", "section", "table",
}


_ITEM_PATTERN = re.compile(
    r"^item\s+(\d{1,2}[a-c]?)\s*[.\-–—:]?\s*(.*)$",
    re.IGNORECASE,
)

_HIDDEN_STYLE_PATTERN = re.compile(
    r"(?:display\s*:\s*none|visibility\s*:\s*hidden)\b",
    re.IGNORECASE,
)


def _normalize_text(text: str) -> str:
    """Normalize whitespace without changing financial values."""
    return re.sub(r"\s+", " ", text).strip()


def _normalize_heading(text: str) -> str:
    """Normalize a heading for comparison with SEC section names."""
    text = text.casefold().replace("’", "'")

    text = re.sub(
        r"\s*\(unaudited\)\s*$",
        "",
        text,
    )

    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _remove_hidden_elements(soup: BeautifulSoup) -> None:
    """Remove non-visible content and HTML metadata."""
    excluded_tags = {
        "head",
        "script",
        "style",
        "noscript",
        "template",
        "ix:header",
        "ix:hidden",
    }

    for tag in soup.find_all(True):
        if tag.decomposed:
            continue

        style = tag.get("style", "")

        if (
            tag.name in excluded_tags
            or tag.has_attr("hidden")
            or _HIDDEN_STYLE_PATTERN.search(style)
        ):
            tag.decompose()


def _extract_blocks(soup: BeautifulSoup) -> list[tuple[str, bool]]:
    """Extract text blocks while preserving inline text and table rows.

    Each block includes a flag indicating whether it contains
    an internal hyperlink, commonly used in filing tables of contents.
    """
    blocks: list[tuple[str, bool]] = []
    buffer: list[str] = []
    contains_internal_link = False

    def flush() -> None:
        nonlocal contains_internal_link

        text = _normalize_text("".join(buffer))

        if text:
            blocks.append((text, contains_internal_link))

        buffer.clear()
        contains_internal_link = False

    def walk(node, linked: bool = False) -> None:
        nonlocal contains_internal_link

        if isinstance(node, Comment):
            return

        if isinstance(node, NavigableString):
            buffer.append(str(node))
            contains_internal_link |= linked
            return

        if not isinstance(node, Tag):
            return

        if node.name == "a":
            href = node.get("href", "")
            linked = linked or href.startswith("#")

        if node.name in {"br", "hr"}:
            flush()
            return

        if node.name == "tr":
            flush()

            cells = node.find_all(
                ["td", "th"],
                recursive=False,
            )

            text = " | ".join(
                _normalize_text(cell.get_text(" ", strip=True))
                for cell in cells
            )

            has_link = linked or any(
                anchor.get("href", "").startswith("#")
                for anchor in node.find_all("a")
            )

            if text.strip(" |"):
                blocks.append((text, has_link))

            return

        is_block = node.name in _BLOCK_TAGS

        if is_block:
            flush()

        for child in node.children:
            walk(child, linked)

        if is_block:
            flush()

    root = soup.body if soup.body is not None else soup

    walk(root)
    flush()

    return blocks


def _match_heading(
    text: str,
    form: str,
) -> tuple[str, str, str] | None:
    """Identify a recognized SEC financial report section."""
    match = _ITEM_PATTERN.fullmatch(text)

    if match is None:
        return None

    item = match.group(1).upper()
    title = _normalize_heading(match.group(2))

    if not title:
        return None

    if form.startswith("10-K"):
        section = _ANNUAL_SECTIONS.get(item)

        if section is None:
            return None

        part, name = section

        if title == _normalize_heading(name):
            return part, item, name

    elif form.startswith("10-Q"):
        for (part, section_item), name in _QUARTERLY_SECTIONS.items():
            if (
                item == section_item
                and title == _normalize_heading(name)
            ):
                return part, item, name

    return None


def parse_filing(document: FilingDocument) -> list[FilingSection]:
    """Parse an SEC filing into text sections.

    Recognizes standard annual and quarterly report headings,
    excludes linked table-of-contents entries from heading detection,
    and retains unclassified text when section identification
    is uncertain.

    Args:
        document: Financial filing containing HTML and source metadata.

    Returns:
        Ordered list of extracted filing sections.

    Raises:
        ValueError: If the document contains no readable text.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(document.content, "lxml")

    _remove_hidden_elements(soup)

    blocks = _extract_blocks(soup)

    if not blocks:
        raise ValueError("Filing contains no readable text.")

    headings = {}

    for index, (text, linked) in enumerate(blocks):
        if linked:
            continue

        heading = _match_heading(text, document.metadata.form)

        if heading is not None:
            headings[index] = heading

    heading_counts = Counter(headings.values())

    sections: list[FilingSection] = []
    current_heading: tuple[str, str, str] | None = None
    current_blocks: list[str] = []

    def flush_section() -> None:
        if not current_blocks:
            return

        if (
            current_heading is not None
            and heading_counts[current_heading] == 1
        ):
            part, item, section = current_heading
        else:
            part = None
            item = None
            section = "Unclassified"

        sections.append(
            FilingSection(
                metadata=document.metadata,
                source=document.source,
                part=part,
                item=item,
                section=section,
                text="\n\n".join(current_blocks),
            )
        )

        current_blocks.clear()

    for index, (text, _) in enumerate(blocks):
        if index in headings:
            flush_section()
            current_heading = headings[index]

        current_blocks.append(text)

    flush_section()

    return sections

def segment_table_score(text: str) -> int:
    """Rank filing parents containing likely segment revenue tables."""
    lowered = text.casefold()
    rows = [line for line in lowered.splitlines() if "|" in line]
    numeric_rows = sum(bool(re.search(r"\d[\d,]*\s*\|", row)) for row in rows)
    if numeric_rows < 2:
        return 0
    score = 0
    if re.search(r"reportable segment|business segment|segment operating performance", lowered):
        score += 4
    if re.search(r"(revenue|net sales)\s+(by|from).*segment|"
                 r"(by|of our)\s+(reportable |business )?segments?", lowered):
        score += 5
    if re.search(r"revenues?, profitability, and expense information about (?:our|the) segments", lowered):
        score += 8
    if re.search(r"disaggregated by reportable segment", lowered):
        score += 8
    if re.search(r"reconcil\w+ of revenues|total (net sales|revenues|operating businesses)", lowered):
        score += 3
    if re.search(r"\b(millions|billions|thousands)\b", lowered):
        score += 2
    if not re.search(r"\b(revenues?|net sales)\b", lowered):
        return 0
    return score


def extract_segment_table(text: str, report_date: str) -> dict:
    """Read complete, explicitly labelled segment revenue tables.

    Supports row-oriented disclosures and column-oriented financial tables.
    Rejects incomplete, ambiguous or non-reconciling tables. Uses reported
    numbers, never inferred residuals. Dollar units in domestic filings are
    checked against the USD consolidated observations by the caller when
    available.
    """
    from decimal import Decimal, InvalidOperation

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    year = report_date[:4]
    number_pattern = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")

    def cells(line):
        return [cell.strip() for cell in line.split("|")
                if cell.strip() and cell.strip() not in {"$", "%"}]

    def amount(cell):
        if cell in {"—", "–", "-"}:
            return Decimal(0)
        cell = cell.strip().removeprefix("$").strip()
        negative = cell.startswith("(") and cell.endswith(")") or cell.startswith("-")
        if negative:
            cell = cell[1:-1].strip() if cell.startswith("(") else cell[1:].strip()
        if not number_pattern.fullmatch(cell):
            return None
        try:
            value = Decimal(cell.replace(",", ""))
            return -value if negative else value
        except InvalidOperation:
            return None

    def labels(row):
        return [cell for cell in cells(row) if cell != year]

    def scale(context):
        if re.search(r"\b(?:CAD|AUD|HKD|EUR|GBP|JPY|CNY)\b|Canadian dollars",
                     context, re.I):
            return None
        matches = re.findall(r"\b(?:in|dollars in|\$ in)\s+(millions|billions|thousands)\b",
                             context, re.I)
        # Standard headings such as "(in millions)" and "($ in millions)".
        if not matches or len(set(m.lower() for m in matches)) != 1:
            return None
        return {"millions": 10**6, "billions": 10**9, "thousands": 10**3}[matches[0].lower()]

    adjustment_names = {
        "hedging gains (losses)", "hedging losses (gains)",
        "intersegment eliminations", "inter-segment eliminations",
        "eliminations",
    }

    def build(names, values, factor, evidence, context, *, allow_adjustments=False):
        if not factor or len(names) != len(values) - 1 or len(names) < 2:
            return {}
        if any(value is None for value in values):
            return {}
        adjustments = []
        segments = []
        for name, value in zip(names, values[:-1], strict=True):
            entry = {"name": name, "revenue": float(value * factor), "evidence": evidence}
            if allow_adjustments and name.casefold() in adjustment_names:
                adjustments.append(entry)
            elif value < 0:
                return {}
            elif value > 0:
                segments.append(entry)
        if not segments:
            return {}
        total = values[-1]
        if total <= 0 or sum(values[:-1]) != total:
            return {}
        if len(set(name.casefold() for name in names)) != len(names):
            return {}
        if any(not name or re.search(r"\b(total|subtotal)\b", name, re.I)
               for name in names):
            return {}
        if "$" not in evidence and not re.search(r"\bUSD\b|dollars", context, re.I):
            return {}
        return {
            "period_end": report_date,
            "currency": "USD",
            "total_revenue": float(total * factor),
            "total_evidence": evidence,
            "segments": segments,
            **({"reconciliation_adjustments": adjustments} if adjustments else {}),
        }

    # Column-oriented: explicit reportable segment context followed by
    # a header ending in Total and a revenue/net sales row for the latest year.
    for index, line in enumerate(lines):
        if "|" not in line:
            continue
        header = labels(line)
        if len(header) < 3 or header[-1].casefold() not in {"total", "consolidated"}:
            continue
        if any(amount(cell) is not None for cell in header):
            continue
        context = "\n".join(lines[max(0, index - 12):index + 1])
        if not re.search(r"reportable segment|business segment|segment information", context, re.I):
            continue
        subsequent = lines[index + 1:index + 23]
        for offset, row in enumerate(subsequent):
            rc = cells(row)
            if not rc:
                continue
            before = "\n".join(lines[max(0, index - 12):index + offset + 2])
            # Use only the first revenue row for the current-year table.
            date_context = "\n".join(lines[max(0, index - 2):index + offset + 1])
            years = re.findall(r"\b20\d{2}\b", date_context)
            if not years or years[-1] != year:
                continue
            labelled = rc[0].casefold() in {"revenue", "revenues", "net sales", "total revenues", "total net sales"}
            if labelled and len(rc) == len(header) + 1:
                result = build(header[:-1], [amount(cell) for cell in rc[1:]],
                               scale(before), row, before)
                if result:
                    return result

            # A disaggregation table may report contract revenue, other
            # revenue, then an unlabeled grand-total row. Verify each column.
            if (offset >= 2 and len(rc) == len(header)
                    and all(amount(cell) is not None for cell in rc)):
                previous = cells(subsequent[offset - 1])
                subtotal = cells(subsequent[offset - 2])
                if (previous and subtotal and previous[0].casefold() == "other revenues"
                        and subtotal[0].casefold() == "total"
                        and len(previous) == len(subtotal) == len(rc) + 1):
                    totals = [amount(cell) for cell in rc]
                    extra = [amount(cell) for cell in previous[1:]]
                    contracts = [amount(cell) for cell in subtotal[1:]]
                    if (None not in extra + contracts
                            and all(a + b == c for a, b, c in zip(extra, contracts, totals))):
                        result = build(header[:-1], totals, scale(before), row, before)
                        if result:
                            return result

    # Row-oriented: select the exact fiscal-year column, independent of
    # ordering. Mixed-metric segment notes must identify the revenue section.
    for index, line in enumerate(lines):
        direct = re.search(r"(revenues?|net sales)\s+by\s+(reportable |business )?segments?", line, re.I)
        mixed = re.search(
            r"revenues?, profitability, and expense information about (?:our|the) segments",
            line, re.I,
        )
        if not (direct or mixed) or "|" in line:
            continue
        names, values, evidence, context = [], [], [], [line]
        year_column, year_count = None, 0
        in_revenues = bool(direct)
        for row in lines[index + 1:index + 36]:
            context.append(row)
            rc = cells(row)
            if not names:
                if rc and rc[0].casefold().rstrip(":") in {"revenue", "revenues", "net sales"} and len(rc) == 1:
                    in_revenues = True
                    continue
                years = rc[1:] if rc and rc[0].casefold() in {"year", "segment"} else rc
                if years and all(re.fullmatch(r"20\d{2}", y) for y in years):
                    # Duplicate years often represent a quarterly and YTD
                    # column pair, which cannot be treated as annual data.
                    if len(set(years)) != len(years) or year not in years:
                        break
                    year_column, year_count = years.index(year), len(years)
                    continue
            if len(rc) < 2 or "|" not in row:
                if names:
                    break
                continue
            if not in_revenues or year_column is None:
                continue
            if len(rc) != year_count + 1 or amount(rc[0]) is not None:
                break
            row_values = [amount(cell) for cell in rc[1:]]
            if any(value is None for value in row_values):
                break
            value = row_values[year_column]
            if rc[0].casefold() in {"total", "total revenues", "total revenue", "total net sales"}:
                result = build(
                    names, [*values, value], scale("\n".join(context)),
                    "\n".join([*evidence, row]), "\n".join(context),
                    allow_adjustments=True,
                )
                if result:
                    return result
                break
            names.append(rc[0])
            values.append(value)
            evidence.append(row)
    return {}
