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