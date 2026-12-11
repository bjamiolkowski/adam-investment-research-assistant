"""Unit tests for SEC financial filing parsing."""

import pytest

from adam.rag.document_loader import FilingDocument, FilingMetadata
from adam.rag.document_parser import parse_filing


def _make_document(
    html: str,
    form: str = "10-K",
) -> FilingDocument:
    """Create a representative financial filing for parser tests."""
    return FilingDocument(
        metadata=FilingMetadata(
            ticker="NVDA",
            cik="0001045810",
            accession_number="0001045810-26-000001",
            form=form,
            report_date="2026-01-25",
            filing_date="2026-02-25",
            primary_document="report.htm",
        ),
        source="https://www.sec.gov/example.htm",
        content=html.encode("utf-8"),
    )


def test_annual_sections():
    document = _make_document("""
        <html>
            <body>
                <a href="#business">Item 1. Business</a>
                <div id="business">Item 1. Business</div>
                <p>The company develops computing platforms.</p>
                <div>Item 1A. Risk Factors</div>
                <p>Supply chain disruptions may affect operations.</p>
            </body>
        </html>
    """)

    sections = parse_filing(document)

    classified = [
        section for section in sections
        if section.item is not None
    ]

    assert len(classified) == 2

    assert classified[0].item == "1"
    assert classified[0].section == "Business"
    assert "computing platforms" in classified[0].text

    assert classified[1].item == "1A"
    assert classified[1].section == "Risk Factors"
    assert "Supply chain disruptions" in classified[1].text

    assert all(
        section.metadata == document.metadata
        and section.source == document.source
        for section in sections
    )


def test_quarterly_sections():
    document = _make_document(
        """
        <html>
            <body>
                <div>Part I. Financial Information</div>
                <div>Item 1. Financial Statements (Unaudited)</div>
                <p>Consolidated financial statements.</p>

                <div>Part II. Other Information</div>
                <div>Item 1. Legal Proceedings</div>
                <p>Information about pending litigation.</p>
            </body>
        </html>
        """,
        form="10-Q",
    )

    sections = parse_filing(document)

    classified = [
        section for section in sections
        if section.item is not None
    ]

    assert len(classified) == 2

    assert classified[0].part == "I"
    assert classified[0].item == "1"
    assert classified[0].section == "Financial Statements"
    assert "(Unaudited)" in classified[0].text

    assert classified[1].part == "II"
    assert classified[1].item == "1"
    assert classified[1].section == "Legal Proceedings"


def test_hidden_elements_are_removed():
    document = _make_document("""
        <html>
            <head>
                <title>Hidden metadata</title>
            </head>
            <body>
                <ix:header>
                    <ix:hidden>
                        <span>Hidden XBRL value</span>
                    </ix:hidden>
                </ix:header>

                <div style="display: none">
                    <span>Hidden content</span>
                </div>

                <div hidden>Hidden element</div>
                <script>Hidden script</script>
                <p>Visible financial information.</p>
            </body>
        </html>
    """)

    sections = parse_filing(document)
    text = "\n".join(section.text for section in sections)

    assert "Visible financial information." in text
    assert "Hidden" not in text


def test_table_content_is_preserved():
    document = _make_document("""
        <html>
            <body>
                <table>
                    <tr>
                        <th>Metric</th>
                        <th>2026</th>
                    </tr>
                    <tr>
                        <td>Revenue</td>
                        <td>215,938</td>
                    </tr>
                </table>
            </body>
        </html>
    """)

    sections = parse_filing(document)
    text = "\n".join(section.text for section in sections)

    assert "Metric | 2026" in text
    assert "Revenue | 215,938" in text


def test_duplicate_headings_are_unclassified():
    document = _make_document("""
        <html>
            <body>
                <div>Item 1A. Risk Factors</div>
                <p>First occurrence.</p>
                <div>Item 1A. Risk Factors</div>
                <p>Second occurrence.</p>
            </body>
        </html>
    """)

    sections = parse_filing(document)

    assert all(
        section.section == "Unclassified"
        for section in sections
    )

    text = "\n".join(section.text for section in sections)

    assert "First occurrence." in text
    assert "Second occurrence." in text


def test_empty_document():
    document = _make_document("<html><body></body></html>")

    with pytest.raises(ValueError, match="no readable text"):
        parse_filing(document)