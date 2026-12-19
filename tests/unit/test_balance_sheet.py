"""Regression cases for consolidated dimensional balance-sheet inputs."""

from unittest.mock import Mock

import pytest

from adam.tools.analytics import analytics_tools, common
from adam.tools.fundamental_data import balance_sheet

END = "2025-12-31"
CIK = "0001067983"
ASSETS = 1_222_176_000_000
LIABILITIES = 502_473_000_000


def _context(id_, member=None, end=END, axis="srt:ProductOrServiceAxis", cik=CIK):
    segment = (f'<xbrli:segment><xbrldi:explicitMember dimension="{axis}">'
               f'{member}</xbrldi:explicitMember></xbrli:segment>') if member else ""
    return (f'<xbrli:context id="{id_}"><xbrli:entity><xbrli:identifier>{cik}'
            f'</xbrli:identifier>{segment}</xbrli:entity><xbrli:period>'
            f'<xbrli:instant>{end}</xbrli:instant></xbrli:period></xbrli:context>')


def _fact(name, ctx, value, unit="usd"):
    return (f'<tr><td><ix:nonFraction name="us-gaap:{name}" contextRef="{ctx}" '
            f'unitRef="{unit}" format="ixt:num-dot-decimal" scale="6">'
            f'{value:,}</ix:nonFraction></td></tr>')


def _html(*, assets_b=246176, debt_b=83318, cash_b=4158, wrong_axis=False,
          extra_debt="", include_debt=True, extra_tables=""):
    """Representative iXBRL structure; values match fiscal 2025 report R2."""
    contexts = (_context("whole") + _context("a", "company:GroupAMember")
                + _context("b", "company:GroupBMember", axis=(
                    "us-gaap:StatementClassOfStockAxis" if wrong_axis else "srt:ProductOrServiceAxis"))
                + _context("old", "company:GroupBMember", end="2024-12-31"))
    units = ('<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
             '<xbrli:unit id="eur"><xbrli:measure>iso4217:EUR</xbrli:measure></xbrli:unit>')
    assets = (_fact("Assets", "whole", 1222176) + _fact("Assets", "a", 976000)
              + _fact("Assets", "b", assets_b)
              + _fact("CashAndCashEquivalentsAtCarryingValue", "a", 47719)
              + _fact("CashAndCashEquivalentsAtCarryingValue", "b", cash_b))
    debt = (_fact("Liabilities", "whole", 502473)
            + _fact("DebtAndCapitalLeaseObligations", "a", 45763)
            + (_fact("DebtAndCapitalLeaseObligations", "b", debt_b) if include_debt else "")
            + extra_debt)
    return (contexts + units + "<table>" + assets + "</table><table>"
            + debt + "</table>" + extra_tables).encode()


def _recover(html, assets=ASSETS, liabilities=LIABILITIES):
    return balance_sheet.recover_balance_inputs(
        balance_sheet._tables(html, CIK), END, assets, liabilities)


def test_berkshire_like_report_partition():
    assert _recover(_html()) == {
        "debt_and_capital_lease_obligations": 129081000000,
        "cash_and_equivalents": 51877000000,
    }


@pytest.mark.parametrize("kwargs", [
    {"assets_b": 246175}, {"wrong_axis": True},
])
def test_unreconciled_or_unsupported_partition(kwargs):
    assert _recover(_html(**kwargs)) == {}


def test_missing_debt_not_inferred_as_zero():
    assert _recover(_html(include_debt=False)) == {"cash_and_equivalents": 51877000000}


def test_explicit_zero_debt_is_valid():
    assert _recover(_html(debt_b=0))["debt_and_capital_lease_obligations"] == 45763000000


def test_conflicting_components_withheld():
    result = _recover(_html(extra_debt=_fact("DebtAndCapitalLeaseObligations", "b", 83319)))
    assert "debt_and_capital_lease_obligations" not in result


def test_unrelated_currency_and_period_not_used():
    result = _recover(_html(include_debt=False, extra_debt=(
        _fact("DebtAndCapitalLeaseObligations", "b", 83318, unit="eur")
        + _fact("DebtAndCapitalLeaseObligations", "old", 83318))))
    assert "debt_and_capital_lease_obligations" not in result


def test_parent_or_note_table_not_used_as_consolidated_debt():
    unrelated = "<table>" + _fact("DebtAndCapitalLeaseObligations", "whole", 22662) + "</table>"
    assert "debt_and_capital_lease_obligations" not in _recover(
        _html(include_debt=False, extra_tables=unrelated))


def test_anchors_must_match_company_facts():
    assert _recover(_html(), assets=ASSETS + 1, liabilities=LIABILITIES + 1) == {}


def test_aggregate_conflicting_with_partition_withheld():
    result = _recover(_html(extra_debt=_fact("DebtAndCapitalLeaseObligations", "whole", 129082)))
    assert "debt_and_capital_lease_obligations" not in result


def test_annual_fallback_records_source_and_ratios(monkeypatch):
    accession = "0001193125-26-083899"
    source = "https://www.sec.gov/Archives/edgar/data/1067983/000119312526083899/brka-20251231.htm"
    get_filings = Mock(return_value={"filings": {"recent": {
        "form": ["10-K"], "reportDate": [END], "filingDate": ["2026-03-02"],
        "accessionNumber": [accession], "primaryDocument": ["brka-20251231.htm"],
    }}})
    download = Mock(return_value=(source, _html()))
    monkeypatch.setattr(balance_sheet, "get_company_submissions", get_filings)
    monkeypatch.setattr(balance_sheet, "download_filing", download)
    balance_sheet._annual_tables.cache_clear()
    def metric(value):
        return {"observations": [{"end": END, "val": value}], "warnings": []}
    tool = Mock()
    tool.invoke.return_value = {"ticker": "TEST", "company_name": "Test",
        "cik": int(CIK), "source": "SEC EDGAR", "fundamentals": {
            "total_assets": metric(ASSETS), "total_liabilities": metric(LIABILITIES),
            "stockholders_equity": metric(717419000000),
        }}
    monkeypatch.setattr(common, "get_company_fundamentals", tool)
    try:
        result = analytics_tools.analyze_financial_strength.invoke({"ticker": "TEST", "limit": 1})
        row = result["observations"][0]
        assert row["total_debt"] == 129081000000
        assert row["net_debt"] == 77204000000
        assert row["debt_to_equity"] == pytest.approx(129081 / 717419)
        assert row["current_ratio"] is None
        assert row["interest_coverage"] is None
        assert result["financial_input_filings"][0]["source"] == source
        assert any("includes reported lease obligations" in w for w in result["warnings"])
        assert any("interest_coverage: N/A" in w for w in result["warnings"])
        download.assert_called_once()
    finally:
        balance_sheet._annual_tables.cache_clear()


def test_aggregate_debt_does_not_double_count_components():
    facts = {key: {} for key in common._DEBT_COMPONENTS}
    facts["debt_current"] = {END: {"val": 10}}
    facts["long_term_debt_noncurrent"] = {END: {"val": 20}}
    facts["debt_and_capital_lease_obligations"] = {END: {"val": 31}}
    assert common.debt_at(facts, END) == 30
    facts["long_term_debt_noncurrent"] = {}
    assert common.debt_at(facts, END) == 31
