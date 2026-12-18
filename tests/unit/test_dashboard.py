"""Regression tests for the detailed research tab data and HTML."""

from adam.ui.dashboard_data import (
    annual_cagr, cash_flow_projection, document_register, financial_snapshot,
    source_details, valuation_breakdown, valuation_options,
)
from adam.ui.dashboard_components import chart
from adam.ui.financials import financials_html
from adam.ui.risks import risks_html, validate_findings
from adam.ui.sources import sources_html
from adam.ui.valuation import valuation_html


def record(tool, **data):
    return {"tool": tool, "status": "success", "data": {"ticker": "TEST", **data}}


def test_financial_snapshot_retains_dates_and_never_blends_issuers():
    records = [
        record("analyze_profitability", period="annual", currency="USD", observations=[
            {"period_end": "2023-12-31", "revenue": 100e9, "net_income": 10e9, "gross_margin_pct": 40},
            {"period_end": "2024-12-31", "revenue": 120e9, "net_income": None, "gross_profit": 50e9},
        ]),
        record("analyze_earnings_quality", period="annual", currency="USD", observations=[
            {"period_end": "2024-12-31", "revenue": 120e9, "operating_cash_flow": 24e9, "free_cash_flow": 20e9},
        ]),
        record("analyze_profitability", ticker="OTHER", period="annual", currency="USD",
               observations=[{"period_end": "2024-12-31", "revenue": 999e9}]),
        record("analyze_profitability", period="quarterly", currency="USD",
               observations=[{"period_end": "2025-03-31", "revenue": 50e9}]),
    ]
    snapshot = financial_snapshot(records, "TEST")
    assert list(snapshot["rows"]) == ["2023-12-31", "2024-12-31"]
    latest = snapshot["rows"]["2024-12-31"]
    assert latest["revenue"] == 120e9
    assert latest["free_cash_flow"] == 20e9
    assert latest["gross_profit"] == 50e9
    assert "net_income" not in latest
    assert abs(annual_cagr(snapshot["rows"], "revenue") - 20) < 1e-10
    assert annual_cagr(snapshot["rows"], "net_income") is None
    assert snapshot["rows"]["2023-12-31"]["gross_profit"] == 40e9
    assert snapshot["gross_profit_derived"]
    assert "Key Financials" in financials_html(snapshot)


def test_conflicting_metrics_and_currency_are_withheld():
    def item(revenue, currency="USD"):
        return record("analyze_earnings_quality", period="annual", currency=currency,
                      observations=[{"period_end": "2024-12-31", "revenue": revenue}])
    snapshot = financial_snapshot([item(100), item(101)], "TEST")
    assert "revenue" not in snapshot["rows"]["2024-12-31"]
    assert ("2024-12-31", "revenue") in snapshot["conflicts"]
    assert not financial_snapshot([item(100), item(101, "EUR")], "TEST")["rows"]
    assert not financial_snapshot([item(100)], None)["rows"]


def test_raw_cash_flow_requires_aligned_fiscal_periods():
    def metric(name, value, start):
        return {"unit": "USD", "observations": [
            {"end": "2024-12-31", "start": start, "val": value}
        ]}
    record_data = record("get_company_fundamentals", period="annual", fundamentals={
        "operating_cash_flow": metric("ocf", 100, "2024-01-01"),
        "capital_expenditures": metric("capex", 20, "2024-01-01"),
    })
    assert financial_snapshot([record_data], "TEST")["rows"]["2024-12-31"]["free_cash_flow"] == 80
    record_data["data"]["fundamentals"]["capital_expenditures"]["observations"][0]["start"] = "2024-01-02"
    assert "free_cash_flow" not in financial_snapshot([record_data], "TEST")["rows"]["2024-12-31"]


def test_cagr_requires_consecutive_positive_endpoints():
    assert annual_cagr({"2022-12-31": {"revenue": 100}, "2024-12-31": {"revenue": 150}}, "revenue") is None
    assert annual_cagr({"2023-12-31": {"revenue": -100}, "2024-12-31": {"revenue": 150}}, "revenue") is None


def dcf():
    return dict(method="equity_dcf", currency="USD", share_listing_checked=True,
                intrinsic_value_per_share=12, market_price=8, margin_of_safety_pct=100/3,
                intrinsic_equity_value=1200, pv_forecast_cash_flows=200, pv_terminal_value=1000,
                assumptions=dict(base_cash_flow=100, shares_outstanding=100, growth_rate=.1,
                                 discount_rate=.1, terminal_growth_rate=0, years=2))


def test_dcf_reconciles_forecast_and_breakdown():
    data = dcf()
    projected = cash_flow_projection(data)
    assert len(projected) == 2
    assert abs(projected[0][1] - 110) < 1e-9
    assert abs(projected[1][1] - 121) < 1e-9
    assert valuation_breakdown(data) == [("Forecast Cash Flows", 200), ("Terminal Value", 1000)]
    assert "33.3%" in valuation_html(data)
    assert "Projected Cash Flows" in valuation_html(data)
    assert not cash_flow_projection({**data, "pv_forecast_cash_flows": 300})
    assert not valuation_breakdown({**data, "intrinsic_equity_value": 1300})


def test_legacy_and_multiple_dcf_scenarios():
    valid = record("value_company", **dcf())
    legacy = record("value_company", **{**dcf(), "share_listing_checked": False})
    second = record("value_company", **{**dcf(), "intrinsic_value_per_share": 14})
    assert valuation_options([legacy, valid, valid, second], "TEST") == [valid["data"], second["data"]]
    assert not valuation_options([legacy, valid], "OTHER")
    assert not valuation_options([legacy], "TEST")


def test_filings_deduplicated_and_unretrieved_filings_excluded():
    data = record("search_company_filings", filings=[
        {"accession_number": "0000000001-25-000001", "cik": "0000000001", "primary_document": "annual.htm"},
        {"accession_number": "not-retrieved"},
    ], results=[
        {"accession_number": "0000000001-25-000001", "form": "10-K", "report_date": "2024-12-31",
         "filing_date": "2025-02-01", "source": "https://evil.example/"},
        {"accession_number": "0000000001-25-000001", "form": "10-K", "report_date": "2024-12-31",
         "filing_date": "2025-02-01", "source": "https://www.sec.gov/Archives/test.htm"},
    ])
    docs = document_register([data, data])
    assert len(docs) == 1
    assert docs[0]["url"].startswith("https://www.sec.gov/")
    html = sources_html([data])
    assert "not-retrieved" not in html and "evil.example" not in html
    assert "View filing" in html
    assert not source_details([data])["financial"]


def test_risk_findings_require_recorded_excerpts_and_escape_html():
    source = "Competition may reduce revenue. <script>alert(1)</script> Supplier agreements limit disruption."
    findings = validate_findings({
        "overview": "This was invented.",
        "categories": [
            {"title": "Business & Competitive Risks", "excerpts": [
                "Competition may reduce revenue.", "Not recorded.",
                "Competition may reduce revenue.", "<script>alert(1)</script>",
            ]},
        ],
        "mitigating_factors": ["Supplier agreements limit disruption."],
    }, source)
    assert not findings["overview"]
    assert len(findings["categories"]["Business & Competitive Risks"]) == 2
    assert findings["mitigating_factors"] == ["Supplier agreements limit disruption."]
    html = risks_html(findings)
    assert "<script>" not in html
    assert "Not recorded." not in html
    assert "Risk Score" not in html


def test_empty_and_negative_charts_and_tabs_render():
    assert "No recorded" in chart(["2024"], [("FCF", [None])], "USD")
    assert "data:image/svg+xml" in chart(["2023", "2024", "2025"],
                                         [("FCF", [-3, None, 2])], "USD")
    assert "No annual financial" in financials_html(financial_snapshot([], None))
    assert "No validated company DCF" in valuation_html(None)
    assert "No SEC filing" in sources_html([])
    assert "No categorized risk" in risks_html({})
