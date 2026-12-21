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


def test_berkshire_share_provenance():
    from adam.ui.valuation import valuation_html
    source = "https://www.sec.gov/Archives/edgar/data/1067983/000119312526452412/brka-20260930.htm"
    data = {
        "ticker": "BRK.B", "method": "equity_dcf", "share_listing_checked": True,
        "share_basis": "class_b_equivalent", "share_conversion_ratio": 1500,
        "share_class_counts": {"BRK.A": 480476, "BRK.B": 1403805594},
        "share_basis_filing": {
            "form": "10-Q", "report_date": "2026-09-30", "filing_date": "2026-11-02",
            "accession_number": "0001193125-26-452412", "source": source, "cik": "0001067983",
        },
        "cik": "0001067983", "currency": "USD", "source": "SEC EDGAR; Twelve Data",
        "assumptions": {"shares_outstanding": 2124519594},
    }
    records = [{"tool": "value_company", "status": "success", "data": data}]
    assert "Equivalent Class B Shares" in valuation_html(data)
    assert "480,476" in valuation_html(data)
    assert "1,403,805,594" in valuation_html(data)
    assert source in valuation_html(data)
    assert source in sources_html(records)
    assert len(document_register(records)) == 1
    assert not document_register([{"tool": "value_company", "data": {
        **data, "share_listing_checked": False}}])


def test_generic_share_provenance_and_annual_rights():
    recent = "https://www.sec.gov/Archives/edgar/data/1234/000000123426000002/q.htm"
    annual = "https://www.sec.gov/Archives/edgar/data/1234/000000123426000001/k.htm"
    data = {
        "ticker": "XYZ-C", "share_listing_checked": True, "share_basis": "class_equivalent",
        "share_target_class": "Class C",
        "share_class_counts": {"Class A": 100, "Class B": 50, "Class C": 25},
        "share_economic_weights": {"Class A": 8, "Class B": 2, "Class C": 1},
        "share_basis_filing": {"form": "10-Q", "accession_number": "0000001234-26-000002", "source": recent},
        "share_rights_filing": {"form": "10-K", "accession_number": "0000001234-26-000001", "source": annual},
        "assumptions": {"shares_outstanding": 925},
    }
    records = [{"tool": "value_company", "status": "success", "data": data}]
    html = valuation_html(data)
    assert "Equivalent Class C Shares" in html
    assert "Class A: 100 × 8" in html
    assert recent in html and annual in html
    assert len(document_register(records)) == 2
    assert annual in sources_html(records)


def test_unavailable_values_render_na_not_numeric_zero():
    from adam.ui.dashboard_components import fmt_money, fmt_pct, fmt_ratio, metric_table
    assert fmt_money(None) == fmt_pct(None) == fmt_ratio(None) == "N/A"
    assert fmt_pct(0) == "0.0%"
    assert fmt_ratio(0) == "0.00×"
    assert 'class="adam-na">N/A' in metric_table([("ROIC", fmt_pct(None))])


def test_recovered_financial_filings_appear_in_sources():
    source = "https://www.sec.gov/Archives/edgar/data/1067983/000119312526083899/brka-20251231.htm"
    records = [{"tool": "analyze_financial_strength", "data": {
        "ticker": "TEST", "cik": 1067983, "source": "SEC EDGAR",
        "financial_input_filings": [{
            "form": "10-K", "report_date": "2025-12-31", "filing_date": "2026-03-02",
            "accession_number": "0001193125-26-083899", "source": source,
        }],
        "warnings": ["current_ratio: N/A; missing classified balances."],
    }}]
    assert document_register(records)[0]["url"] == source
    html = sources_html(records)
    assert source in html
    assert "Balance-sheet fallback" in html
    assert "current_ratio: N/A" in html


def test_owner_earnings_proxy_summary_and_projection():
    from adam.tools.analytics.valuation import calculate_intrinsic_value
    data = calculate_intrinsic_value(100e9, 20e9, .25, .10, .02, 10, 100, fade_growth=True)
    data.update(currency="USD", valuation_model="owner_earnings_proxy_dcf_v1",
                cash_flow_basis="ttm_owner_earnings_proxy", financial_sector_proxy_only=True,
                cash_flow_inputs={"reported_free_cash_flow": 110e9,
                                  "stock_based_compensation": 10e9,
                                  "stock_based_compensation_deducted": True,
                                  "normalized_margin": .25,
                                  "growth_source": "damped_historical_growth",
                                  "historical_fcf_cagr": .6,
                                  "historical_revenue_cagr": .5})
    html = valuation_html(data)
    assert "TTM Reported Free Cash Flow" in html
    assert "Initial Cash Flow Growth" in html
    assert "Financial-sector cash flow proxy only" in html
    assert len(cash_flow_projection(data)) == 10
    data["assumptions"]["growth_schedule"][-1] = .8
    assert not cash_flow_projection(data)


def test_recovery_scenario_in_valuation_html():
    from adam.tools.analytics.valuation import calculate_intrinsic_value
    data = calculate_intrinsic_value(-10e9, 10e9, 0, .1, .02, years=10,
                                     recovery_cash_flow=50e9, recovery_years=5, fade_growth=True)
    data.update(currency="USD", valuation_model="owner_earnings_proxy_dcf_v1",
                recovery_scenario=True, cash_flow_basis="ttm_owner_earnings_proxy",
                cash_flow_inputs={"reported_free_cash_flow": 20e9,
                                  "stock_based_compensation": 30e9,
                                  "stock_based_compensation_deducted": True,
                                  "recovery_cash_flow": 50e9, "recovery_years": 5,
                                  "historical_capex_burden": .5, "current_capex_burden": 1.07,
                                  "growth_source": "recovery_conservative"})
    html = valuation_html(data)
    assert "Conditional CAPEX recovery scenario" in html
    assert "Historical Recovery Target" in html
    assert "Post-recovery Initial Growth" in html
    assert "No reconciled cash flow assumptions" not in html
    assert cash_flow_projection(data)[0][1] == -10e9


def test_preferred_equity_bridge_ui():
    from adam.ui.dashboard_data import preferred_equity_bridge
    data = {"method": "equity_dcf", "currency": "USD", "market_price_date": "2026-12-18",
            "share_listing_checked": True, "pv_forecast_cash_flows": 200,
            "pv_terminal_value": 1000, "total_equity_value_before_preferred": 1200,
            "preferred_market_value": 200, "intrinsic_equity_value": 1000,
            "intrinsic_value_per_share": 10, "market_price": 8, "margin_of_safety_pct": 20,
            "assumptions": {"shares_outstanding": 100},
            "preferred_valuation": [{"symbol": "PREF", "quoted_units": 10,
                                     "market_price": 20, "market_value": 200,
                                     "quote_date": "2026-12-18", "currency": "USD"}]}
    assert preferred_equity_bridge(data)[-1] == ("Common Equity Value", 1000)
    assert not valuation_breakdown(data)
    html = valuation_html(data)
    assert "Less: Preferred Market Value" in html
    assert "Common Equity Value" in html
    assert "PREF" in html
    assert "Signed common-equity reconciliation" in html
    assert valuation_options([record("value_company", **data)], "TEST")
    data["preferred_valuation"][0]["market_value"] = 100
    assert not preferred_equity_bridge(data)
    assert not valuation_options([record("value_company", **data)], "TEST")


def _chart_svg(markup):
    import base64
    import re
    import xml.etree.ElementTree as ET

    return ET.fromstring(base64.b64decode(re.search(
        r'data:image/svg\+xml;base64,([A-Za-z0-9+/=]+)', markup
    ).group(1)))


def test_all_bar_series_have_value_labels_and_missing_values_are_not_zero():
    svg = _chart_svg(chart(["2023", "2024", "2025"], [
        ("OCF", [12.5, 0, 0.02]), ("FCF", [-3.1, None, 2.4]),
    ], "USD, billions"))
    namespace = {"svg": "http://www.w3.org/2000/svg"}
    labels = svg.findall(".//svg:text[@class='adam-chart-value']", namespace)
    assert [label.text for label in labels] == ["12.5", "0.0", "0.02", "-3.1", "2.4"]
    bars = svg.findall(".//svg:rect", namespace)
    assert len(bars) == len(labels) == 5
    for bar, label in zip(bars, labels):
        if float(label.text) >= 0:
            assert float(label.attrib["y"]) < float(bar.attrib["y"])
        else:
            assert float(label.attrib["y"]) > float(bar.attrib["y"]) + float(bar.attrib["height"])


def test_dense_grouped_chart_labels_all_thirty_bars():
    svg = _chart_svg(chart([f"Year {i}" for i in range(1, 11)], [
        ("OCF", [190 + 35*i for i in range(10)]),
        ("CAPEX", [10 + 2*i for i in range(10)]),
        ("FCF", [180 + 33*i for i in range(10)]),
    ], "USD, billions"))
    namespace = {"svg": "http://www.w3.org/2000/svg"}
    labels = svg.findall(".//svg:text[@class='adam-chart-value']", namespace)
    assert len(labels) == 30
    assert all("rotate(-90)" in label.attrib["transform"] for label in labels)
    assert len({label.attrib["transform"] for label in labels}) == 30


def test_overview_growth_labels_every_bar():
    from adam.ui.dashboard_components import _growth_chart
    from xml.etree import ElementTree as ET

    svg = ET.fromstring(_growth_chart([(f"{2017+i}-12-31", i*1e9) for i in range(10)]))
    labels = svg.findall(".//{http://www.w3.org/2000/svg}text[@class='adam-chart-value']")
    assert [label.text for label in labels] == [f"{i:.1f}" for i in range(10)]


def test_donut_uses_exact_annular_sectors_without_dash_wraparound():
    from adam.ui.dashboard_components import donut, GOLD, BLUE

    svg = _chart_svg(donut([("Forecast", 44.2), ("Terminal", 55.8)], "PV", "USD 4.8T"))
    paths = svg.findall(".//{http://www.w3.org/2000/svg}path")
    assert len(paths) == 2
    assert [path.attrib["fill"] for path in paths] == [GOLD, BLUE]
    first, second = [path.attrib["d"] for path in paths]
    assert first.startswith("M 100.00000000 20.50000000")
    assert second.startswith("M " + " ".join(first.split()[9:11]))
    assert "A 79.5 79.5 0 1 1 100.00000000 20.50000000" in second
    assert all(not any(key.startswith("stroke-dash") for key in node.attrib) for node in svg.iter())
    assert not svg.findall(".//{http://www.w3.org/2000/svg}circle")


def test_donut_full_ring_when_only_one_component_is_positive():
    from adam.ui.dashboard_components import donut, BLUE

    html = donut([("Forecast", 0), ("Terminal", 100)], "PV", "100")
    svg = _chart_svg(html)
    ring = svg.find(".//{http://www.w3.org/2000/svg}circle")
    assert ring.attrib["stroke"] == BLUE
    assert "stroke-dasharray" not in ring.attrib
    assert "100.0%" in html
    assert "No reconciled" in donut([("Forecast", -1), ("Terminal", 100)], "PV", "99")


def test_render_public_byok(monkeypatch, tmp_path):
    """Two visitors cannot see each other's credentials, cache or reports."""
    from contextlib import contextmanager
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import Mock

    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from adam import config
    from adam.ui import session, chat, pages

    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "ADAM test contact@example.com")
    for name in ("ADAM_PUBLIC_DEMO", "ADAM_ACCESS_PASSWORD", "OPENAI_API_KEY",
                 "TWELVE_DATA_API_KEY", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID",
                 "OPENAI_ORGANIZATION", "LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setattr(config, "QDRANT_URL", "https://example.invalid")
    monkeypatch.setattr(config, "QDRANT_API_KEY", "test-qdrant-key")
    monkeypatch.setattr(config, "DEFAULT_LLM_PROVIDER", "openai")

    # Any accidental use of the former shared storage must fail the test.
    monkeypatch.setattr(session, "load_completed_research",
                        Mock(side_effect=AssertionError("shared history")))
    monkeypatch.setattr(session, "load_preferences",
                        Mock(side_effect=AssertionError("shared preferences")))
    monkeypatch.setattr(pages, "save_preferences",
                        Mock(side_effect=AssertionError("shared settings")))

    paths = []
    deleted = []
    seen = []
    progress_documents = []
    render_component = chat._render_progress_frame

    def track_progress(document, **kwargs):
        progress_documents.append(document)
        return render_component(document, **kwargs)

    monkeypatch.setattr(chat, "_render_progress_frame", track_progress)

    @session.session_cache(ttl=60)
    def cached_quote(symbol):
        return config.provider_api_key("TWELVE_DATA_API_KEY")


    @contextmanager
    def memory(path):
        paths.append(path)
        # Stand-in for the checkpointer; distinct real temporary paths are required.
        yield SimpleNamespace(delete_thread=lambda thread_id: deleted.append((path, thread_id)))

    monkeypatch.setattr(session, "open_memory", memory)
    monkeypatch.setattr(session, "create_chat_model",
                        lambda: config.provider_api_key("OPENAI_API_KEY"))

    class Flow:
        def __init__(self, key):
            self.key = key

        def invoke(self, payload, config=None):
            from adam.config import provider_api_key
            assert self.key == provider_api_key("OPENAI_API_KEY")
            assert config["max_concurrency"] == 1
            assert cached_quote("TEST") == provider_api_key("TWELVE_DATA_API_KEY")
            seen.append((self.key, provider_api_key("TWELVE_DATA_API_KEY")))
            if isinstance(payload, dict):
                return {"__interrupt__": [SimpleNamespace(value={"plan": {"tasks": []}})]}
            return {"messages": []}

        def stream(self, payload, config=None, stream_mode=None):
            assert stream_mode == ["values", "updates", "custom"]
            result = self.invoke(payload, config)
            yield "custom", {
                "type": "research_progress", "completed": 1,
                "total": 3, "stage": "Test stage",
            }
            yield "values", {k: v for k, v in result.items() if k != "__interrupt__"}
            if result.get("__interrupt__"):
                yield "updates", {"__interrupt__": result["__interrupt__"]}

    monkeypatch.setattr(session, "create_research_workflow", lambda key, **kw: Flow(key))
    app = Path(__file__).resolve().parents[2] / "streamlit_app.py"

    def start():
        view = AppTest.from_file(str(app), default_timeout=30).run()
        assert not view.exception
        return view

    # An operator-funded deployment is blocked, even before a visitor can connect.
    monkeypatch.setenv("OPENAI_API_KEY", "owner-secret")
    assert any("not configured" in error.value for error in start().error)
    monkeypatch.delenv("OPENAI_API_KEY")

    def connect(view, openai_key, twelve_key):
        assert view.text_input[0].label == "OpenAI API key"
        assert view.text_input[1].label == "Twelve Data API key"
        view.text_input[0].set_value(openai_key)
        view.text_input[1].set_value(twelve_key)
        view.button[0].click().run()
        assert not view.exception
        assert not view.error
        assert view.session_state.history == {}
        assert not any(button.key == "clear-history" for button in view.button)

    first = start()
    first.button[0].click().run()
    assert any("Enter both API keys" in error.value for error in first.error)
    connect(first, "sk-test-one", "twelve-one")
    second = start()
    connect(second, "sk-test-two", "twelve-two")

    def research(view, question):
        view.text_input[0].set_value(question)
        next(btn for btn in view.button if btn.label == "Research" and btn.key != "nav-research").click().run()
        assert not view.exception
        assert view.session_state.pending_research
        assert view.session_state.research_action is None
        next(btn for btn in view.button if btn.label == "Approve & Run").click().run()
        assert not view.exception
        assert not view.session_state.pending_research
        assert view.session_state.research_action is None

    first.button(key="nav-settings").click().run()
    assert not first.exception
    next(toggle for toggle in first.toggle if toggle.label == "Research background pattern").set_value(False)
    next(btn for btn in first.button if btn.label == "Save display settings").click().run()
    assert not first.exception
    assert not first.session_state.preferences.background_pattern
    assert second.session_state.preferences.background_pattern
    first.button(key="nav-research").click().run()
    research(first, "first private question")
    assert len(first.session_state.history) == 1
    assert second.session_state.history == {}
    research(second, "second private question")
    assert len(second.session_state.history) == 1
    assert next(iter(first.session_state.history.values()))["query"] == "first private question"
    assert next(iter(second.session_state.history.values()))["query"] == "second private question"
    assert paths[0] == paths[1] and paths[2] == paths[3] and paths[0] != paths[2]
    assert len(deleted) == 2
    assert seen == [("sk-test-one", "twelve-one")] * 2 + [("sk-test-two", "twelve-two")] * 2
    assert len(progress_documents) == 12
    for offset in range(0, 12, 3):
        frames = progress_documents[offset:offset + 3]
        assert [f'aria-valuenow="{value}"' in frame
                for value, frame in zip((0, 33, 100), frames)] == [True, True, True]
        assert "Elapsed time:" in frames[0]
    assert "Preparing research plan" in progress_documents[0]
    assert "Conducting research" in progress_documents[3]
    first_path = paths[0].parent
    assert first_path.exists()

    first.button(key="disconnect-byok").click().run()
    assert not first.exception
    assert first.text_input[0].label == "OpenAI API key"
    assert "_provider_credentials" not in first.session_state
    assert "history" not in first.session_state
    assert not first_path.exists()
    assert len(second.session_state.history) == 1

    second.button(key="new-research").click().run()
    assert not second.exception
    assert second.text_input[0].label == "Research question"
    assert len(second.session_state.history) == 1
    second.button(key="clear-history").click().run()
    assert not second.exception
    assert second.session_state.history == {}
    assert not any(button.key == "clear-history" for button in second.button)

    # A provider failure must dismiss the loader and permit a new request.
    factory = session.create_research_workflow
    monkeypatch.setattr(session, "create_research_workflow",
                        Mock(side_effect=RuntimeError("test provider failure")))
    second.text_input[0].set_value("Failed research")
    next(btn for btn in second.button if btn.label == "Research" and btn.key != "nav-research").click().run()
    assert not second.exception
    assert any("Research could not start" in error.value for error in second.error)
    assert second.session_state.research_action is None
    assert not second.session_state.pending_research
    assert second.session_state.history == {}

    monkeypatch.setattr(session, "create_research_workflow", factory)
    second.text_input[0].set_value("Cancel this research")
    next(btn for btn in second.button if btn.label == "Research" and btn.key != "nav-research").click().run()
    assert second.session_state.pending_research
    next(btn for btn in second.button if btn.label == "Cancel Research").click().run()
    assert not second.exception
    assert second.session_state.research_action is None
    assert not second.session_state.pending_research
    assert second.session_state.history == {}

    # Local mode remains available without the public form.
    monkeypatch.delenv("RENDER")
    monkeypatch.setattr(session, "load_completed_research", lambda: [])
    monkeypatch.setattr(session, "load_preferences", session.Preferences)
    assert start().text_input[0].label == "Research question"
