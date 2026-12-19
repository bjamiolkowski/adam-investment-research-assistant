"""Regression tests for local UI preferences and full dashboard planning."""

import pytest
from pydantic import ValidationError

from adam.ui.preferences import Preferences, ValuationDefaults, load_preferences, save_preferences
from adam.workflows.dashboard_plan import dashboard_ticker, dashboard_tasks
from adam.ui.risks import evidence_lines, resolve_selection, fallback_risks
from adam.ui.sources import sources_html


def test_preferences_roundtrip(tmp_path):
    path = tmp_path / "data" / "ui_settings.json"
    assert load_preferences(path) == Preferences()
    settings = Preferences(
        valuation=ValuationDefaults(growth_rate=.08, discount_rate=.12, years=7),
        refresh_quote=False, background_pattern=False,
    )
    save_preferences(settings, path)
    assert load_preferences(path) == settings
    assert not list(path.parent.glob("tmp*"))
    assert "API_KEY" not in path.read_text()


def test_invalid_valuation_preferences_rejected():
    with pytest.raises(ValidationError):
        ValuationDefaults(discount_rate=.03, terminal_growth_rate=.04)
    with pytest.raises(ValidationError):
        ValuationDefaults(years=0)


@pytest.mark.parametrize("query,ticker", [
    ("Analyze NVDA", "NVDA"), ("analyse BRK.B", "BRK.B"), ("AAPL", "AAPL"),
    ("Analyze NVDA and AAPL", ""), ("Analyze NVDA FY2024", ""),
    ("Analyze NVDA risks", ""), ("Value NVDA at 12% cost of equity", ""),
])
def test_unrestricted_dashboard_scope(query, ticker):
    assert dashboard_ticker(None, query) == ticker


def test_full_plan_records_quote_risks_and_approved_dcf():
    defaults = ValuationDefaults(automatic_growth=False, growth_rate=.08, discount_rate=.12, years=7).model_dump()
    tasks = dashboard_tasks("NVDA", defaults)
    assert {task["agent"] for task in tasks} == {"analytics", "structured_data", "unstructured_data"}
    questions = "\n".join(task["question"] for task in tasks)
    assert "get_market_quote" in questions
    assert "Mitigating Factors" in questions
    assert "analyze_profitability" in questions and "analyze_earnings_quality" in questions
    assert "analyze_financial_strength" in questions
    assert "value_company" in questions
    assert "growth_rate=0.08" in questions and "years=7" in questions
    assert "discount_rate=0.12" in questions
    assert "value_company" not in "\n".join(task["question"] for task in
                                          dashboard_tasks("NVDA", {**defaults, "enabled": False}))


def test_risk_selection_recovers_source_text_by_id():
    evidence = evidence_lines(["- **Competition:** Alternative products may reduce revenue.\n"
                               "- Supply interruptions may delay deliveries.\n"
                               "- Supplier agreements aim to reduce disruption."])
    findings = resolve_selection({"overview_id": 99,
                                  "categories": [{"title": "Business Risks", "evidence_ids": [1, 2, 1, 0]}],
                                  "mitigation_ids": [3, 100]}, evidence)
    assert findings["categories"]["Business Risks"] == evidence[:2]
    assert findings["mitigating_factors"] == evidence[2:]
    assert not findings["overview"]
    assert fallback_risks({}, {"key_risks": ["Supply interruptions"]})["categories"] == {
        "Key Risks": ["Supply interruptions"]}


def test_display_quote_is_distinguished_from_research_provenance():
    html = sources_html([], display_quote={"datetime": "2026-01-02"})
    assert "No market data recorded by research tools" in html
    assert "display only" in html
    assert "2026-01-02" in html


def test_growth_defaults_and_legacy_settings_upgrade(tmp_path):
    defaults = ValuationDefaults()
    assert defaults.automatic_growth and defaults.years == 10
    question = dashboard_tasks("NVDA", defaults.model_dump())[-1]["question"]
    assert "growth_rate=None" in question and "years=10" in question
    path = tmp_path / "settings.json"
    path.write_text('{"valuation":{"growth_rate":0.05,"years":5}}')
    assert load_preferences(path).valuation == defaults
    path.write_text('{"valuation":{"growth_rate":0.08,"years":7}}')
    legacy = load_preferences(path).valuation
    assert not legacy.automatic_growth and legacy.growth_rate == .08 and legacy.years == 7
