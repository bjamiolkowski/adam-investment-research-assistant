"""Unit tests for financial analysis tools."""

from unittest.mock import Mock

import pytest

from adam.tools.analytics import analytics_tools, common


def flow(value, start="2025-01-01", end="2025-12-31"):
    """Create an annual flow metric."""
    return {
        "observations": [{"start": start, "end": end, "val": value}],
        "warnings": [],
    }


def balance(previous, current):
    """Create opening and closing balance observations."""
    return {
        "observations": [
            {"end": "2024-12-31", "val": previous},
            {"end": "2025-12-31", "val": current},
        ],
        "warnings": [],
    }


@pytest.fixture
def fundamentals(monkeypatch):
    data = {
        "ticker": "TEST",
        "company_name": "Test Corporation",
        "source": "SEC EDGAR",
        "fundamentals": {
            "revenue": flow(100),
            "gross_profit": flow(60),
            "operating_income": flow(30),
            "net_income": flow(20),
            "income_before_tax": flow(25),
            "income_tax_expense": flow(5),
            "stockholders_equity": balance(40, 60),
            "short_term_borrowings": balance(5, 5),
            "long_term_debt_current": balance(5, 5),
            "long_term_debt_noncurrent": balance(20, 20),
            "cash_and_equivalents": balance(10, 10),
        },
    }
    mock_tool = Mock()
    mock_tool.invoke.return_value = data
    monkeypatch.setattr(common, "get_company_fundamentals", mock_tool)
    return data


@pytest.fixture
def earnings_fundamentals(fundamentals):
    metrics = fundamentals["fundamentals"]
    metrics["operating_cash_flow"] = flow(30)
    metrics["capital_expenditures"] = flow(10)
    return fundamentals


@pytest.fixture
def financial_strength_fundamentals(fundamentals):
    metrics = fundamentals["fundamentals"]
    metrics["current_assets"] = balance(70, 80)
    metrics["current_liabilities"] = balance(20, 20)
    metrics["interest_expense"] = flow(3)
    return fundamentals


@pytest.fixture
def growth_fundamentals(earnings_fundamentals):
    metrics = earnings_fundamentals["fundamentals"]
    for metric, previous in (
        ("revenue", 80),
        ("net_income", 16),
        ("operating_cash_flow", 24),
        ("capital_expenditures", 8),
    ):
        metrics[metric]["observations"].insert(
            0,
            {"start": "2024-01-01", "end": "2024-12-31", "val": previous},
        )
    return earnings_fundamentals


# Profitability


def test_profitability_calculations(fundamentals):
    result = analytics_tools.analyze_profitability.invoke({
        "ticker": "TEST", "limit": 1,
    })
    assert result["observation_count"] == 1
    row = result["observations"][0]
    expected = {
        "gross_margin_pct": 60,
        "operating_margin_pct": 30,
        "net_margin_pct": 20,
        "average_equity": 50,
        "roe_pct": 40,
        "effective_tax_rate": 0.20,
        "nopat": 24,
        "average_invested_capital": 70,
        "roic_pct": 24 / 70 * 100,
    }
    for metric, value in expected.items():
        assert row[metric] == pytest.approx(value)
    assert row["unavailable_metrics"] == []
    common.get_company_fundamentals.invoke.assert_called_once_with({
        "ticker": "TEST", "period": "annual", "limit": 2,
    })


def test_profitability_custom_tax_rate(fundamentals):
    row = analytics_tools.analyze_profitability.invoke({
        "ticker": "TEST", "limit": 1, "tax_rate": 0.25,
    })["observations"][0]
    assert row["effective_tax_rate"] == pytest.approx(0.25)
    assert row["nopat"] == pytest.approx(22.5)
    assert row["roic_pct"] == pytest.approx(22.5 / 70 * 100)


def test_profitability_missing_debt(fundamentals):
    fundamentals["fundamentals"]["short_term_borrowings"] = {
        "observations": [],
        "warnings": ["No financial observations available."],
    }
    row = analytics_tools.analyze_profitability.invoke({
        "ticker": "TEST", "limit": 1,
    })["observations"][0]
    assert row["roic_pct"] is None
    assert row["average_invested_capital"] is None
    assert row["roe_pct"] == pytest.approx(40)
    assert "roic_pct" in row["unavailable_metrics"]


def test_profitability_missing_opening_equity(fundamentals):
    fundamentals["fundamentals"]["stockholders_equity"]["observations"].pop(0)
    row = analytics_tools.analyze_profitability.invoke({
        "ticker": "TEST", "limit": 1,
    })["observations"][0]
    assert row["average_equity"] is None
    assert row["roe_pct"] is None
    assert row["net_margin_pct"] == pytest.approx(20)


def test_profitability_misaligned_period(fundamentals):
    fundamentals["fundamentals"]["gross_profit"]["observations"][0]["start"] = "2025-01-02"
    row = analytics_tools.analyze_profitability.invoke({
        "ticker": "TEST", "limit": 1,
    })["observations"][0]
    assert row["gross_margin_pct"] is None
    assert row["net_margin_pct"] == pytest.approx(20)


@pytest.mark.parametrize(
    "arguments",
    [{"limit": 0}, {"tax_rate": -0.1}, {"tax_rate": 1.1}],
)
def test_invalid_profitability_arguments(arguments):
    with pytest.raises(ValueError):
        analytics_tools.analyze_profitability.invoke({
            "ticker": "TEST", **arguments,
        })


# Earnings quality


def test_earnings_quality_calculations(earnings_fundamentals):
    result = analytics_tools.analyze_earnings_quality.invoke({
        "ticker": "TEST", "limit": 1,
    })
    assert result["observation_count"] == 1
    row = result["observations"][0]
    expected = {
        "operating_cash_flow": 30,
        "capital_expenditures": 10,
        "free_cash_flow": 20,
        "fcf_margin_pct": 20,
        "operating_cash_conversion_pct": 150,
        "fcf_conversion_pct": 100,
        "accrual_gap": -10,
        "capex_intensity_pct": 10,
    }
    for metric, value in expected.items():
        assert row[metric] == pytest.approx(value)
    assert row["unavailable_metrics"] == []


def test_earnings_quality_missing_capex(earnings_fundamentals):
    earnings_fundamentals["fundamentals"]["capital_expenditures"]["observations"] = []
    row = analytics_tools.analyze_earnings_quality.invoke({
        "ticker": "TEST", "limit": 1,
    })["observations"][0]
    assert row["free_cash_flow"] is None
    assert row["fcf_margin_pct"] is None
    assert row["fcf_conversion_pct"] is None
    assert row["operating_cash_conversion_pct"] == pytest.approx(150)


@pytest.mark.parametrize("net_income", [0, -20])
def test_earnings_quality_nonpositive_income(earnings_fundamentals, net_income):
    earnings_fundamentals["fundamentals"]["net_income"]["observations"][0]["val"] = net_income
    row = analytics_tools.analyze_earnings_quality.invoke({
        "ticker": "TEST", "limit": 1,
    })["observations"][0]
    assert row["operating_cash_conversion_pct"] is None
    assert row["fcf_conversion_pct"] is None
    assert row["free_cash_flow"] == 20


def test_earnings_quality_negative_capex(earnings_fundamentals):
    earnings_fundamentals["fundamentals"]["capital_expenditures"]["observations"][0]["val"] = -10
    result = analytics_tools.analyze_earnings_quality.invoke({
        "ticker": "TEST", "limit": 1,
    })
    row = result["observations"][0]
    assert row["capital_expenditures"] is None
    assert row["free_cash_flow"] is None
    assert any("negative capital expenditures" in w for w in result["warnings"])


def test_earnings_quality_misaligned_period(earnings_fundamentals):
    earnings_fundamentals["fundamentals"]["capital_expenditures"]["observations"][0]["start"] = "2025-01-02"
    result = analytics_tools.analyze_earnings_quality.invoke({
        "ticker": "TEST", "limit": 1,
    })
    assert result["observations"][0]["free_cash_flow"] is None
    assert any("incompatible fiscal period" in w for w in result["warnings"])


def test_invalid_earnings_quality_limit():
    with pytest.raises(ValueError):
        analytics_tools.analyze_earnings_quality.invoke({
            "ticker": "TEST", "limit": 0,
        })


# Owner earnings


@pytest.mark.parametrize(
    ("ratio", "maintenance", "growth", "owner_earnings"),
    [(0.6, 6, 4, 24), (0.0, 0, 10, 30), (1.0, 10, 0, 20)],
)
def test_owner_earnings_calculations(
    earnings_fundamentals, ratio, maintenance, growth, owner_earnings,
):
    result = analytics_tools.estimate_owner_earnings.invoke({
        "ticker": "TEST", "maintenance_capex_ratio": ratio, "limit": 1,
    })
    row = result["observations"][0]
    assert result["assumptions"]["maintenance_capex_ratio"] == ratio
    assert row["estimated_maintenance_capex"] == pytest.approx(maintenance)
    assert row["estimated_growth_capex"] == pytest.approx(growth)
    assert row["estimated_owner_earnings"] == pytest.approx(owner_earnings)
    assert row["owner_earnings_margin_pct"] == pytest.approx(owner_earnings)
    assert row["free_cash_flow"] == 20
    assert row["unavailable_metrics"] == []


def test_owner_earnings_missing_capex(earnings_fundamentals):
    earnings_fundamentals["fundamentals"]["capital_expenditures"]["observations"] = []
    row = analytics_tools.estimate_owner_earnings.invoke({
        "ticker": "TEST", "maintenance_capex_ratio": 0.6, "limit": 1,
    })["observations"][0]
    for metric in (
        "estimated_maintenance_capex",
        "estimated_growth_capex",
        "estimated_owner_earnings",
        "owner_earnings_margin_pct",
    ):
        assert row[metric] is None
    assert "estimated_owner_earnings" in row["unavailable_metrics"]


@pytest.mark.parametrize(
    "arguments",
    [{"maintenance_capex_ratio": -0.1},
     {"maintenance_capex_ratio": 1.1}, {"limit": 0}],
)
def test_invalid_owner_earnings_arguments(arguments):
    with pytest.raises(ValueError):
        analytics_tools.estimate_owner_earnings.invoke({
            "ticker": "TEST", "maintenance_capex_ratio": 0.6, **arguments,
        })


# Financial strength


def test_financial_strength_calculations(financial_strength_fundamentals):
    result = analytics_tools.analyze_financial_strength.invoke({
        "ticker": "TEST", "limit": 1,
    })
    assert result["observation_count"] == 1
    row = result["observations"][0]
    expected = {
        "total_debt": 30,
        "net_debt": 20,
        "debt_to_equity": 0.5,
        "current_ratio": 4,
        "interest_coverage": 10,
    }
    for metric, value in expected.items():
        assert row[metric] == pytest.approx(value)
    assert row["unavailable_metrics"] == []


def test_financial_strength_missing_debt(financial_strength_fundamentals):
    financial_strength_fundamentals["fundamentals"]["short_term_borrowings"]["observations"] = []
    row = analytics_tools.analyze_financial_strength.invoke({
        "ticker": "TEST", "limit": 1,
    })["observations"][0]
    assert row["total_debt"] is None
    assert row["net_debt"] is None
    assert row["debt_to_equity"] is None
    assert row["current_ratio"] == pytest.approx(4)


def test_financial_strength_zero_debt(financial_strength_fundamentals):
    metrics = financial_strength_fundamentals["fundamentals"]
    for metric in (
        "short_term_borrowings", "long_term_debt_current",
        "long_term_debt_noncurrent",
    ):
        for observation in metrics[metric]["observations"]:
            observation["val"] = 0

    row = analytics_tools.analyze_financial_strength.invoke({
        "ticker": "TEST", "limit": 1,
    })["observations"][0]
    assert row["total_debt"] == 0
    assert row["net_debt"] == -10
    assert row["debt_to_equity"] == 0


@pytest.mark.parametrize("interest_expense", [None, 0, -3])
def test_financial_strength_invalid_interest(
    financial_strength_fundamentals, interest_expense,
):
    financial_strength_fundamentals["fundamentals"]["interest_expense"]["observations"][0]["val"] = interest_expense
    row = analytics_tools.analyze_financial_strength.invoke({
        "ticker": "TEST", "limit": 1,
    })["observations"][0]
    assert row["interest_coverage"] is None


def test_financial_strength_misaligned_period(financial_strength_fundamentals):
    financial_strength_fundamentals["fundamentals"]["interest_expense"]["observations"][0]["start"] = "2025-01-02"
    row = analytics_tools.analyze_financial_strength.invoke({
        "ticker": "TEST", "limit": 1,
    })["observations"][0]
    assert row["interest_coverage"] is None


def test_invalid_financial_strength_limit():
    with pytest.raises(ValueError):
        analytics_tools.analyze_financial_strength.invoke({
            "ticker": "TEST", "limit": 0,
        })


# Long-term growth


def test_growth_calculations(growth_fundamentals):
    result = analytics_tools.analyze_long_term_growth.invoke({
        "ticker": "TEST", "limit": 2,
    })
    assert result["observation_count"] == 2
    first, last = result["observations"]
    assert first["revenue_growth_pct"] is None
    for metric in ("revenue", "net_income", "free_cash_flow"):
        assert last[f"{metric}_growth_pct"] == pytest.approx(25)
        assert result["cagr_pct"][metric] == pytest.approx(25)
    assert result["cagr_years"] == 1


def test_growth_multiyear_cagr(growth_fundamentals):
    metrics = growth_fundamentals["fundamentals"]
    for metric, earlier in (
        ("revenue", 64),
        ("net_income", 12.8),
        ("operating_cash_flow", 19.2),
        ("capital_expenditures", 6.4),
    ):
        metrics[metric]["observations"].insert(
            0, {"start": "2023-01-01", "end": "2023-12-31", "val": earlier}
        )
    result = analytics_tools.analyze_long_term_growth.invoke({
        "ticker": "TEST", "limit": 3,
    })
    assert result["cagr_years"] == 2
    assert result["cagr_pct"]["revenue"] == pytest.approx(25)
    assert result["cagr_pct"]["free_cash_flow"] == pytest.approx(25)


def test_growth_missing_year(growth_fundamentals):
    for metric in ("revenue", "net_income", "operating_cash_flow", "capital_expenditures"):
        earlier = growth_fundamentals["fundamentals"][metric]["observations"][0]
        earlier.update(start="2023-01-01", end="2023-12-31")
    result = analytics_tools.analyze_long_term_growth.invoke({
        "ticker": "TEST", "limit": 2,
    })
    assert result["observations"][-1]["revenue_growth_pct"] is None
    assert result["cagr_pct"]["revenue"] is None
    assert result["cagr_years"] is None


@pytest.mark.parametrize("previous_income", [None, 0, -16])
def test_growth_invalid_starting_value(growth_fundamentals, previous_income):
    growth_fundamentals["fundamentals"]["net_income"]["observations"][0]["val"] = previous_income
    result = analytics_tools.analyze_long_term_growth.invoke({
        "ticker": "TEST", "limit": 2,
    })
    assert result["observations"][-1]["net_income_growth_pct"] is None
    assert result["cagr_pct"]["net_income"] is None
    assert result["cagr_pct"]["revenue"] == pytest.approx(25)


def test_invalid_growth_limit():
    with pytest.raises(ValueError):
        analytics_tools.analyze_long_term_growth.invoke({
            "ticker": "TEST", "limit": 1,
        })


def test_registered_tools():
    names = [tool.name for tool in analytics_tools.ANALYTICS_TOOLS]
    assert names == [
        "analyze_profitability",
        "analyze_earnings_quality",
        "estimate_owner_earnings",
        "analyze_financial_strength",
        "analyze_long_term_growth",
        "calculate_intrinsic_value",
        "value_company",
    ]
