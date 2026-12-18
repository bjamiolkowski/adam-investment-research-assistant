"""Unit tests for deterministic equity DCF valuation."""

from unittest.mock import Mock

import pytest

from adam.tools.analytics import analytics_tools, valuation


@pytest.fixture
def dcf_arguments():
    return {
        "base_cash_flow": 100,
        "shares_outstanding": 100,
        "growth_rate": 0.10,
        "discount_rate": 0.10,
        "terminal_growth_rate": 0.0,
        "years": 2,
        "market_price": 8,
    }


def test_dcf_calculation(dcf_arguments):
    result = analytics_tools.calculate_intrinsic_value.invoke(dcf_arguments)
    # Forecast PV: 110/1.1 + 121/1.1**2 = 200.
    # Terminal PV: (121/0.1)/1.1**2 = 1000.
    assert result["pv_forecast_cash_flows"] == pytest.approx(200)
    assert result["pv_terminal_value"] == pytest.approx(1000)
    assert result["intrinsic_equity_value"] == pytest.approx(1200)
    assert result["intrinsic_value_per_share"] == pytest.approx(12)
    assert result["margin_of_safety_pct"] == pytest.approx((12 - 8) / 12 * 100)


def test_negative_margin_of_safety(dcf_arguments):
    result = analytics_tools.calculate_intrinsic_value.invoke({
        **dcf_arguments, "market_price": 18,
    })
    assert result["margin_of_safety_pct"] == pytest.approx(-50)


def test_dcf_without_market_price(dcf_arguments):
    result = analytics_tools.calculate_intrinsic_value.invoke({
        **dcf_arguments, "market_price": None,
    })
    assert result["margin_of_safety_pct"] is None


@pytest.mark.parametrize(
    "override",
    [
        {"base_cash_flow": 0},
        {"shares_outstanding": 0},
        {"growth_rate": -1},
        {"terminal_growth_rate": -1},
        {"discount_rate": 0},
        {"terminal_growth_rate": 0.10},
        {"years": 0},
        {"market_price": 0},
    ],
)
def test_invalid_valuation_inputs(dcf_arguments, override):
    with pytest.raises(ValueError):
        analytics_tools.calculate_intrinsic_value.invoke({
            **dcf_arguments, **override,
        })


@pytest.fixture
def valuation_inputs(monkeypatch):
    earnings = Mock(return_value={
        "ticker": "TEST",
        "company_name": "Test Corporation",
        "observations": [
            {"period_end": "2025-12-31", "free_cash_flow": 100},
        ],
        "warnings": [],
    })
    shares = Mock()
    shares.invoke.return_value = {
        "cik": 1234,
        "observations": [{"end": "2026-02-01", "val": 100}],
        "warnings": [],
    }
    quote = Mock()
    quote.invoke.return_value = {
        "symbol": "TEST",
        "close": "8",
        "currency": "USD",
        "datetime": "2026-02-02",
    }

    monkeypatch.setattr(valuation, "analyze_earnings_quality", earnings)
    monkeypatch.setattr(valuation, "get_financial_metric", shares)
    monkeypatch.setattr(valuation, "get_market_quote", quote)
    monkeypatch.setattr(valuation, "get_company_submissions",
                        Mock(return_value={"tickers": ["TEST"]}))
    return earnings, shares, quote


def _value_company():
    return analytics_tools.value_company.invoke({
        "ticker": " test ",
        "growth_rate": 0.10,
        "discount_rate": 0.10,
        "terminal_growth_rate": 0.0,
        "years": 2,
    })


def test_value_company(valuation_inputs):
    earnings, shares, quote = valuation_inputs
    result = _value_company()

    assert result["ticker"] == "TEST"
    assert result["currency"] == "USD"
    assert result["intrinsic_value_per_share"] == pytest.approx(12)
    assert result["cash_flow_basis"] == "latest_annual_fcf_proxy"
    assert result["cash_flow_period_end"] == "2025-12-31"
    assert result["shares_outstanding_date"] == "2026-02-01"
    assert result["market_price_date"] == "2026-02-02"
    assert any("not full FCFE" in w for w in result["warnings"])

    earnings.assert_called_once_with("TEST", limit=1)
    shares.invoke.assert_called_once_with({
        "ticker": "TEST", "metric": "shares_outstanding",
        "period": "quarterly", "limit": 1,
    })
    quote.invoke.assert_called_once_with({"symbol": "TEST"})


def test_value_company_missing_cash_flow(valuation_inputs):
    earnings, shares, quote = valuation_inputs
    earnings.return_value["observations"][0]["free_cash_flow"] = None
    with pytest.raises(ValueError, match="free cash flow"):
        _value_company()
    shares.invoke.assert_not_called()
    quote.invoke.assert_not_called()


def test_value_company_missing_shares(valuation_inputs):
    _, shares, quote = valuation_inputs
    shares.invoke.return_value["observations"] = []
    with pytest.raises(ValueError, match="shares outstanding"):
        _value_company()
    quote.invoke.assert_not_called()


def test_value_company_currency_mismatch(valuation_inputs):
    _, _, quote = valuation_inputs
    quote.invoke.return_value["currency"] = "EUR"
    with pytest.raises(ValueError, match="USD market quote"):
        _value_company()

def test_value_company_multiple_share_classes(valuation_inputs):
    _, _, quote = valuation_inputs
    valuation.get_company_submissions.return_value = {"tickers": ["TEST", "TEST-B"]}
    with pytest.raises(ValueError, match="share classes"):
        _value_company()
    quote.invoke.assert_not_called()


def test_value_company_wrong_quote(valuation_inputs):
    _, _, quote = valuation_inputs
    quote.invoke.return_value["symbol"] = "TEST-B"
    with pytest.raises(ValueError, match="different share class"):
        _value_company()
