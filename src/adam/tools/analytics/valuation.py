"""Equity discounted cash flow valuation."""

from math import isfinite

from adam.clients.sec_edgar_client import get_company_submissions
from adam.tools.analytics.earnings_quality import analyze_earnings_quality
from adam.tools.fundamental_data.fundamental_data_tools import (
    get_financial_metric,
)
from adam.tools.market_data.market_data_tools import get_market_quote


def _validate_assumptions(
    growth_rate: float,
    discount_rate: float,
    terminal_growth_rate: float,
    years: int,
) -> None:
    if not all(
        isfinite(rate)
        for rate in (growth_rate, discount_rate, terminal_growth_rate)
    ):
        raise ValueError("Valuation rates must be finite.")
    if growth_rate <= -1 or terminal_growth_rate <= -1:
        raise ValueError("Growth rates must be greater than -1.")
    if discount_rate <= 0 or discount_rate <= terminal_growth_rate:
        raise ValueError(
            "Cost of equity must be positive and exceed terminal growth."
        )
    if (
        not isinstance(years, int)
        or isinstance(years, bool)
        or not 1 <= years <= 50
    ):
        raise ValueError("Forecast years must be an integer from 1 to 50.")


def calculate_intrinsic_value(
    base_cash_flow: float,
    shares_outstanding: float,
    growth_rate: float,
    discount_rate: float,
    terminal_growth_rate: float,
    years: int = 10,
    market_price: float | None = None,
) -> dict:
    """Estimate equity intrinsic value using a two-stage DCF.

    Args:
        base_cash_flow: Positive annual cash flow to equity, or an
            explicitly identified proxy, in the chosen currency.
        shares_outstanding: Positive number of outstanding shares.
        growth_rate: Annual forecast cash flow growth as a decimal.
        discount_rate: Cost of equity as a positive decimal.
        terminal_growth_rate: Perpetual growth as a decimal, below
            the discount rate.
        years: Number of forecast years, between 1 and 50.
        market_price: Optional positive price per share, in the same
            currency and share basis as the valuation.

    Returns:
        Present values of cash flows and terminal value, estimated
        equity value per share, margin of safety, and assumptions.
    """
    _validate_assumptions(
        growth_rate, discount_rate, terminal_growth_rate, years
    )
    if not isfinite(base_cash_flow) or base_cash_flow <= 0:
        raise ValueError("Base cash flow must be finite and positive.")
    if not isfinite(shares_outstanding) or shares_outstanding <= 0:
        raise ValueError("Shares outstanding must be finite and positive.")
    if market_price is not None and (
        not isfinite(market_price) or market_price <= 0
    ):
        raise ValueError("Market price must be finite and positive.")

    cash_flow = base_cash_flow
    pv_cash_flows = 0.0
    discount_factor = 1.0

    for _ in range(years):
        cash_flow *= 1 + growth_rate
        discount_factor /= 1 + discount_rate
        pv_cash_flows += cash_flow * discount_factor

    terminal_value = (
        cash_flow * (1 + terminal_growth_rate)
        / (discount_rate - terminal_growth_rate)
    )
    pv_terminal_value = terminal_value * discount_factor
    equity_value = pv_cash_flows + pv_terminal_value
    intrinsic_value = equity_value / shares_outstanding

    if not all(
        isfinite(number) and number > 0
        for number in (equity_value, intrinsic_value)
    ):
        raise ValueError(
            "Valuation produced a non-finite or nonpositive value."
        )

    margin_of_safety = (
        (1 - market_price / intrinsic_value) * 100
        if market_price is not None else None
    )
    if margin_of_safety is not None and not isfinite(margin_of_safety):
        raise ValueError("Margin of safety is not finite.")

    return {
        "method": "equity_dcf",
        "assumptions": {
            "base_cash_flow": base_cash_flow,
            "shares_outstanding": shares_outstanding,
            "growth_rate": growth_rate,
            "discount_rate": discount_rate,
            "terminal_growth_rate": terminal_growth_rate,
            "years": years,
        },
        "pv_forecast_cash_flows": pv_cash_flows,
        "terminal_value": terminal_value,
        "pv_terminal_value": pv_terminal_value,
        "terminal_value_share_pct": pv_terminal_value / equity_value * 100,
        "intrinsic_equity_value": equity_value,
        "intrinsic_value_per_share": intrinsic_value,
        "market_price": market_price,
        "margin_of_safety_pct": margin_of_safety,
        "warnings": [
            "The estimate depends on supplied cash flow and discount "
            "rate assumptions; terminal growth is assumed perpetual.",
            "Margin of safety is measured relative to intrinsic value, "
            "not as a percentage of market price.",
        ],
    }


def value_company(
    ticker: str,
    growth_rate: float,
    discount_rate: float,
    terminal_growth_rate: float,
    years: int = 10,
) -> dict:
    """Estimate a company's equity value using SEC facts and market data.

    Uses latest annual operating cash flow less reported CAPEX as a
    proxy for cash flow to equity, latest available SEC share count,
    and a USD market quote. All valuation rates are explicit assumptions.

    Args:
        ticker: Company stock ticker.
        growth_rate: Annual forecast cash flow growth as a decimal.
        discount_rate: Cost of equity as a positive decimal.
        terminal_growth_rate: Perpetual growth as a decimal.
        years: Number of forecast years, between 1 and 50.

    Returns:
        DCF estimate, market comparison, dated financial inputs,
        assumptions, and limitations.
    """
    _validate_assumptions(
        growth_rate, discount_rate, terminal_growth_rate, years
    )
    ticker = ticker.strip().upper()
    if not ticker:
        raise ValueError("Ticker cannot be empty.")

    earnings = analyze_earnings_quality(ticker, limit=1)
    if not earnings["observations"]:
        raise ValueError("No annual financial observations available.")

    latest = earnings["observations"][-1]
    cash_flow = latest["free_cash_flow"]
    if cash_flow is None or not isfinite(cash_flow) or cash_flow <= 0:
        raise ValueError(
            "Latest annual free cash flow is unavailable or nonpositive."
        )

    shares_data = get_financial_metric.invoke({
        "ticker": ticker,
        "metric": "shares_outstanding",
        "period": "quarterly",
        "limit": 1,
    })
    share_observations = shares_data["observations"]
    if not share_observations:
        raise ValueError("SEC shares outstanding are unavailable.")

    share_observation = share_observations[-1]
    shares = share_observation.get("val")
    if shares is None or not isfinite(shares) or shares <= 0:
        raise ValueError("SEC shares outstanding are unavailable or invalid.")

    # Company Facts does not establish a class-specific conversion ratio.
    # A company-level cash flow divided by one class's shares can produce an
    # invalid per-share valuation (especially when classes have different rights).
    cik = shares_data.get("cik")
    if not cik:
        raise ValueError("SEC issuer identity is unavailable for share-basis validation.")
    submissions = get_company_submissions(str(cik).zfill(10))
    def normalize(symbol: str) -> str:
        return symbol.strip().upper().replace(".", "-")
    listed_symbols = {
        normalize(symbol) for symbol in submissions.get("tickers", [])
        if isinstance(symbol, str) and symbol.strip()
    }
    if listed_symbols != {normalize(ticker)}:
        raise ValueError(
            "Cannot establish a comparable per-share basis for this issuer. "
            "Multiple or unmatched listed share classes require a verified conversion."
        )

    quote = get_market_quote.invoke({"symbol": ticker})
    if normalize(str(quote.get("symbol") or "")) != normalize(ticker):
        raise ValueError("Market quote refers to a different share class.")
    if quote.get("currency") != "USD":
        raise ValueError("A USD market quote is required for this valuation.")

    try:
        market_price = float(quote["close"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Market quote has no valid closing price.") from error

    result = calculate_intrinsic_value(
        base_cash_flow=cash_flow,
        shares_outstanding=shares,
        growth_rate=growth_rate,
        discount_rate=discount_rate,
        terminal_growth_rate=terminal_growth_rate,
        years=years,
        market_price=market_price,
    )

    return {
        **result,
        "ticker": earnings["ticker"],
        "company_name": earnings["company_name"],
        "currency": "USD",
        "source": "SEC EDGAR; Twelve Data",
        "cash_flow_basis": "latest_annual_fcf_proxy",
        "share_listing_checked": True,
        "cash_flow_period_end": latest["period_end"],
        "shares_outstanding_date": share_observation["end"],
        "market_price_date": quote.get("datetime"),
        "warnings": list(dict.fromkeys([
            *earnings["warnings"],
            *shares_data.get("warnings", []),
            *result["warnings"],
            "Operating cash flow less CAPEX is a proxy, not full FCFE; "
            "net borrowing and other equity cash flow adjustments are omitted.",
            "Annual cash flow, reported shares and market price may have "
            "different observation dates.",
            "Share classes, ADR ratios and stock splits must be checked "
            "before interpreting per-share values.",
        ])),
    }
