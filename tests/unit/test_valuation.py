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


def _filing_html(
    classes, listings, rights="", *, cik="0000001234",
    report="2025-12-31", observed="2026-02-01", preferred=None, balance=None,
):
    """Minimal representative iXBRL: cover and dimensional facts."""
    def context(id_, member, end):
        axis = (f'<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementClassOfStockAxis">'
                f'{member}</xbrldi:explicitMember></xbrli:segment>') if member else ""
        return (f'<xbrli:context id="{id_}"><xbrli:entity><xbrli:identifier scheme="sec">'
                f'{cik}</xbrli:identifier>{axis}</xbrli:entity>'
                f'<xbrli:period><xbrli:instant>{end}</xbrli:instant></xbrli:period></xbrli:context>')

    contexts, facts = [], []
    for i, (member, count) in enumerate(classes.items()):
        id_ = f"cover{i}"
        contexts.append(context(id_, member, observed))
        raw, scale = count if isinstance(count, tuple) else (f"{count:,}", 0)
        facts.append(
            f'<ix:nonFraction name="dei:EntityCommonStockSharesOutstanding" '
            f'contextRef="{id_}" unitRef="shares" scale="{scale}" format="ixt:num-dot-decimal">'
            f'{raw}</ix:nonFraction>'
        )
    for i, (member, (symbol, title)) in enumerate(listings.items()):
        id_ = f"listing{i}"
        contexts.append(context(id_, member, report))
        facts.extend([
            f'<ix:nonNumeric name="dei:Security12bTitle" contextRef="{id_}">{title}</ix:nonNumeric>',
            f'<ix:nonNumeric name="dei:TradingSymbol" contextRef="{id_}">{symbol}</ix:nonNumeric>',
        ])
    if preferred is not None:
        contexts.append(context("pref", "", report))
        facts.append('<ix:nonFraction name="us-gaap:PreferredStockSharesOutstanding" '
                     f'contextRef="pref" unitRef="shares">{preferred}</ix:nonFraction>')
    for i, (member, count) in enumerate((balance or {}).items()):
        id_ = f"balance{i}"
        contexts.append(context(id_, member, report))
        facts.append('<ix:nonFraction name="us-gaap:CommonStockSharesOutstanding" '
                     f'contextRef="{id_}" unitRef="shares">{count}</ix:nonFraction>')
    return ("<html><body><ix:header><ix:resources>" + "".join(contexts)
            + '<xbrli:unit id="shares"><xbrli:measure> xbrli:shares </xbrli:measure></xbrli:unit>'
            + "</ix:resources></ix:header>" + "".join(facts) + f"<p>{rights}</p></body></html>").encode()


_A = "test:ClassACommonStockMember"
_B = "test:ClassBCommonStockMember"
_C = "test:ClassCCapitalStockMember"
_COMMON = "us-gaap:CommonStockMember"
_DEBT = "test:NotesDueMember"
_EQUAL = "Class A common stock and Class B common stock share equally in dividends."
_RATIO = ("Class B common stock possesses dividend and distribution rights equal to "
          "one-fifteen-hundredth (1/1,500) of such rights of Class A common stock.")
_ALL_EQUAL = "The rights of the holders of each class of our common and capital stock are identical, except with respect to voting."
_URL = "https://www.sec.gov/Archives/edgar/data/1234/000000123426000001/report.htm"


def _submissions(tickers, quarterly=False):
    data = {"tickers": tickers, "filings": {"recent": {
        "form": ["10-K"], "reportDate": ["2025-12-31"],
        "filingDate": ["2026-02-02"], "accessionNumber": ["0000001234-26-000001"],
        "primaryDocument": ["report.htm"],
    }}}
    if quarterly:
        cols = data["filings"]["recent"]
        for key, value in {
            "form": "10-Q", "reportDate": "2026-09-30", "filingDate": "2026-11-02",
            "accessionNumber": "0000001234-26-000002", "primaryDocument": "quarter.htm",
        }.items():
            cols[key].append(value)
    return data


def _fundamentals(rows, ticker="TEST", period="annual"):
    metrics = {}
    for key in ("operating_cash_flow", "capital_expenditures", "revenue", "stock_based_compensation",
                "depreciation", "depreciation_and_amortization", "operating_income",
                "nonoperating_interest_income"):
        obs = [{"start": start, "end": end, "val": values[key], "xbrl_tag": key}
               for start, end, values in rows if key in values]
        metrics[key] = {"unit": "USD", "observations": obs, "missing_period_ends": []}
    return {"ticker": ticker, "cik": 1234, "company_name": "Test Corporation",
            "period": period, "fundamentals": metrics}


def _annual_rows(cash_flows):
    return [(f"{year}-01-01", f"{year}-12-31",
             {"operating_cash_flow": fcf + 10, "capital_expenditures": 10,
              "revenue": fcf * 4, "stock_based_compensation": 0})
            for year, fcf in enumerate(cash_flows, 2021)]


@pytest.fixture
def valuation_inputs(monkeypatch):
    earnings = Mock(return_value=_fundamentals([
        ("2025-01-01", "2025-12-31", {"operating_cash_flow": 110,
         "capital_expenditures": 10, "revenue": 400})
    ]))
    fundamentals = Mock()
    fundamentals.invoke.side_effect = lambda args: (
        earnings.return_value if args["period"] == "annual"
        else _fundamentals([], ticker=earnings.return_value["ticker"], period="quarterly")
    )
    quote = Mock()
    quote.invoke.return_value = {"symbol": "TEST", "close": "8", "currency": "USD",
                                 "datetime": "2026-02-02"}
    download = Mock(return_value=(_URL, _filing_html({"": 100}, {"": ("TEST", "Common Stock")})))
    monkeypatch.setattr(valuation, "get_company_fundamentals", fundamentals)
    monkeypatch.setattr(valuation, "get_market_quote", quote)
    monkeypatch.setattr(valuation, "resolve_cik_from_ticker", Mock(return_value="0000001234"))
    monkeypatch.setattr(valuation, "get_company_submissions", Mock(return_value=_submissions(["TEST"])))
    monkeypatch.setattr(valuation, "download_filing", download)
    return earnings, quote, download


def _value_company(ticker="TEST"):
    return analytics_tools.value_company.invoke({
        "ticker": ticker, "growth_rate": 0.10, "discount_rate": 0.10,
        "terminal_growth_rate": 0.0, "years": 2,
    })


def _set_case(inputs, ticker, classes, listings, rights="", **kwargs):
    earnings, quote, download = inputs
    earnings.return_value["ticker"] = ticker
    quote.invoke.return_value["symbol"] = ticker
    valuation.get_company_submissions.return_value = _submissions([s for s, _ in listings.values()])
    download.return_value = (_URL, _filing_html(classes, listings, rights, **kwargs))


def test_value_company(valuation_inputs):
    earnings, quote, download = valuation_inputs
    result = _value_company(" test ")
    assert result["ticker"] == "TEST"
    assert result["currency"] == "USD"
    assert result["intrinsic_value_per_share"] == pytest.approx(11)
    assert result["cash_flow_basis"] == "annual_owner_earnings_proxy"
    assert result["cash_flow_period_end"] == "2025-12-31"
    assert result["shares_outstanding_date"] == "2026-02-01"
    assert result["market_price_date"] == "2026-02-02"
    assert result["share_basis"] == "reported_outstanding"
    assert result["share_basis_filing"]["source"] == _URL
    assert any("full FCFE" in w for w in result["warnings"])
    assert result["assumptions"]["growth_schedule"] == pytest.approx([0.1, 0.0])
    download.assert_called_once_with("0000001234", "0000001234-26-000001", "report.htm")
    quote.invoke.assert_called_once_with({"symbol": "TEST"})


def test_value_company_missing_cash_flow(valuation_inputs):
    earnings, quote, download = valuation_inputs
    earnings.return_value["fundamentals"]["operating_cash_flow"]["observations"] = []
    with pytest.raises(ValueError, match="free cash flow"):
        _value_company()
    download.assert_not_called()
    quote.invoke.assert_not_called()


def test_value_company_missing_shares(valuation_inputs):
    _, quote, download = valuation_inputs
    download.return_value = (_URL, _filing_html({}, {"": ("TEST", "Common Stock")}))
    with pytest.raises(ValueError, match="observation date"):
        _value_company()
    quote.invoke.assert_not_called()


def test_value_company_currency_mismatch(valuation_inputs):
    _, quote, _ = valuation_inputs
    quote.invoke.return_value["currency"] = "EUR"
    with pytest.raises(ValueError, match="USD market quote"):
        _value_company()


def test_value_company_wrong_quote(valuation_inputs):
    _, quote, _ = valuation_inputs
    quote.invoke.return_value["symbol"] = "TEST-B"
    with pytest.raises(ValueError, match="different share class"):
        _value_company()


@pytest.mark.parametrize("ticker", ["NVDA", "AAPL"])
def test_single_class_valuation_regression(valuation_inputs, ticker):
    _set_case(valuation_inputs, ticker, {"": 100}, {"": (ticker, "Common Stock")})
    result = _value_company(ticker)
    assert result["share_basis"] == "reported_outstanding"
    assert result["intrinsic_value_per_share"] == pytest.approx(11)


@pytest.mark.parametrize("ticker", ["BRK.A", "BRK-A", "BRK.B", "BRK-B", "OTHER-B"])
def test_fractional_rights_are_not_ticker_specific(valuation_inputs, ticker):
    base = "BRK" if ticker.startswith("BRK") else "OTHER"
    _set_case(valuation_inputs, ticker, {_A: 480476, _B: 1403805594},
              {_A: (base + "-A", "Class A Common Stock"),
               _B: (base + "-B", "Class B Common Stock"), _DEBT: ("DEBT", "Notes due 2050")},
              _RATIO)
    result = _value_company(ticker)
    total_b = 480476 * 1500 + 1403805594
    expected = total_b / 1500 if ticker[-1] == "A" else total_b
    assert result["assumptions"]["shares_outstanding"] == pytest.approx(expected)
    assert result["share_basis"] == "class_equivalent"
    assert result["share_target_class"] == f"Class {ticker[-1]}"
    assert result["share_class_counts"] == {"Class A": 480476, "Class B": 1403805594}
    assert result["share_rights_evidence"]


def test_equal_classes_unlisted_included_and_scaled(valuation_inputs):
    _set_case(valuation_inputs, "GOOGL",
              {_A: ("5,888", 6), _B: ("827", 6), _C: ("5,579", 6)},
              {_A: ("GOOGL", "Class A Common Stock"), _C: ("GOOG", "Class C Capital Stock")},
              _ALL_EQUAL)
    result = _value_company("GOOGL")
    assert result["assumptions"]["shares_outstanding"] == 12294000000
    assert result["share_economic_weights"] == {"Class A": 1, "Class B": 1, "Class C": 1}
    assert result["share_class_symbols"] == {"GOOGL": "Class A", "GOOG": "Class C"}


@pytest.mark.parametrize("ticker", ["META", "MA", "F", "SYNTH"])
def test_unlisted_class_and_other_share_rights_patterns(valuation_inputs, ticker):
    if ticker == "F":
        classes, listings = {_COMMON: 400, _B: 70}, {_COMMON: ("F", "Common Stock")}
        rights = "Common Stock and Class B Stock share equally in dividends."
    else:
        classes, listings = {_A: 400, _B: 70}, {_A: (ticker, "Class A Common Stock")}
        rights = _EQUAL
        if ticker == "META":
            rights = ("Holders of our Class A common stock and Class B common stock are entitled "
                      "to dividends. Shares of our Class B common stock are convertible into an "
                      "equivalent number of shares of our Class A common stock.")
        if ticker == "MA":
            rights = ("The company declared dividends on its Class A and Class B Common Stock. "
                      "Shares of Class B common stock are convertible on a one-for-one basis "
                      "into shares of Class A common stock.")
    _set_case(valuation_inputs, ticker, classes, listings, rights)
    result = _value_company(ticker)
    assert result["assumptions"]["shares_outstanding"] == 470
    assert result["share_basis"] == "class_equivalent"


def test_voting_rights_alone_are_not_economic(valuation_inputs):
    _set_case(valuation_inputs, "META", {_A: 400, _B: 70}, {_A: ("META", "Class A Common Stock")},
              "Class B common stock has ten votes for each vote of Class A common stock.")
    with pytest.raises(ValueError, match="Economic distribution rights"):
        _value_company("META")


def test_preferred_claim_not_valued_as_common(valuation_inputs):
    _set_case(valuation_inputs, "GOOG", {_A: 500, _B: 80, _C: 500},
              {_A: ("GOOGL", "Class A Common Stock"), _C: ("GOOG", "Class C Capital Stock")},
              _ALL_EQUAL, preferred=1000)
    with pytest.raises(ValueError, match="preferred equity"):
        _value_company("GOOG")


def test_class_absent_from_cover(valuation_inputs):
    _set_case(valuation_inputs, "META", {_A: 400}, {_A: ("META", "Class A Common Stock")},
              balance={_A: 399, _B: 70})
    with pytest.raises(ValueError, match="missing from the SEC cover counts"):
        _value_company("META")


def test_wrong_issuer(valuation_inputs):
    _set_case(valuation_inputs, "META", {_A: 400}, {_A: ("META", "Class A Common Stock")},
              cik="0000005678")
    with pytest.raises(ValueError, match="context"):
        _value_company("META")


def test_annual_rights_fallback(valuation_inputs):
    earnings, quote, download = valuation_inputs
    earnings.return_value["ticker"] = quote.invoke.return_value["symbol"] = "META"
    valuation.get_company_submissions.return_value = _submissions(["META"], quarterly=True)
    listing = {_A: ("META", "Class A Common Stock")}
    download.side_effect = [
        (_URL.replace("report.htm", "quarter.htm"),
         _filing_html({_A: 390, _B: 60}, listing, report="2026-09-30", observed="2026-10-28")),
        (_URL, _filing_html({_A: 400, _B: 70}, listing, _EQUAL)),
    ]
    result = _value_company("META")
    assert result["assumptions"]["shares_outstanding"] == 450
    assert result["share_basis_filing"]["form"] == "10-Q"
    assert result["share_rights_filing"]["form"] == "10-K"
    assert any("earlier annual" in w for w in result["warnings"])


def test_inconsistent_rights_rejected(valuation_inputs):
    _set_case(valuation_inputs, "BRK.B", {_A: 100, _B: 100},
              {_A: ("BRK.A", "Class A Common Stock"), _B: ("BRK.B", "Class B Common Stock")},
              _EQUAL + " " + _RATIO)
    with pytest.raises(ValueError, match="Conflicting economic rights"):
        _value_company("BRK.B")


def test_unmatched_listing(valuation_inputs):
    valuation.get_company_submissions.return_value = _submissions(["TEST", "OTHER"])
    with pytest.raises(ValueError, match="reconcile all listed"):
        _value_company()


def test_inconsistent_aggregate_not_silently_counted(valuation_inputs):
    _set_case(valuation_inputs, "META", {"": 100, _A: 400, _B: 70},
              {_A: ("META", "Class A Common Stock")}, _EQUAL)
    with pytest.raises(ValueError, match="do not reconcile"):
        _value_company("META")


def test_adr_rejected_as_common_share(valuation_inputs):
    _set_case(valuation_inputs, "ADR", {"": 100},
              {"": ("ADR", "American Depositary Shares")})
    with pytest.raises(ValueError, match="not a verified listed common"):
        _value_company("ADR")


def test_arbitrary_three_class_economic_graph(valuation_inputs):
    rights = (
        "Class B common stock has dividend and distribution rights equal to 1/4 of rights of Class A common stock. "
        "Class C capital stock has dividend and distribution rights equal to 50% of rights of Class B common stock."
    )
    _set_case(valuation_inputs, "XYZ-C", {_A: 100, _B: 50, _C: 25},
              {_A: ("XYZ-A", "Class A Common Stock"), _C: ("XYZ-C", "Class C Capital Stock")},
              rights)
    result = _value_company("XYZ-C")
    assert result["assumptions"]["shares_outstanding"] == 100 * 8 + 50 * 2 + 25
    assert result["share_economic_weights"] == {"Class A": 8, "Class B": 2, "Class C": 1}


def test_debt_ticker_is_not_a_common_class(valuation_inputs):
    _set_case(valuation_inputs, "DEBT", {_A: 400},
              {_A: ("STOCK", "Class A Common Stock"), _DEBT: ("DEBT", "Notes due 2050")})
    with pytest.raises(ValueError, match="not a verified listed common"):
        _value_company("DEBT")


def test_unknown_security_prevents_verification(valuation_inputs):
    _set_case(valuation_inputs, "STOCK", {_A: 400},
              {_A: ("STOCK", "Class A Common Stock"), _DEBT: ("X", "Unidentified Security")})
    with pytest.raises(ValueError, match="reconcile all listed"):
        _value_company("STOCK")


def test_missing_rights_are_not_inferred_from_conversion_only(valuation_inputs):
    _set_case(valuation_inputs, "META", {_A: 400, _B: 70}, {_A: ("META", "Class A Common Stock")},
              "Class B common stock is convertible on a one-for-one basis into shares of Class A common stock.")
    with pytest.raises(ValueError, match="Economic distribution rights"):
        _value_company("META")


def test_same_direction_conflicting_rights_rejected(valuation_inputs):
    _set_case(valuation_inputs, "BRK.B", {_A: 100, _B: 100},
              {_A: ("BRK.A", "Class A Common Stock"), _B: ("BRK.B", "Class B Common Stock")},
              _RATIO + " Class B common stock has dividend and distribution rights equal to 1/1000 of rights of Class A common stock.")
    with pytest.raises(ValueError, match="Conflicting economic rights"):
        _value_company("BRK.B")


@pytest.mark.parametrize("word", ["none", "None", "no", "NO", "zero"])
def test_sec_numwordsen_zero_preferred_shares(valuation_inputs, word):
    """Regression: real SEC filing tags zero issued preferred shares as 'none'."""
    _, _, download = valuation_inputs
    _set_case(valuation_inputs, "BRK.B", {_A: 480476, _B: 1403805594},
              {_A: ("BRK.A", "Class A Common Stock"),
               _B: ("BRK.B", "Class B Common Stock")}, _RATIO)
    url, html = download.return_value
    html = html.replace(
        b"</ix:resources>",
        b'<xbrli:context id="pref"><xbrli:entity><xbrli:identifier scheme="sec">'
        b'0000001234</xbrli:identifier></xbrli:entity><xbrli:period>'
        b'<xbrli:instant>2025-12-31</xbrli:instant></xbrli:period></xbrli:context>'
        b'</ix:resources>',
    ).replace(
        b"</body>",
        (f'<ix:nonFraction contextRef="pref" decimals="INF" format="ixt-sec:numwordsen" '
         f'name="us-gaap:PreferredStockSharesIssued" unitRef="shares">{word}</ix:nonFraction>'
         '</body>').encode(),
    )
    download.return_value = (url, html)
    result = _value_company("BRK.B")
    assert result["assumptions"]["shares_outstanding"] == 480476 * 1500 + 1403805594


@pytest.mark.parametrize("word", ["one", "unknown", "N/A", ""])
def test_sec_numwordsen_does_not_convert_unknown_words_to_zero(word):
    from bs4 import BeautifulSoup
    from adam.tools.analytics.share_basis import _integer
    fact = BeautifulSoup(
        f'<ix:nonFraction format="ixt-sec:numwordsen" unitRef="U_shares">{word}</ix:nonFraction>',
        "html.parser",
    ).find("ix:nonfraction")
    with pytest.raises(ValueError, match="Unsupported SEC word-form"):
        _integer(fact, {"U_shares": "shares"})


def test_none_without_sec_word_transform_is_not_zero():
    from bs4 import BeautifulSoup
    from adam.tools.analytics.share_basis import _integer
    fact = BeautifulSoup('<ix:nonFraction unitRef="shares">none</ix:nonFraction>', "html.parser").find("ix:nonfraction")
    with pytest.raises(ValueError, match="Invalid outstanding"):
        _integer(fact, {"shares": "shares"})


def test_automatic_operating_growth_is_company_specific():
    fast = valuation._operating_inputs(_fundamentals(_annual_rows([10, 20, 40, 80, 160])),
                                       _fundamentals([]), None, .02)
    slow = valuation._operating_inputs(_fundamentals(_annual_rows([100, 105, 110, 115, 120])),
                                       _fundamentals([]), None, .02)
    assert fast["growth_rate"] == .25
    assert slow["growth_rate"] == pytest.approx((130/110)**.25 - 1)
    assert fast["base_cash_flow"] == 160
    dcf = valuation._operating_scenario(fast, "Base", .25, .10, .02, 10, 10, 8)
    assert dcf["assumptions"]["growth_schedule"][0] == .25
    assert dcf["assumptions"]["growth_schedule"][-1] == pytest.approx(.02)


def test_ttm_and_sbc_uses_aligned_periods():
    annual = _annual_rows([80, 90, 100, 110, 120])
    quarterly = [
        (start, end, {"operating_cash_flow": 70, "capital_expenditures": 10,
                      "stock_based_compensation": 10, "revenue": 160})
        for start, end in [("2025-10-01", "2025-12-31"), ("2026-01-01", "2026-03-31"),
                           ("2026-04-01", "2026-06-30"), ("2026-07-01", "2026-09-30")]
    ]
    data = valuation._operating_inputs(_fundamentals(annual),
                                       _fundamentals(quarterly, period="quarterly"), None, .02)
    assert data["cash_flow_basis"] == "ttm_owner_earnings_proxy"
    assert data["cash_flow_period_end"] == "2026-09-30"
    assert data["cash_flow_inputs"]["reported_free_cash_flow"] == 240
    assert data["cash_flow_inputs"]["stock_based_compensation"] == 40
    assert data["base_cash_flow"] == 200
    assert data["cash_flow_inputs"]["adjusted_operating_cash_flow"] == 240
    data = valuation._operating_inputs(_fundamentals(annual),
                                       _fundamentals(quarterly[1:]), None, .02)
    assert data["cash_flow_basis"] == "annual_owner_earnings_proxy"
    assert any("four-quarter" in warning for warning in data["warnings"])


def test_no_fabricated_growth_or_positive_cash_flow():
    annual = _fundamentals(_annual_rows([100]))
    result = valuation._operating_inputs(annual, _fundamentals([]), None, .02)
    assert result["growth_rate"] == .02
    assert result["cash_flow_inputs"]["growth_source"] == "terminal_growth_assumption"
    with pytest.raises(ValueError, match="[Nn]onpositive"):
        valuation._operating_inputs(_fundamentals(_annual_rows([100, 90, -10])),
                                     _fundamentals([]), None, .02)


def test_newer_negative_ttm_not_replaced_with_positive_annual():
    quarterly = [(start, end, {"operating_cash_flow": 5, "capital_expenditures": 10})
                 for start, end in [("2025-10-01", "2025-12-31"), ("2026-01-01", "2026-03-31"),
                                    ("2026-04-01", "2026-06-30"), ("2026-07-01", "2026-09-30")]]
    result = valuation._operating_inputs(_fundamentals(_annual_rows([100, 100, 100, 100, 100])),
                                         _fundamentals(quarterly), None, .02)
    assert result["base_cash_flow"] == -20
    assert result["cash_flow_period_end"] == "2026-09-30"


def test_incomparable_tags_prevent_investment_normalization():
    data = _fundamentals(_annual_rows([50, 60, 70, 80, 90]))
    data["fundamentals"]["capital_expenditures"]["observations"][-1]["xbrl_tag"] = "different"
    result = valuation._operating_inputs(data, _fundamentals([]), None, .02)
    assert result["cash_flow_inputs"]["historical_capex_burden"] is None
    assert result["growth_rate"] == .02
    assert result["base_cash_flow"] == 90


def _investment_cycle_data():
    # Synthetic prior years; latest TTM reproduces the observed GOOGL
    # aggregate arithmetic (in billions, for deterministic testing).
    annual = [
        (f"{year}-01-01", f"{year}-12-31", {
            "operating_cash_flow": ocf, "capital_expenditures": capex,
            "stock_based_compensation": sbc, "revenue": revenue})
        for year, ocf, capex, sbc, revenue in [
            (2023, 100, 30, 20, 300),
            (2024, 125, 50, 23, 350),
            (2025, 150, 90, 25, 400),
        ]
    ]
    periods = [("2025-10-01", "2025-12-31"), ("2026-01-01", "2026-03-31"),
               ("2026-04-01", "2026-06-30"), ("2026-07-01", "2026-09-30")]
    quarterly = [(start, end, {"operating_cash_flow": 179.551/4,
                               "capital_expenditures": 159.804/4,
                               "stock_based_compensation": 30.409/4})
                 for start, end in periods]
    return _fundamentals(annual), _fundamentals(quarterly, period="quarterly")


def test_negative_adjusted_fcf_kept_in_investment_projection():
    annual, quarterly = _investment_cycle_data()
    data = valuation._operating_inputs(annual, quarterly, None, .02)
    a = data["cash_flow_inputs"]
    assert data["base_cash_flow"] == pytest.approx(-10.662)
    assert a["reported_free_cash_flow"] == pytest.approx(19.747)
    assert a["adjusted_operating_cash_flow"] == pytest.approx(149.142)
    assert a["revenue"] is None
    assert a["historical_capex_burdens"] == pytest.approx([30/80, 50/102, 90/125])
    assert data["growth_rate"] > 0
    dcf = valuation._operating_scenario(data, "Base", data["growth_rate"], .1, .02, 10, 10, 8)
    dcf.update(valuation_model="operating_cash_flow_dcf_v5", cash_flow_inputs=a)
    path = dcf["assumptions"]["forecast_operating_cash_flows"]
    flows = dcf["assumptions"]["forecast_cash_flows"]
    assert flows[0] < 0
    assert path[0]["capex_burden"] == pytest.approx(159.804/149.142)
    assert path[-1]["capex_burden"] == pytest.approx(50/102)
    assert all(r["cash_flow"] == pytest.approx(r["operating_cash_flow_after_sbc"]-r["capex"]) for r in path)
    assert dcf["pv_forecast_cash_flows"] == pytest.approx(sum(v / 1.1**i for i, v in enumerate(flows, 1)))
    assert dcf["pv_terminal_value"] == pytest.approx(flows[-1] * 1.02 / .08 / 1.1**10)
    from adam.ui.dashboard_data import cash_flow_projection
    assert [value for _, value in cash_flow_projection(dcf)] == pytest.approx(flows)
    path[0]["capex"] += 1
    assert not cash_flow_projection(dcf)


def test_negative_fcf_rejects_incompatible_investment_history():
    annual, quarterly = _investment_cycle_data()
    annual["fundamentals"]["stock_based_compensation"]["observations"][0]["xbrl_tag"] = "unmatched"
    with pytest.raises(ValueError, match="[Nn]onpositive"):
        valuation._operating_inputs(annual, quarterly, None, .02)


def test_recovery_rejects_short_forecast_and_unverified_target():
    with pytest.raises(ValueError, match="recovery scenario"):
        valuation.calculate_intrinsic_value(-10, 10, 0, .1, .02, years=5, recovery_cash_flow=50)
    with pytest.raises(ValueError, match="positive"):
        valuation.calculate_intrinsic_value(-10, 10, 0, .1, .02)


def test_same_tag_revenue_recovery_and_conflicts():
    _, quarterly = _investment_cycle_data()
    tag = "RevenueFromContractWithCustomerExcludingAssessedTax"
    rows = valuation._flow_rows(quarterly, True)
    facts = {"facts": {"us-gaap": {tag: {"units": {"USD": [
        {"start": r["period_start"], "end": r["period_end"], "val": 100+i,
         "form": "10-K" if i == 0 else "10-Q", "filed": "2026-11-01"}
        for i, r in enumerate(rows)
    ]}}}}}
    recovered = valuation._recover_ttm_revenue(quarterly, facts)
    assert recovered["revenue_recovery_tag"] == tag
    assert valuation._ttm(valuation._flow_rows(recovered, True))["revenue"] == 406
    # A conflicting selected reported revenue cannot be silently replaced.
    quarterly["fundamentals"]["revenue"]["observations"] = [{
        "start": rows[0]["period_start"], "end": rows[0]["period_end"],
        "val": 999, "xbrl_tag": "Revenues"}]
    assert valuation._recover_ttm_revenue(quarterly, facts) is quarterly
    assert valuation._ttm(valuation._flow_rows(quarterly, True))["revenue"] is None


def test_recovery_company_tool_with_verified_multiple_classes(monkeypatch, valuation_inputs):
    annual, quarterly = _investment_cycle_data()
    annual["ticker"] = quarterly["ticker"] = "GOOGL"
    earnings, _, _ = valuation_inputs
    earnings.return_value = annual
    # Use the same verified three-class fixture, never a ticker-specific override.
    _set_case(valuation_inputs, "GOOGL", {_A: 100, _B: 20, _C: 80},
              {_A: ("GOOGL", "Class A Common Stock"), _C: ("GOOG", "Class C Capital Stock")},
              _ALL_EQUAL)
    valuation.get_company_fundamentals.invoke.side_effect = lambda args: annual if args["period"] == "annual" else quarterly
    monkeypatch.setattr(valuation, "get_company_facts", Mock(return_value={"cik": 1234, "facts": {}}))
    result = valuation.value_company("GOOGL")
    assert result["valuation_model"] == "operating_cash_flow_dcf_v5"
    assert [s["scenario"] for s in result["valuation_scenarios"]] == ["Bear", "Base", "Bull"]
    assert result["assumptions"]["base_cash_flow"] == pytest.approx(-10.662)
    assert result["assumptions"]["shares_outstanding"] == 200
    assert result["share_economic_weights"] == {"Class A": 1, "Class B": 1, "Class C": 1}


def _preferred_depositary_case(inputs, ticker="GOOGL"):
    earnings, quotes, download = inputs
    a, b = "test:SeriesAPreferredStockMember", "test:SeriesBPreferredStockMember"
    listings = {_A: (ticker, "Class A Common Stock"),
                _C: ("GOOG", "Class C Capital Stock"),
                a: ("GOOGM", "Depositary Shares, each representing a 1/20th interest in a share of 6.25% of Series A Mandatory Convertible Preferred Stock"),
                b: ("GOOGN", "Depositary Shares, each representing a 1/20th interest in a share of 6.25% of Series B Mandatory Convertible Preferred Stock")}
    rights = ("The rights, including the liquidation and dividend rights, of the holders of our "
              "Class A, Class B, and Class C stock are identical, except with respect to voting. "
              "Preferred stock, 0 and 19 shares issued and outstanding allocated equally between each series. "
              "On June 5, 2026, the company issued an aggregate amount of 385 million Series A and Series B depositary shares, "
              "representing 19 million shares of mandatory convertible preferred stock, split evenly into Series A and Series B.")
    _set_case(inputs, ticker, {_A: 5_800_000_000, _B: 800_000_000, _C: 5_600_000_000},
              listings, rights, preferred=19)
    url, html = download.return_value
    html = html.replace(b'contextRef="pref" unitRef="shares">19', b'contextRef="pref" unitRef="shares" decimals="-6" scale="6">19')
    download.return_value = (url, html)
    earnings.return_value = _fundamentals([
        ("2025-01-01", "2025-12-31", {"operating_cash_flow": 110e9,
         "capital_expenditures": 10e9, "revenue": 400e9})], ticker=ticker)
    closing = {ticker: "282.49", "GOOGM": "42.42", "GOOGN": "41.90"}
    quotes.invoke.side_effect = lambda args: {
        "symbol": args["symbol"], "close": closing[args["symbol"]],
        "currency": "USD", "datetime": "2026-02-02"}
    return quotes, download


def test_preferred_listed_depositary_market_value_deducted_once(valuation_inputs):
    _preferred_depositary_case(valuation_inputs)
    result = _value_company("GOOGL")
    assert result["assumptions"]["shares_outstanding"] == 12.2e9
    pref = 192_500_000 * (42.42 + 41.90)
    assert result["preferred_market_value"] == pytest.approx(pref)
    assert result["total_equity_value_before_preferred"] == pytest.approx(1.1e12)
    assert result["intrinsic_equity_value"] == pytest.approx(1.1e12 - pref)
    assert result["intrinsic_value_per_share"] == pytest.approx((1.1e12 - pref) / 12.2e9)
    assert result["margin_of_safety_pct"] == pytest.approx(
        (1 - 282.49 / result["intrinsic_value_per_share"]) * 100)
    assert {row["symbol"]: row["quoted_units"] for row in result["preferred_valuation"]} == {
        "GOOGM": 192_500_000, "GOOGN": 192_500_000}
    assert result["share_economic_weights"] == {"Class A": 1, "Class B": 1, "Class C": 1}
    from adam.ui.dashboard_data import preferred_equity_bridge, valuation_scenarios
    assert preferred_equity_bridge(result)
    assert all(preferred_equity_bridge(case) for case in valuation_scenarios(result))
    # One common quote and one quote per preferred series, shared by all cases.
    assert valuation_inputs[1].invoke.call_count == 3


@pytest.mark.parametrize("old,new", [
    (b"385 million", b"500 million"),
    (b'decimals="-6"', b'decimals="INF"'),
    (b"allocated equally between each series", b"allocated across preferred series"),
    (b"Series A and Series B depositary shares", b"Series A and Series C depositary shares"),
    (b"PreferredStockSharesOutstanding", b"PreferredStockSharesIssued"),
    (b"1/20th", b"an unknown"),
])
def test_preferred_quantities_require_reconciliation(valuation_inputs, old, new):
    _, download = _preferred_depositary_case(valuation_inputs)
    url, html = download.return_value
    download.return_value = (url, html.replace(old, new))
    with pytest.raises(ValueError, match="preferred equity"):
        _value_company("GOOGL")


@pytest.mark.parametrize("override", [
    {"datetime": "2026-02-01"}, {"currency": "EUR"}, {"symbol": "OTHER"},
    {"close": "NaN"}, {"close": "0"}, {"close": "99999"},
])
def test_preferred_market_quotes_must_reconcile(valuation_inputs, override):
    quotes, _ = _preferred_depositary_case(valuation_inputs)
    original = quotes.invoke.side_effect
    quotes.invoke.side_effect = lambda args: {
        **original(args), **(override if args["symbol"] == "GOOGM" else {})
    }
    with pytest.raises(ValueError, match="[Pp]referred equity|USD market quote"):
        _value_company("GOOGL")


def test_preferred_allocation_with_negative_ttm(monkeypatch, valuation_inputs):
    _preferred_depositary_case(valuation_inputs)
    annual, quarterly = _investment_cycle_data()
    for data in (annual, quarterly):
        data["ticker"] = "GOOGL"
        for metric in data["fundamentals"].values():
            for obs in metric["observations"]:
                obs["val"] *= 1e9
    valuation.get_company_fundamentals.invoke.side_effect = lambda args: annual if args["period"] == "annual" else quarterly
    monkeypatch.setattr(valuation, "get_company_facts", Mock(return_value={"cik": 1234, "facts": {}}))
    result = valuation.value_company("GOOGL")
    assert result["valuation_model"] == "operating_cash_flow_dcf_v5"
    assert [s["scenario"] for s in result["valuation_scenarios"]] == ["Bear", "Base", "Bull"]
    assert result["assumptions"]["base_cash_flow"] == pytest.approx(-10.662e9)
    assert result["total_equity_value_before_preferred"] - result["preferred_market_value"] == pytest.approx(result["intrinsic_equity_value"])


def test_single_identified_listed_preferred_series(valuation_inputs):
    member = "test:SeriesAPreferredStockMember"
    _set_case(valuation_inputs, "TEST", {"": 100}, {
        "": ("TEST", "Common Stock"), member: ("TESTP", "Series A Preferred Stock")},
        preferred=2)
    _, quotes, download = valuation_inputs
    url, html = download.return_value
    # Match the outstanding-share context to the SEC-identified listed series.
    html = html.replace(b'contextRef="pref" unitRef="shares"', b'contextRef="listing1" unitRef="shares"')
    download.return_value = (url, html)
    quotes.invoke.side_effect = lambda args: {
        "symbol": args["symbol"], "close": "8" if args["symbol"] == "TEST" else "25",
        "currency": "USD", "datetime": "2026-02-02"}
    result = _value_company()
    assert result["preferred_market_value"] == 50
    assert result["intrinsic_equity_value"] == pytest.approx(1050)
    assert result["intrinsic_value_per_share"] == pytest.approx(10.5)

def test_scenarios_reconcile_and_share_basis_is_consistent(monkeypatch, valuation_inputs):
    from adam.ui.dashboard_data import valuation_scenarios, cash_flow_projection
    from adam.ui.valuation import valuation_html
    result = _value_company()
    cases = valuation_scenarios(result)
    assert [c["scenario"] for c in cases] == ["Bear", "Base", "Bull"]
    assert all(c["status"] == "success" for c in cases)
    assert all(c["assumptions"]["shares_outstanding"] == 100 for c in cases)
    assert cases[0]["intrinsic_value_per_share"] < cases[1]["intrinsic_value_per_share"] < cases[2]["intrinsic_value_per_share"]
    assert all(cash_flow_projection(c) for c in cases)
    assert "Bear · Intrinsic Value / Share" in valuation_html(result)
    assert "Scenario Normalized CAPEX / OCF" in valuation_html(result)
    result["valuation_scenarios"][0]["intrinsic_value_per_share"] *= 2
    assert valuation_scenarios(result)[0]["status"] == "unavailable"


def test_screenshot_alphabet_operating_cycle_is_not_nominal_fcf_recovery():
    """Regression from the user's saved financial snapshot, in USD billions."""
    annual = _fundamentals([
        (f"{year}-01-01", f"{year}-12-31", {
            "operating_cash_flow": ocf, "capital_expenditures": capex,
            "stock_based_compensation": sbc, "revenue": revenue, "depreciation": dep})
        for year, ocf, capex, sbc, revenue, dep in [
            (2023, 101.746, 32.251, 22.460, 307.394, 11.946),
            (2024, 125.299, 52.535, 22.785, 350.018, 15.311),
            (2025, 164.713, 91.447, 24.953, 402.836, 21.136),
        ]
    ])
    _, quarterly = _investment_cycle_data()
    # TTM depreciation: audited FY2025 plus 9M2026 less 9M2025.
    # The fixture partitions the reported TTM aggregate for deterministic
    # period alignment checks; these artificial quarters are not SEC facts.
    quarterly["fundamentals"]["depreciation"]["observations"] = [
        {**obs, "val": (21.136 + 21.955 - 15.096)/4, "xbrl_tag": "depreciation"}
        for obs in quarterly["fundamentals"]["operating_cash_flow"]["observations"]
    ]
    inputs = valuation._operating_inputs(annual, quarterly, None, .02)
    assert inputs["growth_rate"] == pytest.approx((402.836/307.394)**.5-1)
    investment = inputs["cash_flow_inputs"]
    assert investment["investment_model"] == "growth_linked_intensity"
    assert investment["maintenance_capex_ratio"] == pytest.approx((21.136 + 21.955 - 15.096)/149.142)
    assert investment["historical_net_capex_burdens"] == pytest.approx([
        (32.251-11.946)/(101.746-22.460),
        (52.535-15.311)/(125.299-22.785),
        (91.447-21.136)/(164.713-24.953),
    ])
    assert investment["investment_reference_growth"] == pytest.approx(inputs["growth_rate"])
    assert inputs["base_cash_flow"] == pytest.approx(-10.662)
    cases = []
    for case, delta in [("Bear", -.05), ("Base", 0), ("Bull", .05)]:
        result = valuation._operating_scenario(inputs, case, inputs["growth_rate"]+delta,
                                               .1, .02, 10, 12.294, 282.49)
        # Scale the preferred claims to the fixture's USD billions.
        valuation._apply_preferred_market_claims(result, None, {}, observed=[
            {"market_value": 192.5e-3*42.42}, {"market_value": 192.5e-3*41.90}
        ])
        assert result["assumptions"]["forecast_cash_flows"][0] < 0
        assert result["assumptions"]["forecast_cash_flows"][-1] > 0
        assert result["preferred_market_value"] == pytest.approx(16.2316)
        assert result["intrinsic_equity_value"] == pytest.approx(
            result["pv_forecast_cash_flows"]+result["pv_terminal_value"]-16.2316
        )
        from adam.ui.dashboard_data import cash_flow_projection
        result.update(valuation_model="operating_cash_flow_dcf_v5", cash_flow_inputs=investment)
        assert cash_flow_projection(result)
        path = result["assumptions"]["forecast_operating_cash_flows"]
        assert path[0]["capex_burden"] >= investment["current_capex_burden"] - 1e-10
        assert path[-1]["transition_capex"] == pytest.approx(0)
        assert path[-1]["capex_burden"] == pytest.approx(
            investment["maintenance_capex_ratio"] + .02 * investment["net_capex_burdens"][case] / investment["investment_reference_growth"])
        for row in path:
            assert row["capex"] == pytest.approx(row["maintenance_capex_proxy"] + row["growth_capex_proxy"] + row["transition_capex"])
        cases.append(result["intrinsic_value_per_share"])
    assert cases[0] < cases[1] < cases[2]


def test_growth_linked_nvidia_reported_aggregate():
    # SEC FY2026 cash flow statement and property/equipment note; TTM
    # cash totals from FY2026 + 9M FY2027 - 9M FY2026. Artificial quarter
    # partitions are only test inputs for the verified aggregate.
    annual = _fundamentals([
        (start, end, {"operating_cash_flow": ocf, "capital_expenditures": capex,
                      "stock_based_compensation": sbc, "revenue": rev,
                      "depreciation": dep, "depreciation_and_amortization": da})
        for start, end, ocf, capex, sbc, rev, dep, da in [
            ("2023-01-30", "2024-01-28", 28.090, 1.069, 3.549, 60.922, .894, 1.508),
            ("2024-01-29", "2025-01-26", 64.089, 3.236, 4.737, 130.497, 1.3, 1.864),
            ("2025-01-27", "2026-01-25", 102.718, 6.042, 6.386, 215.938, 2.4, 2.843),
        ]
    ])
    quarterly = _fundamentals([
        (start, end, {"operating_cash_flow": (102.718+122.675-66.530)/4,
                      "capital_expenditures": (6.042+8.856-4.758)/4,
                      "stock_based_compensation": (6.386+6.042-4.753)/4,
                      "depreciation_and_amortization": (2.843+3.378-2.031)/4})
        for start, end in [
            ("2025-10-27", "2026-01-25"), ("2026-01-26", "2026-04-26"),
            ("2026-04-27", "2026-07-26"), ("2026-07-27", "2026-10-25"),
        ]
    ], period="quarterly")
    # TTM revenue inferred approximately from the screenshot's rounded
    # 41.8% adjusted OCF conversion. This is a diagnostic fixture, not a
    # separately verified revenue observation.
    quarterly["fundamentals"]["revenue"]["observations"] = [
        {**obs, "val": (141.048+10.14)/.418/4, "xbrl_tag": "revenue"}
        for obs in quarterly["fundamentals"]["operating_cash_flow"]["observations"]
    ]
    inputs = valuation._operating_inputs(annual, quarterly, None, .02)
    a = inputs["cash_flow_inputs"]
    assert a["investment_model"] == "growth_linked_intensity"
    assert a["ocf_normalization"] == "historical_margin_convergence"
    assert inputs["growth_rate"] == .25
    assert a["scenario_growth_rates"] == pytest.approx({"Bear": .20, "Base": .25, "Bull": .30})
    assert a["base_observation"]["depreciation"] is None
    assert a["depreciation_period_end"] == "2026-01-25"
    assert inputs["base_cash_flow"] == pytest.approx(141.048)
    rates = []
    for name, delta in [("Bear", -.05), ("Base", 0), ("Bull", .05)]:
        result = valuation._operating_scenario(inputs, name, inputs["growth_rate"]+delta,
                                               .1, .02, 10, 24.0, 141.22)
        result.update(valuation_model="operating_cash_flow_dcf_v5", cash_flow_inputs=a)
        from adam.ui.dashboard_data import cash_flow_projection
        assert cash_flow_projection(result)
        rates.append(result["intrinsic_value_per_share"])
    assert rates[0] < rates[1] < rates[2]


def test_growth_linked_investment_sensitivity_and_fallback():
    annual, quarterly = _investment_cycle_data()
    annual["fundamentals"]["depreciation"]["observations"] = [
        {**obs, "val": 10, "xbrl_tag": "Depreciation"}
        for obs in annual["fundamentals"]["operating_cash_flow"]["observations"]
    ]
    inputs = valuation._operating_inputs(annual, quarterly, .12, .02)
    a = inputs["cash_flow_inputs"]
    assert inputs["growth_rate"] == .12
    assert a["investment_model"] == "growth_linked_intensity"
    low = valuation._operating_scenario(inputs, "Base", .12, .1, .02, 10, 10, 8)
    high = valuation._operating_scenario(inputs, "Base", .20, .1, .02, 10, 10, 8)
    assert high["assumptions"]["forecast_operating_cash_flows"][4]["growth_capex_proxy"] > low["assumptions"]["forecast_operating_cash_flows"][4]["growth_capex_proxy"]
    low.update(valuation_model="operating_cash_flow_dcf_v5", cash_flow_inputs=a)
    from adam.ui.dashboard_data import cash_flow_projection
    assert cash_flow_projection(low)
    low["assumptions"]["forecast_operating_cash_flows"][1]["growth_capex_proxy"] += 1
    assert not cash_flow_projection(low)
    # Incompatible tag: no silently stitched D&A.
    annual["fundamentals"]["depreciation"]["observations"][1]["xbrl_tag"] = "different"
    result = valuation._operating_inputs(annual, quarterly, None, .02)
    assert result["cash_flow_inputs"]["investment_model"] == "historical_intensity_fallback"
    annual["fundamentals"]["depreciation"]["observations"][1]["xbrl_tag"] = "Depreciation"
    # Nonpositive net investment cannot be dropped from the sensitivity.
    annual["fundamentals"]["depreciation"]["observations"][0]["val"] = 31
    result = valuation._operating_inputs(annual, quarterly, None, .02)
    assert result["cash_flow_inputs"]["investment_model"] == "historical_intensity_fallback"


def test_growth_linked_full_company_ui_and_old_record(monkeypatch, valuation_inputs):
    from adam.ui.dashboard_data import cash_flow_projection, valuation_options, valuation_scenarios
    from adam.ui.valuation import valuation_html
    annual, quarterly = _investment_cycle_data()
    annual["fundamentals"]["depreciation"]["observations"] = [
        {**obs, "val": 10, "xbrl_tag": "Depreciation"}
        for obs in annual["fundamentals"]["operating_cash_flow"]["observations"]
    ]
    valuation.get_company_fundamentals.invoke.side_effect = lambda args: annual if args["period"] == "annual" else quarterly
    monkeypatch.setattr(valuation, "get_company_facts", Mock(return_value={"cik": 1234, "facts": {}}))
    result = valuation.value_company("TEST")
    assert result["valuation_model"] == "operating_cash_flow_dcf_v5"
    assert result["cash_flow_inputs"]["investment_model"] == "growth_linked_intensity"
    cases = valuation_scenarios(result)
    assert all(c["status"] == "success" and cash_flow_projection(c) for c in cases)
    assert valuation_options([{"tool": "value_company", "data": result, "status": "success"}], "TEST")
    assert "Replacement CAPEX / OCF (Proxy)" in valuation_html(result)
    assert "Scenario Net CAPEX / OCF" in valuation_html(result)
    assert "Incremental OCF / Net CAPEX" not in valuation_html(result)
    result["valuation_scenarios"][2]["assumptions"]["net_capex_burden"] *= 2
    assert valuation_scenarios(result)[2]["status"] == "unavailable"
    # Historical v2 saved data still uses the original deterministic path.
    annual, quarterly = _investment_cycle_data()
    legacy_inputs = valuation._operating_inputs(annual, quarterly, .05, .02, normalize_ocf=False)
    legacy = valuation._operating_scenario(legacy_inputs, "Base", .05, .1, .02, 10, 100, 8)
    legacy.update(valuation_model="operating_cash_flow_dcf_v2", cash_flow_inputs=legacy_inputs["cash_flow_inputs"])
    assert cash_flow_projection(legacy)


def _cash_rich_operating_company():
    """Synthetic company, monetary units arbitrary but consistent."""
    annual = _fundamentals([
        (f"{y}-01-01", f"{y}-12-31", {
            "operating_cash_flow": ocf, "capital_expenditures": capex,
            "stock_based_compensation": 8, "nonoperating_interest_income": interest,
            "revenue": revenue, "operating_income": ebit, "depreciation": dep,
        })
        for y, ocf, capex, interest, revenue, ebit, dep in [
            (2023, 100, 25, 4, 400, 80, 10),
            (2024, 120, 35, 5, 450, 90, 12),
            (2025, 150, 45, 6, 500, 100, 15),
        ]
    ])
    for key, value in {"cash_and_equivalents": 180, "current_assets": 400,
                       "short_term_investments": 80, "current_afs_debt_securities": 60}.items():
        annual["fundamentals"][key] = {
            "unit": "USD", "observations": [{"end": "2025-12-31", "val": value, "xbrl_tag": key}]
        }
    return annual, _fundamentals([])


def test_separated_liquid_assets_and_cash_conversion_reconcile():
    from adam.ui.dashboard_data import cash_flow_projection, valuation_breakdown
    from adam.ui.valuation import valuation_html
    annual, quarterly = _cash_rich_operating_company()
    inputs = valuation._operating_inputs(annual, quarterly, None, .02, allow_liquid_assets=True)
    a = inputs["cash_flow_inputs"]
    bridge = a["liquid_asset_adjustment"]
    assert bridge["status"] == "applied"
    assert bridge["reserve"] == 100
    assert bridge["excess_liquid_assets"] == 140
    assert a["adjusted_operating_cash_flow"] == 136
    assert inputs["base_cash_flow"] == 91
    assert a["normalized_ocf_multipliers"]["Base"] == pytest.approx((107/450)/(136/500))
    assert a["growth_scenario_source"] == "centered_five_point_sensitivity"
    rate = inputs["growth_rate"]
    dcf = valuation._operating_scenario(inputs, "Base", rate, .1, .02, 10, 100, 8)
    dcf.update(valuation_model="operating_cash_flow_dcf_v5", cash_flow_inputs=a, currency="USD")
    assert dcf["intrinsic_equity_value"] == pytest.approx(dcf["pv_forecast_cash_flows"] + dcf["pv_terminal_value"] + 140)
    assert cash_flow_projection(dcf)
    assert ("Excess Liquid Assets", 140) in valuation_breakdown(dcf)
    assert "Add: Excess Liquid Assets" in valuation_html(dcf)
    assert "Gross Interest Removed from OCF" in valuation_html(dcf)
    assert "Scenario OCF / Revenue Target" in valuation_html(dcf)
    other_price = valuation._operating_scenario(inputs, "Base", rate, .1, .02, 10, 100, 80)
    assert other_price["intrinsic_value_per_share"] == dcf["intrinsic_value_per_share"]
    assert other_price["margin_of_safety_pct"] < dcf["margin_of_safety_pct"]
    dcf["excess_liquid_asset_value"] += 1
    assert not cash_flow_projection(dcf)


@pytest.mark.parametrize("reason", ["missing_interest", "missing_cash", "wrong_date", "financial_sector", "overlap"])
def test_cash_adjustment_requires_verified_evidence(reason):
    annual, quarterly = _cash_rich_operating_company()
    facts = annual["fundamentals"]
    if reason == "missing_interest":
        facts["nonoperating_interest_income"]["observations"].pop()
    elif reason == "missing_cash":
        facts["cash_and_equivalents"]["observations"].clear()
    elif reason == "wrong_date":
        facts["cash_and_equivalents"]["observations"][0]["end"] = "2024-12-31"
    elif reason == "overlap":
        facts["short_term_investments"]["observations"][0]["val"] = 300
    i = valuation._operating_inputs(annual, quarterly, None, .02,
                                  allow_liquid_assets=reason != "financial_sector")
    b = i["cash_flow_inputs"]["liquid_asset_adjustment"]
    if reason == "overlap":
        assert b["status"] == "applied"
        assert b["included_debt_securities"] is None
        assert b["excess_liquid_assets"] == 80
    else:
        assert b["status"] == "not_applied"
        assert i["cash_flow_inputs"]["adjusted_operating_cash_flow"] == 142


def test_preferred_claim_after_surplus_is_deducted_once():
    from adam.ui.dashboard_data import cash_flow_projection, preferred_equity_bridge
    annual, quarterly = _cash_rich_operating_company()
    i = valuation._operating_inputs(annual, quarterly, .06, .02, allow_liquid_assets=True)
    result = valuation._operating_scenario(i, "Base", .06, .1, .02, 10, 100, 8)
    observed = [{"symbol": "TESTP", "market_value": 20, "market_price": 5, "quoted_units": 4,
                 "currency": "USD", "quote_date": "2026-02-02"}]
    valuation._apply_preferred_market_claims(result, None, {}, observed=observed)
    result.update(valuation_model="operating_cash_flow_dcf_v5", cash_flow_inputs=i["cash_flow_inputs"],
                  currency="USD", market_price_date="2026-02-02")
    assert result["total_equity_value_before_preferred"] == pytest.approx(
        result["pv_forecast_cash_flows"] + result["pv_terminal_value"] + 140)
    assert cash_flow_projection(result)
    assert preferred_equity_bridge(result)
    result["assumptions"]["forecast_operating_cash_flows"][4]["ocf_normalization_factor"] += .01
    assert not cash_flow_projection(result)


@pytest.mark.parametrize("cash_flows", [[100, 104, 107, 111, 115], [20, 40, 100, 160, 250],
                                         [150, 130, 110, 125, 100]])
def test_general_operating_company_models(cash_flows):
    """Stable, rapidly growing and declining/cyclical businesses."""
    from adam.ui.dashboard_data import cash_flow_projection
    i = valuation._operating_inputs(_fundamentals(_annual_rows(cash_flows)), _fundamentals([]), None, .02)
    a = i["cash_flow_inputs"]
    assert a["ocf_normalization"] == "historical_margin_convergence"
    rates = a["scenario_growth_rates"]
    assert -.10 <= rates["Base"] <= .25
    assert rates["Bear"] == pytest.approx(rates["Base"]-.05)
    assert rates["Bull"] == pytest.approx(rates["Base"]+.05)
    for name in rates:
        result = valuation._operating_scenario(i, name, rates[name], .1, .02, 10, 100, 8)
        result.update(valuation_model="operating_cash_flow_dcf_v5", cash_flow_inputs=a)
        assert cash_flow_projection(result)


def test_financial_sector_is_only_a_proxy(monkeypatch, valuation_inputs):
    from adam.ui.valuation import valuation_html
    annual, quarterly = _cash_rich_operating_company()
    earnings, _, _ = valuation_inputs
    earnings.return_value = annual
    submissions = _submissions(["TEST"])
    submissions["sic"] = "6331"
    monkeypatch.setattr(valuation, "get_company_submissions", Mock(return_value=submissions))
    result = valuation.value_company("TEST")
    assert result["financial_sector_proxy_only"]
    assert result["excess_liquid_asset_value"] == 0
    assert result["cash_flow_inputs"]["ocf_normalization"] == "not_applied"
    html = valuation_html(result)
    assert "Illustrative Proxy per Share" in html
    assert "Proxy Gap (not MoS)" in html


def test_scenario_width_is_not_driven_by_historical_crash():
    # A fictional issuer has one pronounced contraction followed by rapid
    # expansion. Earlier one-year extremes are retained as evidence only.
    annual = _fundamentals(_annual_rows([20, 10, 45, 80, 160]))
    i = valuation._operating_inputs(annual, _fundamentals([]), None, .02)
    a = i["cash_flow_inputs"]
    assert a["observed_annual_growth_rates"][0] < -.10
    assert i["growth_rate"] == .25
    assert a["scenario_growth_rates"] == pytest.approx({"Bear": .20, "Base": .25, "Bull": .30})


def test_growth_sensitivity_respects_manual_base_near_negative_one():
    data = valuation._scenario_growth([], lambda row: 1, -.99)
    assert -1 < data["scenario_growth_rates"]["Bear"] < -.99
    assert data["scenario_growth_rates"]["Base"] == -.99
    assert data["scenario_growth_rates"]["Bull"] == pytest.approx(-.985)
    assert data["scenario_growth_width"] == pytest.approx(.005)


def test_tiny_net_capex_does_not_explode_into_incremental_cash_yield():
    annual, quarterly = _cash_rich_operating_company()
    observations = annual["fundamentals"]["capital_expenditures"]["observations"]
    for capex, dep in zip(observations, annual["fundamentals"]["depreciation"]["observations"]):
        capex["val"] = dep["val"] + .00001
    i = valuation._operating_inputs(annual, quarterly, None, .02, allow_liquid_assets=True)
    a = i["cash_flow_inputs"]
    assert a["investment_model"] == "growth_linked_intensity"
    assert "incremental_cash_yields" not in a
    assert 0 < a["net_capex_burdens"]["Base"] < .000001
    assert .05 <= a["investment_reference_growth"] <= .25
    r = valuation._operating_scenario(i, "Base", i["growth_rate"], .1, .02, 10, 100, 8)
    assert all(row["capex"] >= row["maintenance_capex_proxy"]
               for row in r["assumptions"]["forecast_operating_cash_flows"])
    from adam.ui.dashboard_data import cash_flow_projection
    r.update(valuation_model="operating_cash_flow_dcf_v5", cash_flow_inputs=a)
    assert cash_flow_projection(r)
    a["investment_reference_growth"] = .001
    assert not cash_flow_projection(r)


def test_growth_intensity_is_anchored_to_three_years_and_bounded_reference():
    annual, quarterly = _cash_rich_operating_company()
    a = valuation._operating_inputs(annual, quarterly, None, .02)["cash_flow_inputs"]
    lo, median, hi = sorted(a["historical_net_capex_burdens"])
    assert a["net_capex_burdens"] == pytest.approx({
        "Bear": (median+hi)/2, "Base": median, "Bull": (lo+median)/2
    })
    # The reference convention is capped, not the Bull growth assumption.
    assert .05 <= a["investment_reference_growth"] <= .25


def test_low_growth_does_not_infer_costless_reinvestment():
    annual, quarterly = _cash_rich_operating_company()
    # With nearly flat revenue and OCF, do not infer a productivity
    # coefficient from an unstable low-growth denominator.
    for key, values in {
        "operating_cash_flow": [100, 101, 102],
        "revenue": [400, 401, 402],
    }.items():
        for obs, value in zip(annual["fundamentals"][key]["observations"], values):
            obs["val"] = value
    i = valuation._operating_inputs(annual, quarterly, None, .02)
    a = i["cash_flow_inputs"]
    assert a["investment_model"] == "historical_intensity_fallback"
    low, middle, high = sorted(a["historical_capex_burdens"])
    assert a["normalized_capex_burdens"] == pytest.approx({
        "Bear": (middle+high)/2, "Base": middle, "Bull": (low+middle)/2
    })
