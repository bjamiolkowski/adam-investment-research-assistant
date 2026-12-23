"""Unit tests for XBRL financial observation processing."""

import pytest

from adam.tools.fundamental_data.xbrl_processing import (
    extract_financial_fact,
    filter_financial_observations,
    derive_quarterly_observations,
    get_reporting_period_ends,
    process_financial_metric,
)


def _observation(start, end, value, form="10-Q", filed="2026-03-01"):
    """Build a synthetic SEC financial observation."""
    return {
        "start": start,
        "end": end,
        "val": value,
        "form": form,
        "filed": filed,
    }


@pytest.fixture
def cumulative_observations():
    return [
        _observation("2025-01-01", "2025-03-31", 100),
        _observation("2025-01-01", "2025-06-30", 230),
        _observation("2025-01-01", "2025-09-30", 380),
        _observation("2025-01-01", "2025-12-31", 560, "10-K"),
    ]


def test_extract_financial_fact(cumulative_observations):
    company_facts = {
        "facts": {
            "us-gaap": {
                "NetIncomeLoss": {
                    "units": {
                        "USD": cumulative_observations,
                    },
                },
            },
        },
    }

    assert (
        extract_financial_fact(company_facts, "NetIncomeLoss")
        == cumulative_observations
    )


def test_extract_missing_financial_fact():
    assert extract_financial_fact({}, "NetIncomeLoss") == []


def test_filter_annual_observations(cumulative_observations):
    result = filter_financial_observations(
        cumulative_observations,
        period="annual",
    )

    assert len(result) == 1
    assert result[0]["val"] == 560


def test_filter_reported_fourth_quarter():
    observations = [
        _observation("2025-10-01", "2025-12-31", 180, "10-K"),
    ]

    result = filter_financial_observations(
        observations,
        period="quarterly",
    )

    assert len(result) == 1
    assert result[0]["val"] == 180


def test_keep_latest_filed_observation():
    observations = [
        _observation(
            "2025-01-01",
            "2025-12-31",
            500,
            "10-K",
            "2026-02-01",
        ),
        _observation(
            "2025-01-01",
            "2025-12-31",
            560,
            "10-K/A",
            "2026-03-01",
        ),
    ]

    result = filter_financial_observations(observations)

    assert len(result) == 1
    assert result[0]["val"] == 560


def test_derive_quarterly_values(cumulative_observations):
    result = derive_quarterly_observations(
        cumulative_observations
    )

    assert [obs["val"] for obs in result] == [
        100, 130, 150, 180,
    ]

    assert [obs["derived"] for obs in result] == [
        False, True, True, True,
    ]

    assert all(
        obs["sources"]
        for obs in result
        if obs["derived"]
    )


def test_derive_fourth_quarter_without_nine_months():
    observations = [
        _observation("2025-01-01", "2025-03-31", 100),
        _observation("2025-04-01", "2025-06-30", 130),
        _observation("2025-07-01", "2025-09-30", 150),
        _observation("2025-01-01", "2025-12-31", 560, "10-K"),
    ]

    result = derive_quarterly_observations(observations)

    assert len(result) == 4
    assert result[-1]["val"] == 180
    assert result[-1]["derived"] is True


def test_prefer_reported_quarter(cumulative_observations):
    observations = [
        *cumulative_observations,
        _observation("2025-10-01", "2025-12-31", 181, "10-K"),
    ]

    result = derive_quarterly_observations(observations)

    assert result[-1]["val"] == 181
    assert result[-1]["derived"] is False


def test_exclude_conflicting_derived_values(
    cumulative_observations,
):
    observations = [
        *cumulative_observations,
        _observation("2025-07-01", "2025-09-30", 155),
    ]

    result = derive_quarterly_observations(observations)

    assert not any(
        obs["end"] == "2025-12-31"
        for obs in result
    )


def test_filter_point_in_time_observations():
    observations = [
        {
            "end": "2025-12-31",
            "val": 1000,
            "form": "10-K",
            "filed": "2026-03-01",
        },
    ]

    result = filter_financial_observations(
        observations,
        period_ends={"2025-12-31"},
    )

    assert len(result) == 1
    assert result[0]["val"] == 1000


def test_infer_reporting_periods(cumulative_observations):
    company_facts = {
        "facts": {
            "us-gaap": {
                "NetIncomeLoss": {
                    "units": {
                        "USD": cumulative_observations,
                    },
                },
            },
        },
    }

    result = get_reporting_period_ends(
        company_facts,
        period="quarterly",
    )

    assert result == {
        "2025-03-31",
        "2025-06-30",
        "2025-09-30",
        "2025-12-31",
    }


def test_missing_quarterly_eps(cumulative_observations):
    company_facts = {
        "facts": {
            "us-gaap": {
                "NetIncomeLoss": {
                    "units": {
                        "USD": cumulative_observations,
                    },
                },
                "EarningsPerShareDiluted": {
                    "units": {
                        "USD/shares": [
                            _observation(
                                "2025-01-01", "2025-03-31", 1.0
                            ),
                            _observation(
                                "2025-04-01", "2025-06-30", 1.3
                            ),
                            _observation(
                                "2025-07-01", "2025-09-30", 1.5
                            ),
                            _observation(
                                "2025-01-01", "2025-12-31",
                                5.6, "10-K",
                            ),
                        ],
                    },
                },
            },
        },
    }

    result = process_financial_metric(
        company_facts,
        metric="diluted_eps",
        period="quarterly",
        limit=4,
    )

    assert result["observation_count"] == 3
    assert result["missing_period_ends"] == ["2025-12-31"]
    assert result["warnings"]


def test_alternative_capex_tag():
    company_facts = {
        "facts": {
            "us-gaap": {
                "PaymentsToAcquireProductiveAssets": {
                    "units": {
                        "USD": [
                            _observation(
                                "2025-01-01",
                                "2025-12-31",
                                500,
                                "10-K",
                            ),
                        ],
                    },
                },
            },
        },
    }

    result = process_financial_metric(
        company_facts,
        metric="capital_expenditures",
        limit=1,
    )

    assert result["observation_count"] == 1
    assert result["observations"][0]["val"] == 500
    assert (
        result["xbrl_tag"]
        == "PaymentsToAcquireProductiveAssets"
    )
    assert any(
        "Alternative XBRL concept" in warning
        for warning in result["warnings"]
    )


@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_limit(limit):
    with pytest.raises(ValueError, match="Limit must be positive"):
        filter_financial_observations([], limit=limit)


def test_invalid_reporting_period():
    with pytest.raises(ValueError, match="Unsupported reporting period"):
        filter_financial_observations([], period="monthly")

def test_revenue_falls_back_by_reporting_period():
    facts = {"facts": {"us-gaap": {
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [
            _observation("2022-01-01", "2022-12-31", 100, "10-K"),
        ]}},
        "SalesRevenueNet": {"units": {"USD": [
            _observation("2023-01-01", "2023-12-31", 120, "10-K"),
            _observation("2024-01-01", "2024-12-31", 150, "10-K"),
        ]}},
    }}}
    result = process_financial_metric(facts, metric="revenue", limit=3)
    assert [row["val"] for row in result["observations"]] == [100, 120, 150]
    assert len(result["xbrl_tags"]) == 2

    latest = process_financial_metric(
        facts, metric="revenue", period_end="2024-12-31", limit=1
    )
    assert latest["observations"][0]["val"] == 150

def _gross_profit_facts():
    revenue = {**_observation("2025-01-01", "2025-12-31", 402_836_000_000, "10-K"),
               "accn": "0000000000-26-000001"}
    cost = {**revenue, "val": 162_535_000_000}
    return {"facts": {"us-gaap": {
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [revenue]}},
        "CostOfRevenue": {"units": {"USD": [cost]}},
    }}}


def test_gross_profit_recovers_same_filing_cost_of_revenue():
    result = process_financial_metric(_gross_profit_facts(), "gross_profit")
    row = result["observations"][0]
    assert row["val"] == 240_301_000_000
    assert row["derived"] is True
    assert row["calculation"] == "revenue_minus_cost_of_revenue"
    assert row["sources"][1]["xbrl_tag"] == "CostOfRevenue"
    assert result["xbrl_tag"] is None
    assert any("same filing" in warning for warning in result["warnings"])


@pytest.mark.parametrize("change", [
    {"accn": "0000000000-26-000002"}, {"start": "2025-01-02"},
    {"filed": "2026-03-02"}, {"val": -1}, {"val": float("nan")},
])
def test_gross_profit_does_not_combine_incompatible_facts(change):
    facts = _gross_profit_facts()
    facts["facts"]["us-gaap"]["CostOfRevenue"]["units"]["USD"][0].update(change)
    assert not process_financial_metric(facts, "gross_profit")["observations"]


def test_gross_profit_prefers_reported_value():
    facts = _gross_profit_facts()
    concepts = facts["facts"]["us-gaap"]
    row = {**concepts["CostOfRevenue"]["units"]["USD"][0], "val": 123}
    concepts["GrossProfit"] = {"units": {"USD": [row]}}
    result = process_financial_metric(facts, "gross_profit")
    assert result["observations"][0]["val"] == 123
    assert result["xbrl_tag"] == "GrossProfit"


def test_gross_profit_refuses_conflicting_cost_facts():
    facts = _gross_profit_facts()
    concepts = facts["facts"]["us-gaap"]
    row = {**concepts["CostOfRevenue"]["units"]["USD"][0], "val": 1}
    concepts["CostOfGoodsAndServicesSold"] = {"units": {"USD": [row]}}
    assert not process_financial_metric(facts, "gross_profit")["observations"]


def test_gross_profit_refuses_conflicting_revenue_facts():
    facts = _gross_profit_facts()
    concepts = facts["facts"]["us-gaap"]
    row = {**concepts["CostOfRevenue"]["units"]["USD"][0], "val": 500_000_000_000}
    concepts["Revenues"] = {"units": {"USD": [row]}}
    assert not process_financial_metric(facts, "gross_profit")["observations"]
