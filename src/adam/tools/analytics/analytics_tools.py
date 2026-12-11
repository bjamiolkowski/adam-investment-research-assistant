"""Public LangChain tools for deterministic financial analysis."""

from langchain_core.tools import tool

from adam.tools.analytics import (
    earnings_quality,
    financial_strength,
    long_term_growth,
    owner_earnings,
    profitability,
    valuation,
)

analyze_profitability = tool(profitability.analyze_profitability)
analyze_earnings_quality = tool(earnings_quality.analyze_earnings_quality)
estimate_owner_earnings = tool(owner_earnings.estimate_owner_earnings)
analyze_financial_strength = tool(financial_strength.analyze_financial_strength)
analyze_long_term_growth = tool(long_term_growth.analyze_long_term_growth)
calculate_intrinsic_value = tool(valuation.calculate_intrinsic_value)
value_company = tool(valuation.value_company)

ANALYTICS_TOOLS = [
    analyze_profitability,
    analyze_earnings_quality,
    estimate_owner_earnings,
    analyze_financial_strength,
    analyze_long_term_growth,
    calculate_intrinsic_value,
    value_company,
]
