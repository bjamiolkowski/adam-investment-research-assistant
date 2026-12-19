"""Standard full-company dashboard task policy."""

import re


def dashboard_ticker(classified_ticker, query):
    """Use the supervisor's ticker; recognize exact uppercase ticker requests."""
    ticker = (classified_ticker or "").strip().upper()
    if not ticker:
        # Only a plain ticker or an exact "Analyze TICKER" request, never a
        # multi-company, constrained or more detailed question.
        match = re.fullmatch(r"(?:(?i:analy[sz]e)\s+)?\$?([A-Z][A-Z0-9.\-]{0,11})", query.strip())
        ticker = match.group(1).rstrip(".") if match else ""
        if len(ticker) > 5 and not any(separator in ticker for separator in ".-"):
            ticker = ""
    return ticker if re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,11}", ticker) else ""


def dashboard_tasks(ticker, defaults):
    """Build the tasks after the supervisor establishes comprehensive scope."""
    tasks = [
        dict(agent="structured_data", question=(
            f"Retrieve and record the latest available market quote for {ticker} "
            "using get_market_quote. Preserve currency, exchange and observation date."
        )),
        dict(agent="unstructured_data", question=(
            f"Research {ticker}'s business model, competitive advantages, competitive "
            "position and growth drivers from its latest annual filing."
        )),
        dict(agent="unstructured_data", question=(
            f"Retrieve {ticker}'s latest annual revenue breakdown by reportable segment "
            "with external revenue, consolidated total, units, period and filing source. "
            "Use a dedicated segment table retrieval."
        )),
        dict(agent="unstructured_data", question=(
            f"Research material risks and explicitly disclosed mitigating measures for {ticker}. "
            "Use focused searches of the latest 10-K risk factors and relevant latest 10-Q updates "
            "if available. Cover competitive, financial, regulatory/geopolitical and operational "
            "risks only where supported. Provide a Risk Overview, distinct bulleted risks grouped "
            "by category, and Mitigating Factors with source URLs. Do not invent ratings or mitigations."
        )),
        dict(agent="analytics", question=(
            f"Analyze {ticker} for the latest five completed annual fiscal periods. "
            "Call analyze_profitability, analyze_earnings_quality and analyze_financial_strength "
            "with limit=5 (annual observations). Preserve observations, fiscal dates, units and limitations."
        )),
    ]
    if defaults and defaults.get("enabled"):
        growth, discount, terminal, years = (
            defaults["growth_rate"], defaults["discount_rate"],
            defaults["terminal_growth_rate"], defaults["years"],
        )
        automatic = defaults.get("automatic_growth", False)
        growth_arg = "None" if automatic else f"{growth:g}"
        growth_description = (
            "Use the tool's automatic historical growth rule (the lower comparable adjusted operating cash/revenue CAGR, bounded -10% to 25%; terminal growth if operating history is unavailable). "
            if automatic else "Use the explicit Base initial operating cash growth rate. "
        )
        tasks.append(dict(agent="analytics", question=(
            f"Calculate an owner-earnings-inspired equity DCF for {ticker} using value_company with "
            f"ticker={ticker}, growth_rate={growth_arg}, discount_rate={discount:g}, "
            f"terminal_growth_rate={terminal:g}, years={years}. " +
            growth_description +
            "Report Bear, Base and Bull, including assumptions, cash conversion, and separate liquid asset adjustment if supported. Explain margins of safety only for operating-company scenarios; label financial-sector results as illustrative proxies. The scenarios are conditional, not forecasts. "
            "Use exactly these Base assumptions and the tool's deterministic sensitivity cases; do not substitute other rates or bypass share-basis "
            "validation. Report unavailable inputs and the reason if valuation cannot be completed."
        )))
    return tasks
