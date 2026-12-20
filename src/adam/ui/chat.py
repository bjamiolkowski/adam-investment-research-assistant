"""Research input and company header."""

from html import escape
from urllib.parse import urlparse
from datetime import datetime
import math
import logging

import httpx
import streamlit as st

from adam.config import TWELVE_DATA_BASE_URL, TWELVE_DATA_TIMEOUT, provider_api_key, public_demo_enabled
from adam.ui.session import company_quote, run_research, session_cache
from adam.tools.market_data.market_data_tools import get_market_quote


logger = logging.getLogger(__name__)


@session_cache(ttl=3600, show_spinner=False)
def _logo_url(symbol: str, exchange: str | None) -> str | None:
    """Retrieve a company logo URL from Twelve Data."""
    key = provider_api_key("TWELVE_DATA_API_KEY")
    if not key:
        return None
    params = {"symbol": symbol}
    if exchange:
        params["exchange"] = exchange
    try:
        response = httpx.get(
            f"{TWELVE_DATA_BASE_URL.rstrip('/')}/logo",
            params=params, headers={"Authorization": f"apikey {key}"},
            timeout=TWELVE_DATA_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()
        url = data.get("url") if isinstance(data, dict) else None
        if not isinstance(url, str):
            return None
        parsed = urlparse(url)
        if parsed.scheme == "https" and parsed.hostname and not parsed.username and key not in url:
            return url
    except (httpx.HTTPError, ValueError):
        return None
    return None


def render_research_input(*, centered: bool = False) -> None:
    """Render the research form in the workspace or start screen."""
    pending = bool(st.session_state.pending_research)

    with st.container(key="research-input"):
        with st.form("research-question-form", border=False):
            question_col, submit_col = st.columns([4.5, 1] if centered else [6, 1], gap="small")

            with question_col:
                query = st.text_input(
                    "Research question",
                    placeholder="Ask A.D.A.M. a research question...",
                    label_visibility="collapsed",
                    disabled=pending,
                    max_chars=1000 if public_demo_enabled() else None,
                )

            with submit_col:
                submitted = st.form_submit_button(
                    "Research",
                    type="primary",
                    disabled=pending,
                    width="stretch",
                )

    if submitted and query.strip() and not pending:
        try:
            with st.spinner("Preparing research plan..."):
                run_research(query.strip())
        except Exception as error:
            st.error(f"Research could not start ({type(error).__name__}).")
        else:
            st.rerun()


def _number(value, pattern: str) -> str:
    try:
        number = float(value)
        return format(number, pattern) if math.isfinite(number) else "N/A"
    except (ValueError, TypeError):
        return "N/A"


@session_cache(ttl=300, show_spinner=False)
def _market_quote(symbol: str, exchange: str | None = None) -> dict:
    """Retrieve and cache the latest available market quote."""
    try:
        quote = get_market_quote.invoke({
            "symbol": symbol,
            "exchange": exchange,
        })

        if isinstance(quote, dict) and quote.get("status") != "error":
            returned = str(quote.get("symbol") or symbol).upper().replace(".", "-")
            if returned == symbol.upper().replace(".", "-") and _number(quote.get("close"), ",.2f") != "N/A":
                return quote

    except Exception as exc:
        logger.warning("Market quote unavailable (%s).", type(exc).__name__)

    return {}
    

def render_company_header(result: dict) -> dict:
    """Render the company identity, market quote, and research actions."""
    identity = company_quote(result)

    if not identity:
        st.header("Investment Research")
        return {}

    symbol = str(identity["symbol"])

    quote = identity
    display_quote = {}
    if st.session_state.preferences.refresh_quote:
        market_quote = _market_quote(symbol, identity.get("exchange"))
        if market_quote:
            quote = {**identity, **market_quote, "price_source": "quote"}
            display_quote = {"symbol": symbol, "datetime": market_quote.get("datetime")}

    name = str(quote.get("name") or symbol)
    exchange = quote.get("exchange")
    currency = str(quote.get("currency") or "")

    logo = _logo_url(symbol, exchange)
    logo_html = (
        f'<img alt="{escape(symbol)}" src="{escape(logo)}"/>'
        if logo else escape(symbol)
    )

    meta = " · ".join(
        str(value)
        for value in (
            quote.get("company_name") or name,
            quote.get("industry"),
            exchange,
        )
        if value
    )

    number = _number(quote.get("close"), ",.2f")

    if number == "N/A":
        price = "N/A"
    elif currency == "USD":
        price = f"${number}"
    else:
        price = f"{currency} {number}".strip()

    change = _number(quote.get("percent_change"), "+.2f")
    absolute_change = _number(quote.get("change"), "+.2f")

    color = (
        "adam-negative"
        if change.startswith("-")
        else "adam-positive"
    )

    change_label = f"{change}%"

    if absolute_change != "N/A":
        change_label += f" ({absolute_change})"

    change_html = (
        f'<span class="{color}">{escape(change_label)}</span>'
        if change != "N/A" else ""
    )

    price_date = quote.get("datetime")

    if price_date:
        try:
            price_date = datetime.fromisoformat(
                str(price_date)
            ).strftime("%b %d, %Y")
        except ValueError:
            pass

    if quote.get("price_source") == "dcf":
        date_label = (
            f"Price used in DCF · "
            f"{price_date or 'date unavailable'}"
        )
    else:
        date_label = (
            f"As of {price_date}"
            if price_date else "Quote not recorded"
        )

    header = """
    <div class="adam-company-header">
        <div class="adam-ticker">__LOGO__</div>
        <div class="adam-company">
            <div class="adam-company-name">
                __NAME__
            </div>
            <div class="adam-company-meta">
                __META__
            </div>
            <div class="adam-quote">
                <strong>__PRICE__</strong>
                __CHANGE__
                <time>__DATE__</time>
            </div>
        </div>
    </div>
    """

    for marker, value in {
        "__LOGO__": logo_html,
        "__NAME__": escape(
            f"{name} ({symbol})" if name != symbol else symbol
        ),
        "__META__": escape(meta),
        "__PRICE__": escape(price),
        "__CHANGE__": change_html,
        "__DATE__": escape(date_label),
    }.items():
        header = header.replace(marker, value)

    company, actions = st.columns([3.5, 1], gap="small")

    with company:
        st.html(header)

    with actions:
        plan_col, export_col = st.columns(2, gap="small")

        with plan_col:
            with st.popover(
                "Plan",
                icon=":material/list:",
                width="stretch",
            ):
                plan = result.get("plan")

                if hasattr(plan, "model_dump"):
                    plan = plan.model_dump()

                if isinstance(plan, dict):
                    for task in plan.get("tasks", []):
                        agent = str(task.get("agent", ""))
                        st.markdown(
                            f"**{agent.replace('_', ' ').title()}**"
                        )
                        st.write(task.get("question", ""))
                else:
                    st.write(plan or "No recorded plan.")

        with export_col:
            messages = result.get("messages", [])
            answer = messages[-1].content if messages else ""

            st.download_button(
                "Export",
                data=answer if isinstance(answer, str) else "",
                file_name=f"{symbol}-research.md",
                mime="text/markdown",
                icon=":material/download:",
                width="stretch",
                disabled=not isinstance(answer, str) or not answer,
            )
    return display_quote
