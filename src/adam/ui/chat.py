"""Research input and company header."""

from base64 import b64encode
from html import escape
from inspect import signature
from uuid import uuid4
from urllib.parse import urlparse
from datetime import datetime
from time import monotonic
import math
import logging

import httpx
import streamlit as st

from adam.config import TWELVE_DATA_BASE_URL, TWELVE_DATA_TIMEOUT, provider_api_key, public_demo_enabled
from adam.ui.session import company_quote, queue_research, session_cache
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
                st.text_input(
                    "Research question",
                    key="research-question",
                    placeholder="Ask A.D.A.M. a research question...",
                    label_visibility="collapsed",
                    disabled=pending,
                    max_chars=1000 if public_demo_enabled() else None,
                )

            with submit_col:
                st.form_submit_button(
                    "Research",
                    type="primary",
                    disabled=pending,
                    width="stretch",
                    on_click=queue_research,
                )


def _render_progress_frame(document: str) -> None:
    """Render directly in the workspace, without a separate iframe background."""
    if "unsafe_allow_javascript" in signature(st.html).parameters:
        st.html(document, unsafe_allow_javascript=True)
    else:
        st.html(document)


def render_research_progress(planning: bool):
    """Return a progress renderer that updates a session-local placeholder."""
    title = "Preparing research plan" if planning else "Conducting research"
    started = monotonic()
    previous = 0

    with st.container(key="research-loading"):
        slot = st.empty()

    def update(completed: int, total: int, stage: str) -> None:
        nonlocal previous
        percent = min(100, max(0, round(completed / total * 100)))
        elapsed = max(0, round((monotonic() - started) * 1000))
        clock_id = f"adam-elapsed-{uuid4().hex}"

        # Encode the ring as an image because st.html sanitizes inline SVG.
        # The image has no rectangular background; its original gold arc is retained.
        ring = f"""
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 236 236">
            <style>
                .progress {{ animation: fill-ring .45s ease-out both; }}
                @keyframes fill-ring {{
                    from {{ stroke-dasharray: {previous} 100; }}
                    to {{ stroke-dasharray: {percent} 100; }}
                }}
                @media (prefers-reduced-motion: reduce) {{
                    .progress {{ animation: none; }}
                }}
            </style>
            <circle cx="118" cy="118" r="110" fill="#080e16"
                stroke="#293540" stroke-width="16"/>
            <circle class="progress" cx="118" cy="118" r="110" pathLength="100"
                fill="none" stroke="#d8c477" stroke-width="16" stroke-linecap="round"
                stroke-dasharray="{percent} 100" transform="rotate(-90 118 118)"
                visibility="{'hidden' if percent == 0 else 'visible'}"/>
        </svg>
        """
        encoded_ring = b64encode(ring.encode("utf-8")).decode("ascii")
        seconds = elapsed // 1000
        # The script uses only generated ids and numeric values; status text is escaped.
        # Older Streamlit versions safely retain the server-rendered elapsed time.
        document = f"""
        <div class="adam-loading-view">
            <div class="adam-loading-ring" role="progressbar"
                 aria-label="Completed research stages" aria-valuemin="0"
                 aria-valuemax="100" aria-valuenow="{percent}">
                <img src="data:image/svg+xml;base64,{encoded_ring}" alt="">
                <span class="adam-loading-number" aria-hidden="true">{percent}%</span>
            </div>
            <h1>{title}</h1>
            <p class="adam-loading-stage" role="status">{escape(stage)}</p>
            <p class="adam-loading-elapsed">Elapsed time:
                <span id="{clock_id}">{seconds // 60:02d}:{seconds % 60:02d}</span>
            </p>
        </div>
        <script>
            (() => {{
                const display = document.getElementById("{clock_id}");
                if (!display) return;
                const offset = {elapsed};
                const start = performance.now();
                function tick() {{
                    const seconds = Math.floor((offset + performance.now() - start) / 1000);
                    display.textContent = String(Math.floor(seconds / 60)).padStart(2, "0")
                        + ":" + String(seconds % 60).padStart(2, "0");
                }}
                tick();
                if ({percent} < 100) {{
                    const timer = setInterval(() => {{
                        if (!display.isConnected) {{
                            clearInterval(timer);
                            return;
                        }}
                        tick();
                    }}, 250);
                }}
            }})();
        </script>
        """
        with slot.container():
            _render_progress_frame(document)
        previous = percent

    return update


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
