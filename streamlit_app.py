"""Entry point for the ADAM Streamlit interface."""

from pathlib import Path
from base64 import b64encode
from hashlib import sha256
from hmac import compare_digest
import os

import streamlit as st

from adam.config import (
    DEFAULT_LLM_PROVIDER, QDRANT_URL, QDRANT_API_KEY,
    ProviderCredentials, public_demo_enabled, use_provider_credentials,
)
from adam.ui.session import public_request_slot

from adam.ui.chat import render_company_header, render_research_input, render_research_progress
from adam.ui.overview import render_overview
from adam.ui.session import (
    initialize_session, queue_approval, run_research, resume_research,
    successful_records, company_quote,
)
from adam.ui.sidebar import render_sidebar
from adam.ui.business_moat import render_business_moat
from adam.ui.financials import render_financials
from adam.ui.valuation import render_valuation
from adam.ui.risks import render_risks
from adam.ui.sources import render_sources
from adam.ui.pages import render_analyses, render_settings


ROOT_DIR = Path(__file__).resolve().parent

TABS = [
    ":material/dashboard: Overview",
    ":material/layers: Business & Moat",
    ":material/bar_chart: Financials",
    ":material/calculate: Valuation",
    ":material/warning: Risks",
    ":material/description: Sources",
]


def render_background(show_pattern: bool) -> None:
    """Apply or explicitly clear the pattern in the same Streamlit slot."""
    if not show_pattern:
        st.html('<style>[data-testid="stMain"] {background-image: none !important;}</style>')
        return
    background = ROOT_DIR / "assets" / "background.svg"
    encoded = b64encode(background.read_bytes()).decode("ascii")

    st.html(f"""
        <style>
            [data-testid="stMain"] {{
                background-image: url("data:image/svg+xml;base64,{encoded}");
                background-position: center;
                background-repeat: no-repeat;
                background-size: cover;
            }}
        </style>
    """)


def authorize_access() -> bool:
    """Preserve optional password protection in local mode."""
    password = os.getenv("ADAM_ACCESS_PASSWORD", "")
    if not password:
        return True

    if not 32 <= len(password) <= 256 or password != password.strip():
        st.session_state.pop("_adam_access_token", None)
        st.error("Private demo access is not configured. Contact the administrator.")
        return False

    # Store only a derived token in this browser session; rotating the password
    # invalidates previously authorized sessions. Never save the login in SQLite.
    token = sha256(password.encode("utf-8")).hexdigest()
    authorized = st.session_state.get("_adam_access_token", "")
    if isinstance(authorized, str) and compare_digest(token.encode(), authorized.encode()):
        return True
    st.session_state.pop("_adam_access_token", None)

    st.title("A.D.A.M.")
    st.caption("Private research demo")
    with st.form("adam-access", clear_on_submit=True):
        entered = st.text_input("Access password", type="password", max_chars=256)
        submitted = st.form_submit_button("Sign in", type="primary")

    if submitted:
        if compare_digest(entered.encode("utf-8"), password.encode("utf-8")):
            st.session_state["_adam_access_token"] = token
            st.rerun()
        else:
            st.error("Invalid access password.")
    return False


def authorize_public() -> ProviderCredentials | None:
    """Collect session-owned API keys; never accept operator-funded defaults."""
    # Do not activate a public service until the operator removes paid keys.
    unsafe_variables = (
        "OPENAI_API_KEY", "TWELVE_DATA_API_KEY", "OPENAI_ORG_ID",
        "OPENAI_PROJECT_ID", "OPENAI_ORGANIZATION", "LANGSMITH_GATEWAY_URL",
    )
    if (any(os.getenv(name, "").strip() for name in unsafe_variables)
            or not QDRANT_URL or not QDRANT_API_KEY
            or not os.getenv("SEC_EDGAR_USER_AGENT", "").strip()
            or DEFAULT_LLM_PROVIDER != "openai"
            or any(os.getenv(name, "").lower() == "true"
                   for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"))):
        st.error("Public demo is not configured. Contact the administrator.")
        return None

    credentials = st.session_state.get("_provider_credentials")
    if isinstance(credentials, ProviderCredentials):
        return credentials

    render_background(True)
    with st.container(key="public-login", width=540, gap="medium"):
        st.html(
            '<div class="adam-brand"><h1>A.D.A.M.</h1>'
            '<p>Agentic Data Analytics for Markets</p></div>'
        )
        with st.form("public-byok", clear_on_submit=True):
            st.html(
                '<div class="adam-login-heading"><h2>Connect your API keys</h2>'
                '<p>Use your own OpenAI and Twelve Data accounts. Research uses '
                'your provider quotas and may incur charges.</p></div>'
            )
            openai = render_api_key_field(
                "OpenAI API key", "https://platform.openai.com/api-keys", "openai-key-field"
            )
            twelve = render_api_key_field(
                "Twelve Data API key",
                "https://twelvedata.com/account/api-keys",
                "twelve-data-key-field",
            )
            submitted = st.form_submit_button("Connect", type="primary", width="stretch")
            st.caption(
                ":material/lock: Your keys are sent to this server and used for provider "
                "requests during this session. They are not saved to A.D.A.M.'s research "
                "database. Use dedicated keys and revoke them after testing if needed."
            )
        if submitted:
            try:
                st.session_state["_provider_credentials"] = ProviderCredentials(
                    openai.strip(), twelve.strip()
                )
            except ValueError:
                st.error("Enter both API keys without spaces.")
            else:
                st.rerun()
    return None


def render_api_key_field(label: str, url: str, key: str) -> str:
    """Render a masked API input with its provider's key creation link."""
    with st.container(key=key, gap=None):
        st.html(
            f'<div class="adam-api-key-label"><span>{label}</span>'
            f'<a href="{url}" target="_blank" rel="noopener noreferrer">'
            'Get an API key &#8599;</a></div>'
        )
        return st.text_input(
            label,
            type="password",
            max_chars=512,
            placeholder=f"Enter your {label}",
            label_visibility="collapsed",
        )


def main() -> None:
    """Start the research interface."""
    st.set_page_config(
        page_title="A.D.A.M. | Investment Research",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.html(ROOT_DIR / "assets" / "styles.css")
    if public_demo_enabled():
        from langsmith import tracing_context

        credentials = authorize_public()
        if credentials is None:
            return
        with public_request_slot() as acquired:
            if not acquired:
                st.info("ADAM is processing another request. Try again shortly.")
                st.button("Retry")
                return
            with tracing_context(enabled=False), use_provider_credentials(credentials):
                render_workspace()
    elif authorize_access():
        render_workspace()


def render_workspace() -> None:
    initialize_session()
    render_sidebar()

    page = st.session_state.page
    action = st.session_state.research_action
    preferences = st.session_state.preferences
    render_background(
        page == "research" and preferences.background_pattern and (
            action is not None
            or st.session_state.active_research is None
            or st.session_state.pending_research is not None
        )
    )
    if action is not None:
        kind, value = action
        planning = kind == "plan"
        try:
            update = render_research_progress(planning)
            update(0, 1, "Initializing research agents" if planning else "Starting research")
            if planning:
                run_research(value, progress=update)
            else:
                pending = st.session_state.pending_research
                if pending and pending["id"] == value:
                    resume_research(True, progress=update)
        except Exception as error:
            operation = "start" if planning else "complete"
            st.session_state["research_error"] = (
                f"Research could not {operation} ({type(error).__name__})."
            )
        finally:
            st.session_state.research_action = None
        st.rerun()

    if error := st.session_state.pop("research_error", None):
        st.error(error)

    if page == "analyses":
        render_analyses()
        return
    if page == "settings":
        render_settings()
        return

    pending = st.session_state.pending_research
    entry = st.session_state.history.get(st.session_state.active_research)
    if not pending and not entry:
        with st.container(key="research-start", gap="medium"):
            st.html(
                '<div class="adam-research-heading"><h1>New Research</h1>'
                '<p>Enter a company ticker or research question.</p></div>'
            )
            render_research_input(centered=True)
        return

    render_research_input()
    if pending:
        st.subheader("Research Plan")
        st.write(pending["query"])
        plan = pending.get("plan")
        if isinstance(plan, dict):
            for number, task in enumerate(plan.get("tasks", []), 1):
                agent = str(task.get("agent", "")).replace("_", " ").title()
                with st.container(border=True, key=f"research-task-{number}"):
                    st.markdown(f"**{number}. {agent} Agent**")
                    st.write(task.get("question", ""))
        else:
            st.write(plan)
        approve, cancel, _ = st.columns([1.2, 1.2, 5])
        approve.button("Approve & Run", type="primary", width="stretch", on_click=queue_approval)
        rejected = cancel.button("Cancel Research", width="stretch")
        if rejected:
            try:
                resume_research(False)
            except Exception as error:
                st.error(f"Research could not complete ({type(error).__name__}).")
            else:
                st.rerun()
        return

    result = entry["result"]
    display_quote = render_company_header(result)
    if not company_quote(result):
        messages = result.get("messages", [])
        answer = getattr(messages[-1], "content", "") if messages else ""
        if isinstance(answer, str) and answer:
            st.markdown(answer)
            st.download_button("Export report", answer, file_name="research.md",
                               mime="text/markdown", icon=":material/download:")
        else:
            st.info("No research response was recorded.")
        return
    if any(
        record.get("tool") == "value_company"
        and record["data"].get("intrinsic_value_per_share") is not None
        and not record["data"].get("share_listing_checked")
        for record in successful_records(result)
    ):
        st.warning(
            "This saved report predates share-basis validation. "
            "Re-run the research before relying on its valuation."
        )
    tabs = st.tabs(TABS)
    with tabs[0]:
        render_overview(result)

    with tabs[1]:
        render_business_moat(result)

    with tabs[2]:
        render_financials(result)
    with tabs[3]:
        render_valuation(result)
    with tabs[4]:
        render_risks(result)
    with tabs[5]:
        render_sources(result, display_quote=display_quote)


if __name__ == "__main__":
    main()
