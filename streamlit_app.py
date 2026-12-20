"""Entry point for the ADAM Streamlit interface."""

from pathlib import Path
from base64 import b64encode
from hashlib import sha256
from hmac import compare_digest
import os

import streamlit as st

from adam.ui.chat import render_company_header, render_research_input
from adam.ui.overview import render_overview
from adam.ui.session import initialize_session, resume_research, successful_records, company_quote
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
    """Require a private demo password on Render before accessing research."""
    password = os.getenv("ADAM_ACCESS_PASSWORD", "")
    on_render = os.getenv("RENDER", "").lower() == "true"

    if not on_render and not password:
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


def main() -> None:
    """Start the research interface."""
    st.set_page_config(
        page_title="A.D.A.M. | Investment Research",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.html(ROOT_DIR / "assets" / "styles.css")
    if not authorize_access():
        return

    initialize_session()
    render_sidebar()

    page = st.session_state.page
    preferences = st.session_state.preferences
    render_background(
        page == "research" and preferences.background_pattern and (
            st.session_state.active_research is None
            or st.session_state.pending_research is not None
        )
    )
    if page == "analyses":
        render_analyses()
        return
    if page == "settings":
        render_settings()
        return

    render_research_input()

    pending = st.session_state.pending_research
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
        accepted = approve.button("Approve & Run", type="primary", width="stretch")
        rejected = cancel.button("Cancel Research", width="stretch")
        if accepted or rejected:
            try:
                with st.spinner("Conducting research..." if accepted else "Cancelling..."):
                    resume_research(accepted)
            except Exception as error:
                st.error(f"Research could not complete ({type(error).__name__}).")
            else:
                st.rerun()
        return

    entry = st.session_state.history.get(st.session_state.active_research)
    if not entry:
        st.header("New Research")
        st.write("Enter a company ticker or research question.")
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
