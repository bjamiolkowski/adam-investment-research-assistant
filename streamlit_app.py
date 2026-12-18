"""Entry point for the ADAM Streamlit interface."""

from pathlib import Path
from base64 import b64encode

import streamlit as st

from adam.ui.chat import render_company_header, render_research_input
from adam.ui.overview import render_overview
from adam.ui.session import initialize_session, resume_research
from adam.ui.sidebar import render_sidebar


ROOT_DIR = Path(__file__).resolve().parent

TABS = [
    ":material/dashboard: Overview",
    ":material/layers: Business & Moat",
    ":material/bar_chart: Financials",
    ":material/calculate: Valuation",
    ":material/warning: Risks",
    ":material/description: Sources",
]


def render_background() -> None:
    """Apply the background pattern to the initial research screen."""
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


def main() -> None:
    """Start the research interface."""
    st.set_page_config(
        page_title="A.D.A.M. | Investment Research",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.html(ROOT_DIR / "assets" / "styles.css")

    initialize_session()
    render_sidebar()

    if (
        st.session_state.active_research is None
        or st.session_state.pending_research is not None
    ):
        render_background()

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
    render_company_header(result)
    tabs = st.tabs(TABS)
    with tabs[0]:
        render_overview(result)
    for tab in tabs[1:]:
        with tab:
            st.caption("This view is not yet connected.")


if __name__ == "__main__":
    main()
