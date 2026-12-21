"""Shared sidebar and research history."""

import streamlit as st
from adam.config import public_demo_enabled

from adam.ui.session import clear_history, delete_research, navigate, new_research, open_research, disconnect_public_session


def render_sidebar() -> None:
    """Render navigation, history, and research controls."""
    busy = st.session_state.get("research_action") is not None
    pending = bool(st.session_state.pending_research) or busy
    page = st.session_state.page
    with st.sidebar:
        with st.container(key="sidebar-shell", gap="small"):
            st.html(
                '<div class="adam-brand"><h1>A.D.A.M.</h1>'
                '<p>Agentic Data Analytics for Markets</p></div>'
            )
            st.divider()
            st.button("New Research", icon=":material/add:", key="new-research",
                      width="stretch", on_click=new_research, disabled=pending)
            for label, icon, target in (
                ("Research", "search", "research"),
                ("Analyses", "layers", "analyses"),
                ("Settings", "settings", "settings"),
            ):
                with st.container(key=f"nav-item-{target}" + ("-active" if page == target else "")):
                    st.button(label, icon=f":material/{icon}:", key=f"nav-{target}",
                              width="stretch", on_click=navigate, args=(target,),
                              disabled=busy or (pending and target != "research"))
            st.divider()
            with st.container(key="analysis-heading", gap=None):
                if st.session_state.history:
                    heading, actions = st.columns([3, 1], gap=None, vertical_alignment="center")
                    with heading:
                        st.caption("ANALYSIS HISTORY")
                    with actions:
                        with st.container(key="clear-history-control", gap=None):
                            with st.popover("Clear", width="stretch", disabled=pending):
                                st.write("Delete all saved analyses?")
                                st.caption("This action cannot be undone.")
                                st.button("Confirm", key="clear-history", on_click=clear_history,
                                          disabled=pending)
                else:
                    st.caption("ANALYSIS HISTORY")
                if public_demo_enabled():
                    st.caption("Session only · latest 5 analyses")
            for ticker, entry in reversed(list(st.session_state.history.items())):
                title, date = entry["title"], entry["date"]
                selected = ticker == st.session_state.active_research and page == "research"
                suffix = "-active" if selected else ""
                key = f"history-{ticker.replace('.', '-')}{suffix}"
                with st.container(key=key, gap=None):
                    label, menu = st.columns([5, 1], gap="small", vertical_alignment="center")
                    with label:
                        st.button(title, key=f"open-{ticker}", width="stretch",
                                  on_click=open_research, args=(ticker,), disabled=pending)
                        st.caption(date)
                    with menu:
                        st.button(
                            "✕",
                            key=f"delete-{ticker}",
                            help="Delete analysis",
                            width="stretch",
                            on_click=delete_research,
                            args=(ticker,),
                            disabled=pending,
                        )
            if not st.session_state.history:
                st.caption("No saved analyses.")
            with st.container(key="sidebar-footer", gap=None):
                st.divider()
                if public_demo_enabled():
                    st.button("Disconnect", icon=":material/logout:", width="stretch",
                              on_click=disconnect_public_session, key="disconnect-byok",
                              disabled=busy, help="Remove your API keys, preferences and analyses from this session.")
                st.caption("A.D.A.M. | Investment Research")
