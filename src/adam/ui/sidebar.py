"""Shared sidebar and research history."""

import streamlit as st

from adam.ui.session import clear_history, delete_research, new_research, open_research


def render_sidebar() -> None:
    """Render navigation, history, and research controls."""
    with st.sidebar:
        with st.container(key="sidebar-shell", gap="small"):
            st.html(
                '<div class="adam-brand"><h1>A.D.A.M.</h1>'
                '<p>Agentic Data Analytics for Markets</p></div>'
            )
            st.divider()
            st.button("New Research", icon=":material/add:", key="new-research",
                      width="stretch", on_click=new_research)
            st.button("Research", icon=":material/search:", key="nav-research",
                      width="stretch", on_click=new_research)
            st.button("Analyses", icon=":material/layers:", key="nav-analyses",
                      width="stretch", disabled=True)
            st.button("Settings", icon=":material/settings:", key="nav-settings",
                      width="stretch", disabled=True)
            st.divider()
            st.caption("ANALYSIS HISTORY")
            for ticker, entry in reversed(list(st.session_state.history.items())):
                title, date = entry["title"], entry["date"]
                selected = ticker == st.session_state.active_research
                suffix = "-active" if selected else ""
                key = f"history-{ticker.replace('.', '-')}{suffix}"
                with st.container(key=key, gap=None):
                    label, menu = st.columns([5, 1], gap="small", vertical_alignment="center")
                    with label:
                        st.button(title, key=f"open-{ticker}", width="stretch",
                                  on_click=open_research, args=(ticker,))
                        st.caption(date)
                    with menu:
                        st.button(
                            "✕",
                            key=f"delete-{ticker}",
                            help="Delete analysis",
                            width="stretch",
                            on_click=delete_research,
                            args=(ticker,),
                        )
            if not st.session_state.history:
                st.caption("No saved analyses.")
            with st.container(key="sidebar-footer", gap=None):
                st.divider()
                with st.popover("Clear History", icon=":material/delete:", width="stretch"):
                    st.write("Delete all saved analyses?")
                    st.caption("This action cannot be undone.")
                    st.button("Confirm", key="clear-history", on_click=clear_history,
                              disabled=not st.session_state.history)
                st.caption("A.D.A.M. | Investment Research")
