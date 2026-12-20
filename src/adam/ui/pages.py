"""Saved analyses browser and persistent application settings."""

import os
from html import escape

import streamlit as st

from adam.config import DEFAULT_LLM_PROVIDER, LLM_MODEL, DEFAULT_EMBEDDING_MODEL, public_demo_enabled, provider_api_key
from adam.ui.preferences import Preferences, ValuationDefaults, save_preferences
from adam.ui.session import company_quote, delete_research, new_research, open_research


def render_analyses() -> None:
    """Search, open, export and delete completed reports."""
    heading, action = st.columns([5, 1], vertical_alignment="center")
    heading.header("Analyses")
    action.button("New Research", icon=":material/add:", type="primary",
                  width="stretch", on_click=new_research, key="analyses-new")
    history = st.session_state.history
    search, sort = st.columns([3, 1])
    query = search.text_input("Search saved analyses", placeholder="Search company, ticker or question...")
    ordering = sort.selectbox("Sort by", ["Newest first", "Oldest first", "Company name"])
    entries = [(thread_id, entry) for thread_id, entry in history.items()
               if query.casefold().strip() in (str(entry.get("title", "")) + " "
                                               + str(entry.get("query", ""))).casefold()]
    if ordering == "Company name":
        entries.sort(key=lambda item: item[1]["title"].casefold())
    else:
        entries.sort(key=lambda item: item[1].get("timestamp", ""), reverse=ordering == "Newest first")
    st.caption(f"{len(entries)} of {len(history)} saved analyses")
    if not entries:
        st.info("No matching analyses." if history else "Your completed research will appear here.")
        return
    for thread_id, entry in entries:
        result = entry["result"]
        identity = company_quote(result)
        symbol = identity.get("symbol") or "Research"
        messages = result.get("messages", [])
        answer = getattr(messages[-1], "content", "") if messages else ""
        with st.container(border=True, key=f"analysis-row-{thread_id}"):
            info, actions = st.columns([3, 2], vertical_alignment="center")
            with info:
                st.html(f'<div class="adam-analysis-title">{escape(entry["title"])}</div>'
                        f'<div class="adam-analysis-date">{escape(entry["date"])}</div>'
                        f'<div class="adam-analysis-query">{escape(entry["query"])}</div>')
            with actions:
                a, b, c = st.columns(3)
                a.button("Open", icon=":material/open_in_new:", type="primary",
                         key=f"library-open-{thread_id}", width="stretch",
                         on_click=open_research, args=(thread_id,))
                b.download_button("Export", data=answer if isinstance(answer, str) else "",
                                  file_name=f"{symbol}-research.md", mime="text/markdown",
                                  icon=":material/download:", key=f"library-export-{thread_id}",
                                  width="stretch", disabled=not isinstance(answer, str) or not answer)
                with c.popover("Delete", icon=":material/delete:", width="stretch"):
                    st.write("Permanently delete this saved analysis?")
                    st.button("Confirm deletion", key=f"library-delete-{thread_id}",
                              on_click=delete_research, args=(thread_id,), width="stretch")


def _save(settings: Preferences) -> None:
    try:
        if not public_demo_enabled():
            save_preferences(settings)
    except OSError:
        st.error("Could not save preferences to local storage.")
    else:
        st.session_state.preferences = settings
        st.success("Preferences saved. New research uses these settings.")


def render_settings() -> None:
    """Configure future valuation scenarios and display preferences."""
    st.header("Settings")
    st.caption("Preferences apply to this session only." if public_demo_enabled() else "Preferences are stored locally. Saved research results are not changed.")
    settings = st.session_state.preferences
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            st.subheader("Valuation defaults")
            st.caption("Illustrative DCF scenarios for unrestricted single-company research. "
                       "Each plan shows the assumptions before approval; explicit user assumptions take precedence.")
            with st.form("valuation-settings"):
                enabled = st.toggle("Include illustrative DCF in full analyses", value=settings.valuation.enabled)
                automatic = st.toggle("Estimate initial growth from company history", value=settings.valuation.automatic_growth)
                st.caption("Automatic Base growth: the lower comparable adjusted operating cash and revenue CAGR, capped at 25% (floor −10%); terminal growth if operating history is unavailable. Bear/Bull vary initial growth by five percentage points around Base (narrowed near −100%). The historical cap applies only to Base. Cash conversion, investment and surplus liquid assets require comparable evidence. Manual growth sets the Base case.")
                growth = st.number_input("Manual initial operating cash growth (%)", min_value=-99.0, max_value=200.0,
                                         value=settings.valuation.growth_rate * 100, step=0.5)
                discount = st.number_input("Cost of equity (%)", min_value=0.1, max_value=100.0,
                                           value=settings.valuation.discount_rate * 100, step=0.5)
                terminal = st.number_input("Terminal growth (%)", min_value=-99.0, max_value=100.0,
                                           value=settings.valuation.terminal_growth_rate * 100, step=0.5)
                years = st.number_input("Forecast years", min_value=1, max_value=50,
                                        value=settings.valuation.years, step=1)
                if st.form_submit_button("Save valuation settings", type="primary", width="stretch"):
                    try:
                        valuation = ValuationDefaults(enabled=enabled, automatic_growth=automatic, growth_rate=growth/100,
                                                      discount_rate=discount/100,
                                                      terminal_growth_rate=terminal/100, years=years)
                    except ValueError:
                        st.error("Cost of equity must exceed terminal growth.")
                    else:
                        _save(st.session_state.preferences.model_copy(update={"valuation": valuation}))
    with right:
        with st.container(border=True):
            st.subheader("Display")
            with st.form("display-settings"):
                refresh = st.toggle("Refresh header market quote", value=settings.refresh_quote)
                pattern = st.toggle("Research background pattern", value=settings.background_pattern)
                st.caption("Refreshing the header does not change the market price used in a saved DCF.")
                if st.form_submit_button("Save display settings", type="primary", width="stretch"):
                    _save(st.session_state.preferences.model_copy(update={
                        "refresh_quote": refresh, "background_pattern": pattern}))
        with st.container(border=True):
            st.subheader("Connections")
            st.write(f"Model: **{LLM_MODEL}** ({DEFAULT_LLM_PROVIDER})")
            st.caption(f"Embeddings: {DEFAULT_EMBEDDING_MODEL}")
            for label, key in (("OpenAI", "OPENAI_API_KEY"), ("Twelve Data", "TWELVE_DATA_API_KEY"),
                               ("SEC EDGAR", "SEC_EDGAR_USER_AGENT")):
                value = provider_api_key(key) if key != "SEC_EDGAR_USER_AGENT" else os.getenv(key)
                state = "Configured" if (value or "").strip() else "Not configured"
                st.write(f"**{label}** · {state}")
            st.caption("Disconnect to replace your session API keys." if public_demo_enabled() else
                       "Configuration presence only; credentials are not displayed or tested. "
                       "Edit the local .env file and restart ADAM to change connections.")
