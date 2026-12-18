"""Research execution and session state."""

from datetime import datetime
from uuid import uuid4

import streamlit as st
from langgraph.types import Command
from langchain_core.messages import HumanMessage

from adam.llm import create_chat_model
from adam.ui.preferences import Preferences, load_preferences
from adam.workflows.memory import load_completed_research, open_memory
from adam.workflows.research_workflow import create_research_workflow


def initialize_session() -> None:
    """Initialize session state and restore saved research history."""
    st.session_state.setdefault("active_research", None)
    st.session_state.setdefault("pending_research", None)
    st.session_state.setdefault("page", "research")
    if "preferences" not in st.session_state:
        try:
            st.session_state.preferences = load_preferences()
        except (OSError, ValueError):
            st.session_state.preferences = Preferences()
            st.warning("Local preferences could not be read. Using defaults.")

    if "history" not in st.session_state:
        st.session_state.history = {}

        for entry in load_completed_research():
            result = entry["result"]

            query = next(
                (
                    message.content
                    for message in result.get("messages", [])
                    if isinstance(message, HumanMessage)
                    and isinstance(message.content, str)
                ),
                "Investment Research",
            )

            date = datetime.fromisoformat(
                entry["timestamp"]
            ).astimezone().strftime("%b %d, %Y, %H:%M")

            st.session_state.history[entry["thread_id"]] = {
                "query": query,
                "title": query,
                "date": date,
                "timestamp": entry["timestamp"],
                "result": result,
            }

    for entry in st.session_state.history.values():
        identity = company_quote(entry.get("result", {}))

        if identity:
            symbol = identity["symbol"]
            name = identity.get("name") or symbol
            entry["title"] = (
                f"{name} ({symbol})"
                if name != symbol else symbol
            )


def navigate(page: str) -> None:
    if page in {"research", "analyses", "settings"}:
        st.session_state.page = page


def new_research() -> None:
    st.session_state.active_research = None
    navigate("research")


def open_research(thread_id: str) -> None:
    st.session_state.active_research = thread_id
    navigate("research")


def successful_records(result: dict) -> list[dict]:
    return [
        record for record in result.get("tool_records", [])
        if record.get("status") == "success"
        and isinstance(record.get("data"), dict)
        and record["data"].get("status") != "error"
    ]


def company_quote(result: dict) -> dict:
    """Identify a single company and use the recorded quote, if available."""
    records = [record for record in successful_records(result)
               if record.get("tool") != "get_exchange_rate"]
    symbols = {
        str(value).strip().upper().replace(".", "-")
        for record in records
        for value in (record["data"].get("symbol"), record["data"].get("ticker"))
        if value
    }
    if len(symbols) != 1:
        return {}

    symbol = next(iter(symbols))
    company_records = [
        record for record in records
        if str(record["data"].get("symbol") or record["data"].get("ticker") or "")
        .strip().upper().replace(".", "-") == symbol
    ]
    quotes = [
        record["data"] for record in company_records
        if record.get("tool") == "get_market_quote"
        and record["data"].get("symbol")
    ]
    if quotes:
        quote = max(quotes, key=lambda row: (
            str(row.get("datetime") or ""),
            str(row.get("last_quote_at") or ""),
        ))
        return {**quote, "price_source": "quote"}

    name = next((
        record["data"]["company_name"] for record in company_records
        if record["data"].get("company_name")
    ), symbol)
    identity = {"symbol": symbol, "name": name}
    valuations = [
        record["data"] for record in company_records
        if record.get("tool") == "value_company"
        and record["data"].get("market_price") is not None
        and record["data"].get("currency")
    ]
    if valuations:
        prices = {
            (str(row["market_price"]), row["currency"], row.get("market_price_date"))
            for row in valuations
        }
        if len(prices) == 1:
            row = valuations[0]
            identity.update({
                "close": row["market_price"],
                "currency": row["currency"],
                "datetime": row.get("market_price_date"),
                "price_source": "dcf",
            })
    return identity


def _store_result(thread_id: str, query: str, result: dict) -> None:
    interrupts = result.get("__interrupt__", [])
    if interrupts:
        st.session_state.pending_research = {
            "id": thread_id, "query": query,
            "plan": interrupts[0].value.get("plan"),
        }
        return

    quote = company_quote(result)
    symbol = quote.get("symbol")
    name = quote.get("name") or symbol
    title = (f"{name} ({symbol})" if name != symbol else symbol) if quote else query
    st.session_state.history[thread_id] = {
        "query": query, "title": title,
        "date": datetime.now().strftime("%b %d, %Y, %H:%M"),
        "timestamp": datetime.now().astimezone().isoformat(),
        "result": result,
    }
    st.session_state.pending_research = None
    open_research(thread_id)


def _invoke(thread_id: str, query: str, payload) -> None:
    with open_memory() as checkpointer:
        workflow = create_research_workflow(
            create_chat_model(), checkpointer=checkpointer,
            require_approval=True,
            valuation_defaults=st.session_state.preferences.valuation.model_dump(),
        )
        result = workflow.invoke(
            payload, config={"configurable": {"thread_id": thread_id}}
        )
    _store_result(thread_id, query, result)


def run_research(query: str) -> None:
    if st.session_state.pending_research:
        raise RuntimeError("Approve or cancel the pending research first.")
    _invoke(str(uuid4()), query, {"messages": [{"role": "user", "content": query}]})


def resume_research(approved: bool) -> None:
    pending = st.session_state.pending_research
    if pending is None:
        return
    if approved:
        _invoke(pending["id"], pending["query"], Command(resume=True))
    else:
        with open_memory() as checkpointer:
            checkpointer.delete_thread(pending["id"])
        st.session_state.pending_research = None


def delete_research(thread_id: str) -> None:
    with open_memory() as checkpointer:
        checkpointer.delete_thread(thread_id)
    st.session_state.history.pop(thread_id, None)
    if st.session_state.active_research == thread_id:
        st.session_state.active_research = None


def clear_history() -> None:
    for thread_id in list(st.session_state.history):
        delete_research(thread_id)
