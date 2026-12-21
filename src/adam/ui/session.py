"""Research execution and session state."""

from datetime import datetime
from contextlib import contextmanager
from functools import wraps
from threading import Lock
from time import monotonic
from tempfile import TemporaryDirectory
from pathlib import Path
from uuid import uuid4

import streamlit as st
from langgraph.types import Command
from langchain_core.messages import HumanMessage

from adam.llm import create_chat_model
from adam.config import public_demo_enabled
from adam.ui.preferences import Preferences, load_preferences
from adam.workflows.memory import load_completed_research, open_memory
from adam.workflows.research_workflow import create_research_workflow


# Serialize active work on the small free instance. No credentials in this lock.
_PUBLIC_REQUEST_LOCK = Lock()
PUBLIC_REPORT_LIMIT = 5


@contextmanager
def public_request_slot():
    acquired = _PUBLIC_REQUEST_LOCK.acquire(blocking=False)
    try:
        yield acquired
    finally:
        if acquired:
            _PUBLIC_REQUEST_LOCK.release()


@contextmanager
def session_memory():
    if public_demo_enabled():
        if "_checkpoint_dir" not in st.session_state:
            st.session_state["_checkpoint_dir"] = TemporaryDirectory(prefix="adam-session-")
        path = Path(st.session_state["_checkpoint_dir"].name) / "memory.sqlite"
        with open_memory(path) as checkpointer:
            yield checkpointer
    else:
        with open_memory() as checkpointer:
            yield checkpointer


def disconnect_public_session():
    directory = st.session_state.get("_checkpoint_dir")
    try:
        if directory is not None:
            directory.cleanup()
    finally:
        # Callback executes before widgets are recreated on the next rerun.
        st.session_state.clear()


def session_cache(*, ttl=None, show_spinner=False):
    """Keep local caching unchanged; never share paid results across public sessions."""
    def decorate(func):
        local = st.cache_data(ttl=ttl, show_spinner=show_spinner)(func)

        @wraps(func)
        def cached(*args, **kwargs):
            if not public_demo_enabled():
                return local(*args, **kwargs)
            # Qualitative outputs are already stored in each report, so only
            # cache short-lived market quote/logo requests in public mode.
            if ttl is None:
                return func(*args, **kwargs)
            cache = st.session_state.setdefault("_provider_cache", {})
            key = (func.__module__, func.__qualname__, args, tuple(sorted(kwargs.items())))
            now = monotonic()
            entry = cache.get(key)
            if entry is not None and now - entry[0] < ttl:
                return entry[1]
            value = func(*args, **kwargs)
            if len(cache) >= 32:
                cache.pop(next(iter(cache)))
            cache[key] = (now, value)
            return value
        return cached
    return decorate


def initialize_session() -> None:
    """Initialize session state and restore saved research history."""
    st.session_state.setdefault("active_research", None)
    st.session_state.setdefault("pending_research", None)
    st.session_state.setdefault("page", "research")
    st.session_state.setdefault("research_action", None)
    if "preferences" not in st.session_state:
        try:
            st.session_state.preferences = Preferences() if public_demo_enabled() else load_preferences()
        except (OSError, ValueError):
            st.session_state.preferences = Preferences()
            st.warning("Local preferences could not be read. Using defaults.")

    if "history" not in st.session_state:
        st.session_state.history = {}

        for entry in ([] if public_demo_enabled() else load_completed_research()):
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
    if public_demo_enabled() and thread_id not in st.session_state.history:
        return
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
    if public_demo_enabled():
        while len(st.session_state.history) > PUBLIC_REPORT_LIMIT:
            oldest = next(iter(st.session_state.history))
            st.session_state.history.pop(oldest)
    st.session_state.pending_research = None
    open_research(thread_id)


def queue_research() -> None:
    """Queue the submitted question before the workspace is rendered."""
    query = st.session_state.get("research-question", "").strip()
    if query and not st.session_state.pending_research and not st.session_state.research_action:
        st.session_state.research_action = ("plan", query)


def queue_approval() -> None:
    """Queue execution of the currently displayed plan once."""
    pending = st.session_state.pending_research
    if pending and not st.session_state.research_action:
        st.session_state.research_action = ("approve", pending["id"])


def _stream_result(workflow, payload, config, progress) -> dict:
    """Consume progress on the Streamlit thread; retain invoke's result shape."""
    result = None
    interrupts = []
    for mode, value in workflow.stream(
        payload, config=config, stream_mode=["values", "updates", "custom"],
    ):
        if mode == "values":
            result = value
        elif mode == "updates" and isinstance(value, dict):
            interrupts.extend(value.get("__interrupt__") or ())
        elif mode == "custom" and isinstance(value, dict):
            if value.get("type") == "research_progress":
                progress(value["completed"], value["total"], value["stage"])
    if interrupts:
        return {**(result or {}), "__interrupt__": interrupts}
    if result is None:
        raise RuntimeError("Research workflow returned no result.")
    return result


def _invoke(thread_id: str, query: str, payload, progress=None) -> None:
    with session_memory() as checkpointer:
        workflow = create_research_workflow(
            create_chat_model(), checkpointer=checkpointer,
            require_approval=True,
            valuation_defaults=st.session_state.preferences.valuation.model_dump(),
        )
        config = {"configurable": {"thread_id": thread_id}}
        if public_demo_enabled():
            config["max_concurrency"] = 1
        result = (
            _stream_result(workflow, payload, config, progress)
            if progress is not None
            else workflow.invoke(payload, config=config)
        )
        if public_demo_enabled() and not result.get("__interrupt__"):
            checkpointer.delete_thread(thread_id)
    _store_result(thread_id, query, result)
    if progress is not None:
        progress(1, 1, "Research plan ready" if result.get("__interrupt__") else "Complete")


def run_research(query: str, progress=None) -> None:
    if st.session_state.pending_research:
        raise RuntimeError("Approve or cancel the pending research first.")
    _invoke(str(uuid4()), query, {"messages": [{"role": "user", "content": query}]}, progress)


def resume_research(approved: bool, progress=None) -> None:
    pending = st.session_state.pending_research
    if pending is None:
        return
    if approved:
        _invoke(pending["id"], pending["query"], Command(resume=True), progress)
    else:
        with session_memory() as checkpointer:
            checkpointer.delete_thread(pending["id"])
        st.session_state.pending_research = None


def delete_research(thread_id: str) -> None:
    if not public_demo_enabled():
        with session_memory() as checkpointer:
            checkpointer.delete_thread(thread_id)
    st.session_state.history.pop(thread_id, None)
    if st.session_state.active_research == thread_id:
        st.session_state.active_research = None


def clear_history() -> None:
    for thread_id in list(st.session_state.history):
        delete_research(thread_id)
