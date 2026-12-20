"""Application configuration for A.D.A.M."""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]

load_dotenv(ROOT_DIR / ".env")

def public_demo_enabled() -> bool:
    """Render always uses session-owned provider credentials."""
    return any(os.getenv(name, "").lower() == "true"
               for name in ("RENDER", "ADAM_PUBLIC_DEMO"))


@dataclass(frozen=True)
class ProviderCredentials:
    openai: str = field(repr=False)
    twelve_data: str = field(repr=False)

    def __post_init__(self):
        for key in (self.openai, self.twelve_data):
            if not isinstance(key, str) or not 1 <= len(key) <= 512 or not all(
                33 <= ord(char) <= 126 for char in key
            ):
                raise ValueError("Both API keys must be supplied without whitespace.")


_credentials: ContextVar[ProviderCredentials | None] = ContextVar(
    "adam_provider_credentials", default=None
)


@contextmanager
def use_provider_credentials(credentials: ProviderCredentials):
    """Bind secrets to this invocation and context-propagating graph workers."""
    token = _credentials.set(credentials)
    try:
        yield
    finally:
        _credentials.reset(token)


def provider_api_key(name: str) -> str | None:
    if name not in ("OPENAI_API_KEY", "TWELVE_DATA_API_KEY"):
        raise ValueError("Unknown provider.")
    credentials = _credentials.get()
    if credentials is not None:
        return credentials.openai if name == "OPENAI_API_KEY" else credentials.twelve_data
    if public_demo_enabled():
        # A lost context must never fall back to the operator's key.
        raise RuntimeError("Session provider credentials are unavailable.")
    return os.getenv(name)


# LLM configuration
DEFAULT_LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4.1-mini")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))

# Ollama configuration
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL", "http://localhost:11434"
)

# Twelve Data configuration
TWELVE_DATA_BASE_URL = "https://api.twelvedata.com"
TWELVE_DATA_TIMEOUT = 10.0

# SEC EDGAR configuration
SEC_EDGAR_BASE_URL = "https://data.sec.gov"
SEC_EDGAR_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_EDGAR_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data"
SEC_EDGAR_TIMEOUT = 30.0

# RAG configuration
QDRANT_URL = os.getenv("QDRANT_URL", "").strip()
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "").strip()
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
FILING_INDEX_DIR = ROOT_DIR / "data" / "filings"

RAG_PARENT_CHUNK_SIZE = 4000
RAG_PARENT_CHUNK_OVERLAP = 300

RAG_CHILD_CHUNK_SIZE = 1000
RAG_CHILD_CHUNK_OVERLAP = 150

RAG_EMBEDDING_DIMENSION = 1536
RAG_INDEX_VERSION = 1

RAG_RETRIEVAL_TOP_K = 5
RAG_CHILD_TOP_K = 30
