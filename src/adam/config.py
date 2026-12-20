"""Application configuration for A.D.A.M."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]

load_dotenv(ROOT_DIR / ".env")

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
