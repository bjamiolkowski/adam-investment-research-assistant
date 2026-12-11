"""Application configuration for A.D.A.M."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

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
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
FILING_INDEX_DIR = Path("data/filings")