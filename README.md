# A.D.A.M.

**Agentic Data Analytics for Markets**

[Live Application](https://adam-investment-research-assistant.onrender.com) · [Video Demo](#demo)

[Overview](#overview) · [Architecture](#architecture) · [Key Features](#key-features) · [Technology Stack](#technology-stack) · [Evaluation](#evaluation--testing) · [Getting Started](#getting-started)

## Overview

A.D.A.M. is a multi-agent AI system for fundamental investment research. It combines financial data from SEC EDGAR and Twelve Data with hierarchical RAG, deterministic financial analytics, and DCF valuation.

Specialized agents operate within a supervisor-led workflow with human-in-the-loop approval, delivering structured investment research reports.

## Demo

https://github.com/user-attachments/assets/6a2eb180-2018-4a4a-959d-8ce77fca2a05

## Architecture

A.D.A.M. uses a supervisor-led multi-agent architecture
 orchestrated with LangGraph.

| Agent | Responsibility |
|---|---|
| Supervisor | Research planning and task assignment |
| Structured Data Agent | Financial statements and market data retrieval |
| Unstructured Data Agent | Hierarchical RAG over SEC filings |
| Analytics Agent | Financial analysis and deterministic DCF valuation |

```mermaid
flowchart TD
    U[User / Streamlit] --> S[Supervisor Agent]
    S --> H{Human approval}
    H -->|Approved| E[Sequential task execution]
    H -->|Rejected| X[End]

    E --> A[Structured Data Agent]
    E --> B[Unstructured Data Agent]
    E --> C[Analytics Agent]

    A --- D[SEC XBRL / Twelve Data]
    B --- F[Hierarchical RAG / Qdrant]
    C --- G[Deterministic financial tools]

    A --> R[Research results]
    B --> R
    C --> R

    R --> Y[Synthesis]
    Y --> Z[Reflection]
    Z --> O[Investment research report]

    H -.- M[(SQLite checkpoints)]
```

## Key Features

- **Human-in-the-loop** — research plan approval before execution.
- **Hierarchical RAG** — context-aware retrieval from SEC filings.
- **Financial analytics** — profitability, earnings quality,
  financial strength and historical growth analysis.
- **Intrinsic valuation** — owner-earnings-based DCF with
  bear, base and bull scenarios.
- **Research traceability** — source references and financial
  assumptions.
- **Interactive dashboard** — structured research reports
  and analysis history.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| Agent orchestration | LangChain, LangGraph |
| Language model | OpenAI GPT-4.1 mini |
| Embeddings | OpenAI text-embedding-3-small |
| Vector database | Qdrant |
| State persistence | SQLite |
| Financial data | SEC EDGAR, Twelve Data |
| Document processing | Beautiful Soup, lxml |
| User interface | Streamlit |
| Testing and linting | pytest, Ruff |
| Deployment | Render |

## Evaluation & Testing

The system includes unit and integration tests,
alongside a dedicated evaluation benchmark of 24 cases.

| Evaluation area | Cases | Evaluation criteria |
|---|---:|---|
| RAG retrieval | 4 | Hit@5, MRR@5, concept coverage |
| Agent routing | 9 | Agent selection accuracy |
| End-to-end workflow | 6 | Task execution, concept coverage, source attribution |
| Reflection | 5 | Error correction and handling missing information |

Run unit tests:

```bash
pytest tests/unit
```

Run the evaluation benchmark:

```bash
python evaluation/run_evaluation.py --section all
```

## Getting Started

**Requirements:** Python 3.11+, OpenAI API key,
and Twelve Data API key.

### Installation

```bash
git clone https://github.com/bjamiolkowski/adam-investment-research-assistant.git
cd adam-investment-research-assistant
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -e ".[dev]"
```

### Configuration

Create a `.env` file using `.env.example` as a template:

```env
OPENAI_API_KEY=your_openai_api_key
TWELVE_DATA_API_KEY=your_twelve_data_api_key
SEC_EDGAR_USER_AGENT=Your Name contact@example.com
```

### Run the application

```bash
streamlit run streamlit_app.py
```

## Limitations

- Research quality depends on the availability and accuracy
  of source data.
- LLM-generated interpretations may contain inaccuracies.
- DCF valuations are sensitive to model assumptions and
  represent illustrative scenarios rather than price forecasts.
- The application is intended for research and educational
  purposes, not personalized investment advice.

## License

This project is licensed under the GNU General Public
License v3.0. See [LICENSE](LICENSE) for details.