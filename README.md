# A.D.A.M. — Agentic Data Analytics for Markets

A multi-agent investment research assistant using LangGraph, SEC EDGAR,
hierarchical retrieval of company filings, Twelve Data and Streamlit.

## Run locally

From the repository root, using Python 3.11 or later:

```bash
python -m pip install -e ".[dev]"
python -m streamlit run streamlit_app.py
```

Set `OPENAI_API_KEY`, `TWELVE_DATA_API_KEY` and an identifying
`SEC_EDGAR_USER_AGENT` in your local `.env` (see `.env.example`).
Keep credentials out of version control.

## Research and settings

- Enter a bare ticker or an unrestricted question such as `Analyze NVDA`
  to request the full company dashboard. The supervisor identifies the
  company and the standard plan covers market quote, business, segments,
  risks, annual financials and (if enabled) an illustrative DCF.
- Approve the plan before research runs. The default illustrative DCF
  uses 5% annual FCF growth, 10% cost of equity, 2% terminal growth and
  five forecast years. These are configurable assumptions, not a forecast.
  Requests with explicit assumptions retain their own scope.
- **Analyses** lists saved reports with search, sorting, open, Markdown
  export and permanent deletion. The research sidebar also supports history.
- **Settings** saves DCF and display preferences in `data/ui_settings.json`.
  It shows configuration presence without displaying credentials.
  Model and API credentials remain configured through the local `.env`.
- For upgrades, extract the archive over the existing project files or into
  a new folder. Preserve the existing `.env`, `data/`, `.git/` and
  `.venv/` as appropriate. Reinstall dependencies from the repository root.

## Data and limitations

- Research is saved in `data/memory.sqlite`; filing indexes are stored
  under `data/filings`. Keep your existing `data/` directory when upgrading.
- Research results are historical snapshots. Run a new analysis to apply
  corrected retrieval and calculations to previously saved reports.
- Revenue charts use reported segment classifications and reconciled
  amounts, with source extraction for other table formats. An incomplete
  breakdown must not be interpreted as zero revenue.
- DCF uses reported annual free cash flow as a proxy for equity cash flow.
  Automatic valuation is withheld when the listed share basis is ambiguous.
  Multiple listed share classes are not automatically converted.
- All six research tabs are connected: Overview, Business & Moat,
  Financials, Valuation, Risks and Sources. The detailed numeric tabs use
  recorded tool outputs and do not request new financial data on reruns.
  Risk findings are classified from numbered recorded research excerpts;
  this may use a cached model call when a report is first displayed.
  Previously reviewed key-risk summaries are a fallback if classification
  is unavailable. No numerical risk score is generated.
  A narrow research question may not populate every tab.
- The Sources tab lists filings with retrieved passages, not claim-level
  citation mappings. A refreshed header quote is identified separately from
  market data recorded during research. The DCF tab requires a validated
  company valuation; failed or unavailable data are not replaced with guesses.

## Tests

```bash
python -m pytest tests/unit -q
```

Integration tests and actual research require valid service configuration
and network access.
