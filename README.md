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

## Deploy a public bring-your-own-key demo on Render

Connect the repository to a native Python web service and select the free
instance:

- **Build Command:** `python -m pip install -e .`
- **Start Command:** `python -m streamlit run streamlit_app.py --server.address=0.0.0.0 --server.port=$PORT --server.headless=true`
- **Environment variables:** `SEC_EDGAR_USER_AGENT`, `QDRANT_URL` and
  `QDRANT_API_KEY`. Use the HTTPS endpoint of a Qdrant Cloud cluster with
  read/write access. Set `LANGSMITH_TRACING=false`.
- **Remove** `OPENAI_API_KEY`, `TWELVE_DATA_API_KEY`, any OpenAI organization
  or project variables, and `ADAM_ACCESS_PASSWORD` from the web service.
  Do not commit credentials to Git. The public demo deliberately refuses to
  start with operator-owned OpenAI or Twelve Data keys.

On Render, the public mode is automatic. Each visitor enters their own
OpenAI and Twelve Data keys in a masked form. Keys are used server-side
for that session only, with no paid-provider environment fallback or
LangSmith tracing. The form does not validate provider access or balances;
provider charges and rate limits apply to the visitor's account. Use
dedicated, revocable keys and only trust deployments you control.

Public research history, preferences and paid-result caches are isolated
per Streamlit session. Pending plans use a private temporary SQLite file;
completed checkpoints are deleted. Disconnect clears session data;
only the latest five reports are retained per session, so export reports
you want to keep. Closing a session or restarting the service may lose
results; temporary files are cleaned up when their session is released.
Qdrant shares only indexed public SEC filings, not personal reports.

The demo serializes active requests on the single free instance and limits
the research question to 1,000 characters. Render and Qdrant still have
hosting, bandwidth and storage quotas; this is not unlimited hosting or a
guarantee that every filing fits within 512 MB. Keep both services on their
free plans and monitor their usage. Render may charge additional bandwidth or
build usage if a payment method is attached. For a strictly no-charge demo,
verify the workspace has no payment method; Render then suspends or limits
free services instead of billing for those overages.

For local testing of public mode, set `ADAM_PUBLIC_DEMO=true` with Qdrant
Cloud and SEC configured and no server-owned paid keys. Otherwise normal
local operation, including persistent history and preferences, is unchanged.

## Research and settings

- Enter a bare ticker or an unrestricted question such as `Analyze NVDA`
  to request the full company dashboard. The supervisor identifies the
  company and the standard plan covers market quote, business, segments,
  risks, annual financials and (if enabled) an illustrative DCF.
- Approve the plan before research runs. The default illustrative DCF
  uses an owner-earnings-inspired cash flow proxy, 10% cost of equity,
  2% terminal growth and ten forecast years. Automatic initial growth is
  the lower of comparable historical adjusted operating cash flow
  and revenue CAGRs (operating CAGR alone if revenue is unavailable),
  bounded at -10% and 25%, fading linearly to terminal growth. When
  comparable operating history is unavailable, initial growth uses terminal
  growth. Settings permits manual Base initial growth. Bear/Base/Bull are
  conditional sensitivity cases, not Buffett/Graham prescribed rates.
  Requests with explicit assumptions retain their own scope.
- **Analyses** lists saved reports with search, sorting, open, Markdown
  export and permanent deletion. The research sidebar also supports history.
- **Settings** saves DCF and display preferences in `data/ui_settings.json` in local mode, or in memory for the public session.
  It shows configuration presence without displaying credentials.
  Local model and API credentials remain configured through environment variables
  or the local `.env`.
- For upgrades, extract the archive over the existing project files or into
  a new folder. Preserve the existing `.env`, `data/`, `.git/` and
  `.venv/` as appropriate. Reinstall dependencies from the repository root.

## Data and limitations

- Local research is saved in `data/memory.sqlite`; filing indexes are stored
  under `data/filings` by default, or in the configured Qdrant Cloud cluster.
  Keep your existing `data/` directory when upgrading.
- Research results are historical snapshots. Run a new analysis to apply
  corrected retrieval and calculations to previously saved reports.
- Revenue charts use reported segment classifications and reconciled
  amounts, with source extraction for other table formats. An incomplete
  breakdown must not be interpreted as zero revenue.
- DCF prefers verified trailing four-quarter cash flow, falling back to the
  latest annual period. The proxy deducts reported SBC when available from
  operating cash flow. It projects adjusted operating cash and total CAPEX
  separately, retaining at least the actual current investment intensity in
  year one. Bear/Base/Bull use centered -5/0/+5 percentage-point growth
  sensitivity (narrowed near -100%); only the automatic historical Base
  is capped at 25%. When three consecutive comparable annual observations
  support positive net physical investment and historical growth,
  replacement CAPEX is approximated using depreciation (total D&A only when
  comparable tangible depreciation is unavailable). The ratio to adjusted
  operating cash is the greater of the historical three-year median and the
  latest comparable observation. Net CAPEX intensity is estimated as
  the upper quartile/median/lower quartile of three annual (CAPEX minus
  depreciation) / adjusted OCF ratios. It is scaled to next year's positive
  growth relative to the lower comparable three-year OCF and revenue CAGR,
  capped at 25%; below 5% use the historical total-CAPEX fallback rather
  than extrapolating near-zero historical growth. No cash gain is divided by
  tiny net CAPEX, and this is not a measured return on investment. An
  unexplained excess current CAPEX burden declines linearly over the forecast.
  The historical sensitivity is descriptive, not causal ROIC; it does not
  measure reinvestment in expensed R&D or working capital. If insufficient
  evidence supports this estimate, the historical-total-CAPEX
  sensitivity (upper quartile/median/lower quartile with growth uplift during transition)
  remains an explicitly labeled fallback. With insufficient comparable
  investment history, the current CAPEX ratio is held constant.
  Negative projected cash flows remain negative; a nonpositive terminal
  cash flow or common-equity value cannot support a positive DCF estimate.
  The model is a conditional proxy, not an observed split of maintenance
  and growth CAPEX, full FCFE, or exact Buffett owner earnings. It does not
  independently establish working capital requirements. Comparable adjusted OCF
  margins converge toward the low/median/high margins of the last three
  comparable annual periods, when aligned current revenue exists. For
  nonfinancial companies with verified same-date balances and comparable
  nonoperating interest income, surplus liquid assets are added separately.
  The reserve assumes three months of reported operating expense; only cash
  and reconciled current debt securities are eligible. Full gross nonoperating
  interest is removed from historical and current OCF as a conservative
  accrual proxy; debt interest is retained and net borrowing assumed zero.
  Other financial assets are not separately valued. Missing or inconsistent
  evidence disables the adjustment, not the underlying operating DCF.
  Historical intensity, conversion and growth assumptions are sensitivity
  inputs, not guarantees; no scenario is calibrated to the market price.
  TTM revenue may be recovered using a single SEC concept over matching
  quarters only if it agrees with existing observations. Graham-style margin of safety uses
  (intrinsic value - price) / intrinsic value. Financial-sector and
  conglomerate FCF proxies do not replace asset or sum-of-the-parts valuation.
  Financial-sector results are labeled illustrative proxies, not reliable
  intrinsic values or margin-of-safety signals.
  Common-equity share counts and listed security types are verified from the
  latest SEC 10-K/10-Q inline XBRL. Unlisted common classes are included.
  A generic economic-rights resolver supports identical common rights,
  explicit distribution ratios, and documented one-for-one conversion with a
  joint dividend entitlement/policy. It uses no ticker-specific ratios.
  Rights evidence may come from the preceding annual filing when the current
  report has the same class inventory and mapping; the date and source are
  retained. Voting rights alone are not economic rights. When listed
  preferred claims can be reconciled to reported outstanding quantities and
  same-date USD market quotes, their market value is deducted from the total
  pre-distribution equity proxy. The resolver supports a single identified
  preferred series and explicitly equal allocations of reported aggregate
  depositary issuance reconciled to current outstanding counts and reporting
  precision. The latter is a quantity estimate, not a guaranteed exact current
  count. Unverified or unlisted preferred claims, missing prices, conflicting
  quantities and unsupported rights are withheld rather than guessed. Conversion
  shares and preferred dividends are not adjusted a second time. This is a
  market-based common equity allocation, not an independent convertible,
  capped-call, liquidation or sum-of-the-parts valuation.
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
