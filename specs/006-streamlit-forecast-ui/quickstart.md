# Quickstart: Streamlit Forecast UI

**Feature**: `006-streamlit-forecast-ui` | [Plan](./plan.md) | Contracts: [UI](./contracts/ui.md),
[service](./contracts/app_service.md), [registry](./contracts/registry.md)

## 1. Setup

```bash
source .venv/bin/activate
uv pip install -r requirements.txt          # now includes streamlit and plotly
python -c "import streamlit, plotly; print(streamlit.__version__, plotly.__version__)"
```

## 2. Offline test suite (no network)

```bash
pytest tests/models/test_registry.py tests/validation/test_progress.py -q
pytest tests/app -q                          # service, report, sweep (quick scheme), AppTest page
pytest                                       # whole offline suite; must stay green
pytest -m slow tests/app                     # optional: SC-001 sweep with production RNN/LSTM config
```

Expected: all pass. `tests/app/test_sweep.py` covers 11 assets × 4 models × 2 targets (SC-001);
the leakage test in `tests/app/test_service.py` proves no date on/after the cutoff is used
(SC-006).

## 3. Manual walk-through (live data)

```bash
streamlit run src/app/streamlit_app.py
```

| Step | Action | Expected |
|------|--------|----------|
| 1 | Open the page | 11 assets in the selector, including USD/CNY (CNY=X); dates default to the 5 years before the holdout cutoff. |
| 2 | BTC-USD, defaults, Kalman Filter, Log return, h = 1, Walk-forward → Run | Within a few seconds: chart with actual, forecast and band; metrics with a Naive row; report block; forward forecast for the day after the last date (SC-002). |
| 3 | Switch target to Price → Run | No new download (SC-003); price chart; MAPE shown. |
| 4 | Run step 2 again | Result appears instantly (session reuse, FR-014a), identical numbers (SC-004). |
| 5 | Choose LSTM, Walk-forward | Before Run: "≈ 49 folds × 2 models" and a duration warning. Run, then press Stop mid-way → "Run stopped — no results were saved"; the previous result is still shown (FR-015b). |
| 6 | LSTM, Quick (single split) → Run | Finishes in well under a minute; report says `quick_split`, 1 fold. |
| 7 | EUR/USD, h = 5 → Run | Forward forecast date is 5 business days after the last date, with the holiday note. |
| 8 | End date after 2026-06-01 → Run | Notice that the data were cut at 2026-05-31; no actual value dated 2026-06-01 or later anywhere on the page. The only later date is the forward forecast's target date (SC-006). |
| 9 | Start date after 2026-06-01 | Run disabled; message about the locked holdout; no download. |
| 10 | Start after end | Run disabled; message under the date inputs. |
| 11 | Download both files | CSV with a `kind=forward` row; JSON with `report`, `metrics`, `data_quality`, `notes`. |
| 12 | Re-run a step using the report JSON alone | Same numbers (SC-005). |
