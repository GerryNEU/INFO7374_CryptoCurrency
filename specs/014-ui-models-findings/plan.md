# Implementation Plan: Models and Findings pages, real-data screenshots, report and README

**Branch**: `014-ui-models-findings` | **Date**: 2026-12-04 | **Spec**: [spec.md](spec.md)

## Summary

Two server modules and two endpoints, two pages, then documentation:

- `src/app/findings.py` (framework-free): reads `reports/manifests/ACTIVE`, the manifest,
  `reports/holdout/runs.jsonl`, `reports/tables/{holdout_forecast_metrics, holdout_backtest,
  holdout_vs_walk_forward, dev_forecast_leaderboard, dev_backtest_net}.csv` and the holdout backtest
  ledgers; computes verdicts; returns a JSON view with Tables (via `views.table`), Series and Kpis.
- `views.models_view()`: selectable models with label, kind, note and `registry.model_config(key)`.
- Routes: `GET /api/models`, `GET /api/findings` (no data access, so no `require_dev`; the files are
  frozen results).
- Web: `ModelsPage` (KaTeX equations, notes, settings table) and `FindingsPage` (verdict cards,
  equity overlay, tabbed tables, provenance); nav gains Models and Findings.
- Docs: report template section "User interface" + `docs/ui/real/*.png`; README rewrite of the UI
  parts; re-render the report.

## Constitution Check (v2.2.0)

| Principle | Status |
|---|---|
| I. Guideline fidelity | Pass: equations shown are the guideline's; deviations are explained, not hidden |
| II. Holdout | Pass: Findings reads only saved results of the one recorded holdout run; no loader call (tested) |
| III. Interface | Pass: model settings via the registry |
| IV. Costs | Pass: backtest tables are the saved gross/net results at 0.1% per side |
| V. Config | Pass: paths from `configs/analysis.yaml → outputs` |
| VI. Code organization | Pass: logic in `src/app/findings.py`; web presentation only (equations are static content) |
| VII. Tests | Pass: `tests/app/test_findings.py`, `tests/api/test_findings_api.py`, web page and a11y tests |
