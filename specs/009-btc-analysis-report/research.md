# Research: BTC Analysis Notebooks, Frozen-Model Holdout Run and Final Report

**Feature**: 009-btc-analysis-report | **Date**: 2026-12-01

Each entry: Decision / Rationale / Alternatives considered. No `NEEDS CLARIFICATION` remains.

## R1. Statistical tests and where they come from

**Decision**: Use libraries already in `requirements.txt`:

| Test | Function | Null hypothesis | Settings |
|------|----------|-----------------|----------|
| Augmented Dickey-Fuller | `statsmodels.tsa.stattools.adfuller` | unit root (non-stationary) | `regression` from config (`c` for returns, `ct` for log price), `autolag="AIC"` |
| KPSS | `statsmodels.tsa.stattools.kpss` | stationary | same `regression`, `nlags="auto"`; its p-value is clipped to [0.01, 0.10] by statsmodels, so the result carries a `p_value_bounded` flag and the `InterpolationWarning` is captured, not printed |
| Ljung-Box | `statsmodels.stats.diagnostic.acorr_ljungbox` | no autocorrelation up to lag k | lags from config (default `[5, 10, 20]`); run on `x` and on `x**2` (demeaned) |
| ARCH-LM (Engle) | `statsmodels.stats.diagnostic.het_arch` | no ARCH effects | `nlags` from config (default 10) |
| Jarque-Bera | `scipy.stats.jarque_bera` | normal | — |
| ACF / PACF | `statsmodels.tsa.stattools.acf/pacf` | — | `max_lag` from config, `alpha` = significance level for bands |

**Verdict rule** (spec edge case): `reject = p_value < alpha`; `p == alpha` is "not rejected". The
plain-language verdict is derived from the test's null (ADF reject → "stationary"; KPSS reject →
"non-stationary"; Ljung-Box reject → "autocorrelated"; ARCH-LM reject → "ARCH effects"; JB reject →
"non-normal"). A combined ADF+KPSS reading is reported ("both agree: stationary", "conflict").

**Rationale**: No new statistics dependency; the functions are standard and used in the course.

**Alternatives**: `arch.unitroot` (ADF/KPSS/PP with nicer objects) — rejected to keep one source for
diagnostics, which CLAUDE.md assigns to statsmodels.

## R2. GARCH standardized residuals without touching the model interface

**Decision**: `GarchForecaster.fitted_` already exposes `mu` and `conditional_volatility` (training
index, raw units). `src/analysis/diagnostics.py` computes `z_t = (r_t − mu) / sigma_t` on the
training returns from that public state. Kalman uses the existing public
`KalmanForecaster.standardized_innovations()`. No change to `src/models/`.

**Rationale**: Constitution III forbids model-specific `predict` columns; both quantities already
exist as documented read-only attributes/methods. Keeping 009 out of `src/models/` avoids touching
merged model code.

**Alternatives**: adding a `standardized_residuals()` method to `GarchForecaster` — rejected, it
duplicates what `fitted_` gives and widens the model surface.

The diagnostics fit each model once on the full development window of the comparison range
(2018-01-01 → 2026-05-31), with target and horizon read from `analysis.yaml → diagnostics`
(default `log_return`, 1) so no horizon literal appears in code (constitution V). That is in-sample by design (residual diagnostics are always in-sample)
and is labelled so; forecasts and metrics still come only from walk-forward.

## R3. Development comparison runner

**Decision**: New `src/analysis/comparison.py::run_grid()`. For each `(target, horizon)` in the
grid it builds one `FoldPlan` (`make_folds`, `make_fold_spec`), runs `walk_forward` **one model at a
time** inside `try/except` (a failure goes to `failed[(model, target, horizon)] = message`), always
adds the naive baseline, assembles a `ComparisonResult` with the existing `comparison_table()`, and
calls `backtest_comparison()` for the trading leaderboard.

**Rationale**: `compare_models()` stops on the first exception, so it cannot satisfy FR-011. The
app's `run_comparison()` does per-model failure capture, but it is bound to `ComparisonRequest`,
`AppSettings` and app UI bounds; importing the app layer from analysis code would invert the layer
order (app → analysis, never the reverse). The new loop is ~40 lines over existing primitives.

**Alternatives**: wrap `compare_models` per model (loses the shared plan check and duplicates the
baseline); call `src.app.backtesting.run_comparison` (layer inversion, UI bounds may reject the
2018 range or the grid).

**Runtime estimate** (default grid, 2018-01-01 → 2026-05-31, ≈3 070 BTC rows, expanding,
`min_train_size: 365`, `test_size: 30`): ≈90 folds per model per (target, horizon). GARCH and
Kalman: seconds to a few minutes in total. RNN/LSTM at h=1 for two targets: 4 × 90 ≈ 360 fits; at
~10–30 s each that is 1–3 h on CPU. The notebook is therefore run once, results are saved
(R7), and later sessions reload them (`load_grid()`), so the report and the holdout step never
need a re-run. A `quick` profile (smaller grid, shorter range) exists for smoke runs.

## R4. Guarding the EDA and comparison paths (FR-007, Q3)

**Decision**: `src/analysis/guard.py::require_dev_mode()` reads `load_config().data.holdout.mode`
and raises `AnalysisModeError` (subclass of the existing `HoldoutViolationError`) unless it is
`dev`. It is called as the **first statement** of every EDA/comparison entry point
(`load_eda_series`, `run_grid`, `fit_for_diagnostics`, `freeze`), before any loader call. The
notebooks call those entry points only, so they inherit the guard. Data is loaded through
`load_series()`, whose dev-mode truncation is a second, independent layer.

**Rationale**: The mode is read from config only (constitution), so the guard has no argument to
bypass it, and a test can prove refusal happens before the fetcher is touched (a `FakeFetcher` with
zero calls).

**Alternatives**: a notebook cell that checks the mode — rejected; untestable, and FR-007 requires
the guard in source code.

## R5. Frozen manifest: content, fingerprint, versions (FR-013, FR-014, FR-016)

**Decision**:
- Content ("settings" block): `asset`, `price_source`, `start` (comparison start), `end`
  (cutoff − 1 day), `seed`, `validation` (the resolved `ValidationCfg` fields used by
  `make_fold_spec`), `backtest` (resolved `BacktestSettings` as a dict), and `models`: a sorted list
  of `{key, target, horizon, hyperparams}` where `hyperparams = registry.model_config(key)`; the
  naive baseline is included for every `(target, horizon)`.
- Fingerprint: SHA-256 of the canonical JSON of the settings block (`sort_keys=True`,
  `separators=(",", ":")`, floats via `repr`), shown as the first 12 hex chars.
- Metadata outside the fingerprint: `created_at` (UTC ISO), `code_version` (`git rev-parse HEAD`,
  plus `-dirty` if the work tree has changes; `"unknown"` if git is unavailable), `grid_source`
  (path of the saved dev results it was frozen from).
- Storage: `reports/manifests/manifest-<fp12>.json`; the active manifest is the one named in
  `reports/manifests/ACTIVE` (a one-line text file). `freeze()` with content identical to an
  existing manifest makes it active and writes nothing else; different content writes a new file
  and moves `ACTIVE`. Old manifests are never modified or deleted.
- Drift check (`diff_manifest(manifest, current)`): recompute the settings block from the current
  configs and compare key by key; returns a list of dotted paths that differ
  (e.g. `models[garch/log_return/1].hyperparams.init_variance`, `backtest.cost_per_side`).
  `code_version` differences are reported as a **warning**, not a refusal (FR-016 names settings,
  not code).

**Rationale**: Fingerprinting only settings makes "same configuration" exact and testable, and
keeps a commit of the report itself from invalidating the manifest.

**Alternatives**: hashing the YAML files byte-for-byte — rejected, comments/whitespace edits would
change it; storing only the latest manifest — rejected by FR-014.

## R6. Holdout step: run-once, reload, forced re-run (FR-015–FR-019, Q2)

**Decision**: `src/analysis/holdout.py::run_holdout(*, force=False, fetcher=None)`:

1. Mode check: `holdout.mode == "final_eval"` else `HoldoutModeError` — before reading anything
   else (FR-015).
2. Load the active manifest, else `ManifestError("freeze first")` (FR-016).
3. `diff_manifest` against current configs; any difference → `ManifestMismatchError` listing the
   paths (FR-016).
4. Look up `reports/holdout/runs.jsonl` for a `completed` record with this fingerprint. If found
   and `force` is false → `load_holdout(run_dir)` and return with `reloaded=True`; no loader call,
   no model build (FR-018a).
5. Otherwise append a `started` record (`run_id`, `fingerprint`, `forced`, `models`, `ts`), then for
   each manifest model: `registry.build(key, target, horizon, **hyperparams)` →
   `final_evaluation(model, asset, start, end_exclusive, price_source=...)`; prices for the
   backtest come from one `load_series(asset, start, end_exclusive)` call; `backtest(result,
   prices)` per model plus buy-and-hold. A model failure is captured per model, like R3.
6. Save results under `reports/holdout/<fp12>/run-<NNN>/`, then append a `completed` record with
   the holdout date range, scored-row counts and paths. A crash leaves only the `started` record,
   which does not count as completed (FR-018a).

`end_exclusive` for the holdout = UTC today at run time (yfinance `end` is exclusive, so the last
bar is yesterday), recorded in the run record. "Today" comes from `run_holdout(today=...)`, which
defaults to `datetime.now(timezone.utc).date()`; tests pass a fixed date so results do not depend on
the day they run.

**Forced flag**: `forced` is derived **only** from `runs.jsonl` — true when a `completed` record with
the same fingerprint already exists. `final_evaluation`'s `HoldoutReuseWarning` is keyed by
(asset, model, target, horizon), not by manifest, so it also fires on the first run of a *new*
manifest; the analysis layer captures and ignores it for the flag.

**Holdout use across manifests**: `freeze()` records `prior_holdout_runs` (the number of completed
holdout runs, under any fingerprint, that existed when the manifest was frozen) in the manifest
metadata, outside the fingerprint. The report states the total number of completed holdout runs
across all manifests and flags any manifest with `prior_holdout_runs > 0` as "frozen after the
holdout had been seen".

**Walk-forward join**: the holdout-vs-walk-forward table joins the saved development grid only when
`GridRun.settings_fingerprint` equals the manifest fingerprint; otherwise the `_wf` columns are NaN
and a note says the saved grid was produced with different settings (FR-019 "same configuration"). `final_evaluation` keeps writing its own
`final_eval_runs.log` and the loader keeps writing `holdout_access.log` (both in `data/`, local);
`runs.jsonl` is the tracked, committed record (Q5). On a forced re-run `final_evaluation` emits its
existing `HoldoutReuseWarning`; the analysis layer captures it and sets `forced=True` and
`n_runs` on the result.

**Rationale**: Reuses the existing one-fold final evaluation and backtest unchanged; the new code
is orchestration, persistence and guards.

**Alternatives**: one combined run per model key instead of per manifest — rejected; the manifest is
the unit the report cites.

## R7. Persisting results in tracked files (FR-009, FR-009a, Q5)

**Decision**: A new tracked top-level directory `reports/` (not under the gitignored `data/`):

```text
reports/
├── figures/            # PNG figures cited by the report (eda_*.png, dev_*.png, holdout_*.png)
├── tables/             # each table as .csv (machine) and .md (embedded in the report)
├── dev/                # saved development grid: grid.json + records/<model>_<target>_h<h>.csv
├── manifests/          # manifest-<fp12>.json, ACTIVE
└── holdout/            # runs.jsonl, <fp12>/run-<NNN>/{summary.json, records/*.csv, backtest/*.csv}
```

Formats: CSV (UTF-8, ISO dates, `float_format="%.10g"`) for frames, JSON for summaries and
manifests, JSON Lines for run records, PNG at 150 dpi for figures. Each table's `.md` twin starts
with a one-line label block (asset, range, target, horizon, scheme, source, costs) generated by
`src/analysis/labels.py` so FR-008 labelling is code, not hand typing. All output roots come from
`configs/analysis.yaml → outputs` so tests write to `tmp_path`.

**Rationale**: Text formats diff well in git and are readable by the grader on GitHub; parquet
would be opaque in review.

**Alternatives**: committing under `data/processed/` with a gitignore exception — rejected, the
constitution keeps `data/` out of git; pickles — not portable or reviewable.

## R8. Figures: matplotlib for saved images

**Decision**: Add `matplotlib` for static PNG figures written by `src/analysis/figures.py`
(functions return a `Figure` and optionally save it). Plotly stays the UI library.

**Rationale**: Plotly static export needs `kaleido` plus a headless Chrome, which is fragile on CI
and student machines; matplotlib writes PNGs with no external binary, and statsmodels'
`plot_acf/plot_pacf`/`qqplot` already draw on matplotlib.

**Alternatives**: Plotly + kaleido (extra binary dependency); embedding HTML charts in Markdown
(not rendered on GitHub).

## R9. Notebook tooling and automated execution (FR-005, FR-023)

**Decision**: Add `ipykernel`, `nbformat` and `nbclient` to `requirements.txt` (plus `tabulate`,
needed by `DataFrame.to_markdown`). Notebooks live in `notebooks/`:

1. `01_btc_eda.ipynb`
2. `02_model_comparison.ipynb`
3. `03_holdout_evaluation.ipynb`

Each starts with a parameters cell (`PROFILE = "report"`) and otherwise only imports from `src.`,
calls functions, displays and saves. They are committed **with outputs** so the grader sees results
on GitHub. `tests/notebooks/test_execute.py` (marked `slow`) executes each notebook with `nbclient`
in a subprocess kernel whose environment sets `INFO7374_CONFIG_DIR` to a temporary config with:
the `quick` analysis profile, outputs under `tmp_path`, and a cache pre-seeded by calling
`load_series(..., fetcher=FakeFetcher(synthetic frames))` over the needed ranges before the kernel
starts, so the kernel never reaches the network. Notebook 03 runs in a second temporary config with
`holdout.mode: final_eval` and a synthetic series that extends past the cutoff.

A static test (fast, not slow) parses each notebook with `nbformat` and fails if any code cell
contains `def `, `class `, `lambda` or an assignment to a computed statistic outside an allow-list
of display helpers — the FR-006 "no logic in notebooks" rule as an automated check.

**Rationale**: `nbclient` is the minimal executor (no papermill dependency); seeding the cache via
the public loader respects "callers go through `src.data.loader`".

**Alternatives**: papermill (heavier, parameters injection not needed); `jupyter nbconvert
--execute` in a subprocess (needs the full jupyter stack in CI). JupyterLab itself is a user-side
tool and is not added as a project dependency; the quickstart says `pip install jupyterlab` to edit.

## R10. Report assembly (FR-020, FR-021)

**Decision**: The prose lives in `docs/report/final_report.template.md`. It embeds generated tables
with markers `<!-- table:<name> -->` and figures with ordinary Markdown image links to
`../reports/figures/<name>.png`. `src/analysis/report.py::render_report(template, out)` replaces
each marker with `reports/tables/<name>.md`, inserts the manifest fingerprint and holdout run
count at `<!-- holdout:meta -->`, and writes `docs/final_report.md` (also committed). It fails if a
marker has no table or an image link points to a missing file. Notebook 03 calls it as its last
cell; it can also be run as `python -m src.analysis.report`.

**Rationale**: Numbers in the report come only from generated tables (FR-021) while the narrative
stays hand-written and reviewable. The missing-file check implements US4's acceptance scenario 1.

**Alternatives**: a fully generated report (narrative in code — hard to edit); Jinja2 templates (new
dependency for simple marker substitution); a hand-maintained report (violates FR-021).

## R11. Analysis configuration

**Decision**: New `configs/analysis.yaml`, parsed by `src/analysis/settings.py::load_analysis_settings()`
(same validation style as `src/strategy/settings.py`, `ConfigError` on bad keys), with two
profiles — `report` (default) and `quick` — selected by the notebook parameter or
`profile=` argument. Schema in [contracts/config_schema.md](contracts/config_schema.md).

**Rationale**: Constitution V puts lags, levels, windows, dates and the grid in YAML. Profiles keep
the quick smoke run from editing the report settings.

**Alternatives**: adding keys to `experiment.yaml` — it is shared by all features and parsed by
`src/config.py`; a separate file keeps 009 self-contained.

## R12. Synthetic-process verdict tests (SC-003)

**Decision**: `tests/analysis/test_stats.py` simulates, with a fixed seed, 200 replications each of
white noise (n=1 000), a Gaussian random walk (n=1 000) and a GARCH(1,1) (`ω=1e-5, α=0.1, β=0.85`,
n=2 000, reusing `tests/models/garch_sim.py`) and checks verdict rates at α = 0.05:

- **Power checks** (the null is false; must reach ≥ 95 %): ADF rejects on white noise; Ljung-Box
  on squared GARCH returns rejects; ARCH-LM rejects on GARCH; KPSS rejects on the random walk.
- **Size checks** (the null is true; theoretical non-rejection rate is exactly 95 %): Ljung-Box not
  rejected on white noise and ADF not rejected on the random walk must reach ≥ 90 %. For 200 reps
  the binomial standard deviation around 95 % is √(0.95·0.05/200) ≈ 1.5 points, so 90 % is about
  3.2 standard deviations below nominal (the 99 % edge is ≈ 91 %), with room for ADF's slight
  finite-sample oversize under AIC lag selection. (An earlier draft said 92 %; that was a
  miscalculation, found when the slow test first ran.)

The 200-rep version is marked `slow`; a fast 20-rep version with looser bounds runs by default.

**Rationale**: SC-003 says "at least 95 %"; for size tests (true null) the theoretical
non-rejection rate is exactly 95 %, so a strict 95 % bound would fail half the time. The power
tests (random walk, GARCH) are held to ≥ 95 %; size tests use a binomial-tolerant bound. This is
recorded so `/speckit-analyze` does not flag it as a silent weakening.
