# Contract: `src/analysis` public API

Package layout and the functions notebooks may call. Notebooks import **only** these names plus
display helpers (FR-006). Types are defined in [../data-model.md](../data-model.md). Every function
that loads data accepts `fetcher: Fetcher | None = None` for tests and passes it to the loaders.

## Errors (`src/analysis/errors.py`)

| Error | Base | Raised when |
|-------|------|-------------|
| `AnalysisModeError` | `HoldoutViolationError` | an EDA/comparison/freeze entry point runs while `holdout.mode != "dev"` |
| `ManifestError` | `RuntimeError` | no active manifest, unreadable manifest, `ACTIVE` points to a missing file |
| `ManifestMismatchError` | `ManifestError` | current settings differ from the active manifest; `.differences: list[str]` |
| `ReportError` | `RuntimeError` | a report marker has no table, or an image link points to a missing file |

The holdout step reuses `src.validation.errors.HoldoutModeError` when the mode is not `final_eval`.

## Guard (`guard.py`)

```python
def require_dev_mode() -> None
```
Reads the mode from config only (no argument). Message: "This analysis uses development data only;
holdout.mode is 'final_eval'. Set holdout.mode: dev in configs/data.yaml and re-run."

## Statistics (`stats.py`) — pure functions, no data loading, no guard needed

```python
def return_summary(frame: pd.DataFrame, *, asset: str, settings: AnalysisSettings,
                   n_corrected: int = 0) -> ReturnSummary
def adf_test(x: pd.Series, *, series: str, regression: str, alpha: float) -> TestResult
def kpss_test(x: pd.Series, *, series: str, regression: str, alpha: float) -> TestResult
def stationarity_table(log_price: pd.Series, log_return: pd.Series, settings: AnalysisSettings
                       ) -> pd.DataFrame          # ADF + KPSS for both series + combined reading
def ljung_box(x: pd.Series, *, series: str, lags: Sequence[int], alpha: float,
              squared: bool = False) -> list[TestResult]
def arch_lm(x: pd.Series, *, series: str, nlags: int, alpha: float) -> TestResult
def jarque_bera(x: pd.Series, *, series: str, alpha: float) -> TestResult
def acf_pacf(x: pd.Series, *, max_lag: int, alpha: float) -> pd.DataFrame
def tests_frame(results: Iterable[TestResult]) -> pd.DataFrame
```
NaNs are dropped before testing (count reported in `params["n_dropped"]`). Fewer observations than
the test needs → a `TestResult` with NaN statistic/p-value, `verdict="not defined"`, `note` set;
never an exception.

## EDA (`eda.py`)

```python
def load_eda_series(settings: AnalysisSettings, *, fetcher=None) -> EdaData
def rolling_volatility(frame: pd.DataFrame, settings: AnalysisSettings, *, asset: str) -> pd.Series
def eda_report(data: EdaData) -> dict[str, pd.DataFrame]   # summary, stationarity, ljung_box, arch_lm
def squared_returns(data: EdaData) -> pd.Series          # squared demeaned returns (ACF of volatility)
def load_dev_frame(settings, start, *, fetcher=None) -> tuple[pd.DataFrame, int]   # guard + offline check
```
`load_eda_series` calls `require_dev_mode()` first, then `load_series(asset, eda_start, cutoff,
price_source=...)`; the frame's last date is asserted `< cutoff`.

## Model diagnostics (`diagnostics.py`)

```python
def fit_for_diagnostics(settings: AnalysisSettings, *, fetcher=None
                        ) -> tuple[list[GarchDiagnostics], KalmanDiagnostics]
def garch_diagnostics(model: GarchForecaster, train_df: pd.DataFrame, settings) -> GarchDiagnostics
def kalman_diagnostics(model: KalmanForecaster, settings) -> KalmanDiagnostics
def garch_params_table(diags) -> pd.DataFrame       # one column per init_variance mode
def diagnostics_table(diag) -> pd.DataFrame
def diagnostics_label(diag, settings) -> RunLabel
```
`fit_for_diagnostics` guards, loads the comparison range, fits GARCH once per `init_variance` mode
(`unconditional`, `guideline`) and the Kalman filter, all with
`target=settings.diagnostics_target` and `horizon=settings.diagnostics_horizon` (from
`analysis.yaml → diagnostics`; default `log_return`, 1 — never literals in code), using only `fit`,
`fitted_` and `standardized_innovations()`.

## Development comparison (`comparison.py`)

```python
def run_grid(settings: AnalysisSettings, *, fetcher=None, on_fold: OnFold | None = None,
             overrides: Mapping[str, Mapping] | None = None) -> GridRun   # overrides: tests only
def progress_printer(every: int = 10) -> OnFold
def failures_table(run: GridRun) -> pd.DataFrame
def grid_label(run: GridRun, *, trading: bool) -> RunLabel
def label_key(label: str) -> str                          # baseline label -> 'naive'
def save_grid(run: GridRun, directory: Path | None = None) -> Path
def load_grid(directory: Path | None = None) -> GridRun
def forecast_leaderboard(run: GridRun) -> pd.DataFrame     # one row per (model, target, horizon)
def backtest_leaderboard(run: GridRun, basis: Literal["net", "gross"] = "net") -> pd.DataFrame
```
`run_grid`: guard → one `load_series` over `[comparison_start, cutoff)` → per `(target, horizon)`:
one shared `FoldPlan`, models one at a time (failures captured), naive always added →
`comparison_table` → `backtest_comparison`. Results identical to calling `walk_forward` on the same
plan directly (tested).

## Freeze (`manifest.py`)

```python
def current_settings(settings: AnalysisSettings) -> dict          # the fingerprinted block
def fingerprint(block: dict) -> str
def freeze(settings: AnalysisSettings, *, grid_source: Path | None = None) -> FrozenManifest
def active_manifest(directory: Path | None = None) -> FrozenManifest        # ManifestError if none
def list_manifests(directory: Path | None = None) -> list[FrozenManifest]   # oldest first
def diff_manifest(manifest: FrozenManifest, settings: AnalysisSettings) -> list[str]
```
`freeze` guards (dev mode) and reads no market data.

## Holdout (`holdout.py`)

```python
def run_holdout(settings: AnalysisSettings, *, force: bool = False, fetcher=None,
                today: date | None = None) -> HoldoutOutcome   # today=None → UTC today
def holdout_runs(directory: Path | None = None) -> list[HoldoutRunRecord]
def load_holdout(run_id: str, directory: Path | None = None, *,
                 settings: AnalysisSettings | None = None) -> HoldoutOutcome
def holdout_metrics_table(outcome) -> pd.DataFrame
def holdout_backtest_table(outcome) -> pd.DataFrame
def holdout_label(outcome, *, trading: bool) -> RunLabel
```
Order of checks in `run_holdout` (each failure raises before the next step; none reads market data):
1. `holdout.mode == "final_eval"` else `HoldoutModeError`;
2. `active_manifest()` else `ManifestError`;
3. `diff_manifest()` empty else `ManifestMismatchError(differences)`;
4. completed run for this fingerprint and `not force` → return `load_holdout(...)` with
   `reloaded=True`.
Then run, persist, record (research R6). `forced` comes only from `runs.jsonl` (a completed run with
the same fingerprint), never from `HoldoutReuseWarning`. The walk-forward join uses the saved dev
grid only if its `settings_fingerprint` equals the manifest's. The function never edits
`configs/data.yaml`.

## Figures and tables (`figures.py`, `artifacts.py`, `labels.py`)

```python
# figures.py — each returns a matplotlib Figure; nothing is saved unless save_figure is called
def price_chart(data: EdaData) -> Figure                 # linear + log panels
def returns_chart(data: EdaData) -> Figure
def histogram_qq(data: EdaData) -> Figure
def acf_pacf_chart(x: pd.Series, *, title: str, settings) -> Figure
def rolling_vol_chart(vol: pd.Series, *, asset: str | None = None) -> Figure   # asset defaults to vol.attrs
def forecast_chart(result: WalkForwardResult, actual: pd.Series) -> Figure
def equity_chart(bt: BacktestResult) -> Figure            # net, gross, buy-and-hold
def holdout_vs_wf_chart(outcome: HoldoutOutcome) -> Figure

# artifacts.py
def save_figure(fig: Figure, name: str, settings) -> Path              # <figures>/<name>.png
def save_table(df: pd.DataFrame, name: str, label: RunLabel, settings) -> tuple[Path, Path]

# labels.py
@dataclass(frozen=True) class RunLabel: ...; def render(self) -> str
```
`name` must match `^[a-z0-9_]+$`. Saving overwrites the same name (deterministic re-runs).

## Report (`report.py`)

```python
def render_report(settings: AnalysisSettings | None = None) -> Path
```
Reads `outputs.report_template`, replaces `<!-- table:<name> -->` with `<tables>/<name>.md`
and `<!-- holdout:meta -->` with the active fingerprint, its completed-run count and forced flag,
the total completed holdout runs across all manifests, and a warning line when the active manifest
has `prior_holdout_runs > 0`; verifies every
`![...](path)` target exists; writes `outputs.report_out`. Raises `ReportError` listing all
missing items at once. CLI: `python -m src.analysis.report [--profile report]`.
