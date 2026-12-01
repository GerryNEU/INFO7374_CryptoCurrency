# Contract: App service layer (`src/app/`)

None of these modules imports Streamlit. Entities are defined in [data-model.md](../data-model.md).

## `src/app/settings.py`

```python
def load_app_settings(config_dir: str | Path | None = None) -> AppSettings: ...
    # reads configs/app.yaml via src.config.resolve_config_dir; ConfigError on bad/missing keys
def default_dates(settings: AppSettings) -> tuple[date, date]: ...
    # (end − default_years, end) with end = holdout.cutoff − 1 day in dev mode, else today
```

## `src/app/service.py`

```python
def validate_request(req: RunRequest, *, settings: AppSettings | None = None) -> list[ValidationIssue]: ...
    # offline; no download (FR-008). Checks: start < end; start < cutoff (dev); model selectable;
    # horizon allowed; scheme known; estimated rows >= scheme minimum (research R9)

def ensure_dev_mode() -> None: ...
    # raises UserFacingError(step="config") when holdout.mode != "dev" (research R8)

def load_data(req: RunRequest, *, fetcher: Fetcher | None = None) -> tuple[pd.DataFrame, QualityReport]: ...
    # wraps load_series(ticker, start, end); maps data-layer errors to UserFacingError(step="data")

def plan_summary(req: RunRequest, df: pd.DataFrame, *, settings=None) -> FoldPlan: ...
    # the exact fold plan the run will use (one fold for quick_split); FoldConfigError → step "input"
    # used by the page to show the fold count before running (FR-015a)

ModelOverrides = Mapping[str, Mapping[str, Any]]   # keyed by registry key, e.g. {"rnn": {"hidden_size": 4}}

def estimate_folds(req: RunRequest, *, settings=None) -> int | None: ...
    # approximate fold count from the calendar, before any download (FR-015a); None if invalid

def run_scored(req: RunRequest, df: pd.DataFrame, *, on_fold: OnFold | None = None,
               settings=None, model_overrides: ModelOverrides | None = None) -> ScoredForecast: ...
    # compare_models({req.model: registry.build(...)}, df, asset=req.ticker, on_fold=..., **fold_overrides)

def run_forward(req: RunRequest, df: pd.DataFrame, *, calendar: str,
                model_overrides: ModelOverrides | None = None) -> ForwardForecast: ...
    # fresh model fit on all of df; predict on h NaN placeholder rows; keep the last (research R6)

def run(req: RunRequest, *, fetcher: Fetcher | None = None, on_fold: OnFold | None = None,
        settings=None, model_overrides: ModelOverrides | None = None,
        data: tuple[pd.DataFrame, QualityReport] | None = None) -> RunResult: ...
    # data: the page passes the result of its st.cache_data loader, so run() does not download again
    # ensure_dev_mode → validate (issues → UserFacingError(step="input")) → load_data
    # → run_scored → run_forward → build report; model warnings captured into notes

def store_run(results: MutableMapping[RunRequest, RunResult], req: RunRequest,
              run_fn: Callable[[], RunResult]) -> RunResult: ...
    # calls run_fn() and writes results[req] only after it returns; on any exception (including a
    # Streamlit stop/rerun interrupt raised from on_fold) results is unchanged and the error re-raised
    # (FR-015b). The page passes st.session_state["results"].
```

Page hooks (module attributes the page reads on every script run; tests replace them, because
Streamlit re-executes the page script and its own globals cannot be patched):

```python
MODEL_OVERRIDES: dict[str, dict[str, Any]] = {}
def get_fetcher() -> Fetcher | None: ...   # None → the data layer's default (yfinance)
```

Guarantees:

- Deterministic: two `run` calls with the same request and data return equal forecasts and metrics
  (seed from `experiment.yaml`, SC-004).
- No returned date and no data used is on/after `holdout.cutoff` in dev mode (SC-006).
- Every exception leaving `run` is a `UserFacingError` (FR-023); unexpected errors are logged with
  their traceback via `logging` and re-raised as `UserFacingError(step=<current step>)`.
- **Leakage**: changing any row after `df.index[-1]` is impossible by construction (not loaded);
  changing rows after a fold's training window does not change that fold's fitted model (inherited
  from 002 and tested again here for the service path).

## `src/app/report.py`

```python
def build_report(req, quality, scored, forward, *, settings=None) -> dict[str, Any]: ...
    # every key listed in data-model.md RunReport (FR-020)
def forecasts_csv(result: RunResult) -> bytes: ...
    # columns: date, kind, fold, y_true, y_pred, sigma, lower, upper, baseline_pred
    # kind ∈ {"scored", "forward"}; forward row has empty y_true/baseline_pred/fold (FR-021)
def report_json(result: RunResult) -> bytes: ...
    # {"report": ..., "metrics": [...], "data_quality": {...}, "notes": [...]}; UTF-8, indent 2
```

## `src/app/errors.py`

```python
class UserFacingError(Exception):
    step: str; message: str; hint: str | None
def to_user_error(exc: BaseException, *, step: str) -> UserFacingError: ...
    # mapping in research R10
```
