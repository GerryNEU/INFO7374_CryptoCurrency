# Contract: Data Layer Public API (`src/data`)

This is the API that downstream features (models, validation, strategy, app) are allowed to
import. Modules whose names start with `_` are internal.

```python
# src/data/assets.py
def list_assets() -> list[Asset]: ...
def resolve_asset(ticker_or_alias: str) -> Asset          # raises UnknownAssetError

# src/data/loader.py
def load_series(
    ticker: str,
    start: date | str,
    end: date | str,                 # inclusive
    *,
    price_source: Literal["corrected", "raw"] = "corrected",   # FR-009a
    refresh: bool = False,
    fetcher: Fetcher | None = None,  # None means the yfinance fetcher; tests inject a fake
) -> tuple[pd.DataFrame, QualityReport]

def build_panel(
    ticker: str,
    start: date | str,
    end: date | str,
    *,
    factors: list[str] | None = None,  # factor keys; None means all configured factors
    price_source: Literal["corrected", "raw"] = "corrected",   # FR-009a
    refresh: bool = False,
    fetcher: Fetcher | None = None,
) -> tuple[pd.DataFrame, QualityReport]

# src/data/fetch.py
class Fetcher(Protocol):
    def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame: ...  # end inclusive
class YFinanceFetcher(Fetcher): ...

# src/data/transforms.py
class FittedTransform(Protocol):
    def fit(self, df: pd.DataFrame) -> Self: ...
    def transform(self, df: pd.DataFrame) -> pd.DataFrame: ...
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame: ...
class StandardScaler(FittedTransform): ...   # params_ = {"mean": Series, "std": Series}
```

The access mode (`dev` or `final_eval`) is **not** a function argument. It is read from
`configs/data.yaml → holdout.mode` on every call. Only a configuration edit can switch it
(FR-019a). Tests use a temporary config directory to exercise `final_eval`.

## Errors (`src/data/errors.py`)

| Error | Raised when |
|---|---|
| `DataLayerError` | This is the base class of every error below except `ConfigError`, which subclasses `ValueError`. |
| `UnknownAssetError` | The ticker or alias is not in `assets.yaml`. |
| `InvalidDateRangeError` | `start > end`. |
| `HoldoutViolationError` | In `dev` mode, the whole requested range is on or after the holdout cutoff. |
| `DataUnavailableError` | The provider returned no data for the requested range. The message names the ticker and range. The cache is left untouched. |
| `NotFittedError` | `transform` is called before `fit`. This error is shared with the models. |

## Guarantees

1. **Holdout.** In `dev` mode, no returned row (target or factor source) is dated on or after
   `holdout.cutoff`. In addition, no `Fetcher.fetch` call requests an end date on or after the
   cutoff.
2. **Factor timing.** Every factor value on row *t* comes from an observation dated on or before
   the reference date, which is the target date `lag` rows before *t*.
3. **Rolling features.** Rolling features on row *t* use only rows dated on or before *t*.
4. **Fitted transforms.** The state of `StandardScaler.params_` depends only on the frame passed
   to `fit`.
5. **Price source.** `close_raw` is always the provider's value. With `price_source="raw"`, the
   `close` and `log_return` columns are bit-identical to an uncorrected computation.
6. **Cache reuse.** A repeat call with the same arguments and `refresh=False` makes zero
   `Fetcher.fetch` calls.
