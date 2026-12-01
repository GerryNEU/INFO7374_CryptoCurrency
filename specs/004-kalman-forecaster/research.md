# Research: Kalman Filter Forecaster (004)

Each item records a decision, why it was made and what else was considered. Item numbers (R1, R2,
...) are referenced from `plan.md`, `data-model.md` and the contracts.

## R0. Prerequisite: `src/data/` and `tests/data/` are not in git

**Finding.** The first line of `.gitignore` is `data/`. Without a leading slash it matches a
directory named `data` at any depth, so `src/data/` (loader, errors, holdout, ...) and
`tests/data/` were never committed. The main checkout has them as ignored local files. Clean
worktrees, including this one, do not have them, and `src/config.py` fails on
`from src.data.errors import ConfigError`.

**Decision.** Fix this on `main` before implementing 004: change the pattern to `/data/` (the
project-root data directory only) and commit `src/data/` and `tests/data/`. Then merge `main`
into this branch. 004 does not itself edit `.gitignore`, because it is a shared file (FR-024).

**Alternatives considered.** Copy the files into the worktree by hand (fragile and invisible to
review). Fix it inside this branch (mixes an unrelated change into the feature and causes
conflicts with 003 and 005, which share the problem).

## R1. Library: `statsmodels` `UnobservedComponents`

**Decision.** Use `statsmodels.tsa.statespace.UnobservedComponents` with
`level="local level"` or `level="local linear trend"`. Add `statsmodels>=0.14` to
`requirements.txt`. It brings `scipy` with it. Neither is installed in the project `.venv` today.

**Rationale.**
- The constitution and `CLAUDE.md` name `statsmodels` for state-space models, and feature 009
  needs it anyway for ADF and Ljung-Box diagnostics.
- It provides maximum-likelihood estimation with positive-variance parameter transforms, handles
  missing observations natively, supports exact diffuse initialization, and returns one-step
  forecast errors and their variances. These map directly onto FR-006, FR-017 and FR-019.
- Both state models in FR-003 are built-in specifications, with the guideline's `Z`, `T`, `H`
  and `Q` exposed as system matrices.

**Alternatives considered.**
- *Hand-written NumPy filter plus `scipy.optimize`.* It gives full control and is easy to audit,
  but it means writing the likelihood, the diffuse start, the variance transforms and the
  missing-data handling ourselves. That is more code to test, and it still needs `scipy`.
- *`pykalman` or `filterpy`.* They are less maintained, their MLE support is weak or uses EM, and
  they would be a new dependency the constitution doesn't name.

## R2. Filtered states only: how the smoother is kept out

**Decision.**
- Estimate with `model.fit(...)` and evaluate with `model.filter(params)`, never `smooth()`.
- `fit` in statsmodels runs the smoother on its final result by default, so the forecaster calls
  `fit(..., return_params=True)` and then `model.filter(params)`. This keeps only the parameters
  and produces a filter-only results object.
- No code path reads `smoothed_state`, `smoothed_state_cov` or any `smoothed_*` attribute.

**Guards (tests).**
- The shared perturbation test (horizons 1, 5, 10). It catches any use of future rows, smoother
  included.
- An "append rows" test: forecasts for the original rows stay bit-for-bit identical (SC-004).
- A static test: the source of `src/models/kalman.py` contains no `smooth` token.
- A spy test: `MLEModel.smooth` is patched to raise, then `fit`, `predict` and
  `standardized_innovations` all run successfully.

**Rationale.** The perturbation test alone proves the behaviour. The static and spy tests make
the reason for a failure obvious and stop someone from adding smoothing later "for nicer plots".

## R3. Forecasting the test window: one continuous filter with fixed parameters

**Decision.** For `predict(test_df)`, build `y_full = concat(y_train, y_test)`. Build a new
`UnobservedComponents` on `y_full` with the same specification, and run `filter(params_hat)`
with the parameters estimated in `fit`. For test row `i` (global position `g = n_train + i`):

- the forecast origin is `o = g − h`, which is always ≥ `n_train − h`;
- `a_o`, `P_o` are the **filtered** state mean and covariance at `o`;
- mean `μ = Z Tʰ a_o`;
- variance `s² = Z (Tʰ P_o Tʰ′ + Σ_{j=0}^{h−1} Tʲ R Q R′ Tʲ′) Z′ + H`.

This one formula covers all `i`, including `i < h`, where the origin lies in the training window
(FR-012), and any purge-gap rows the validation layer passes in (they are just test rows that are
never scored). With local level, `μ` is the filtered level. With local linear trend, it is
`level + h · slope`.

**Rationale.**
- The filter is a forward recursion. State at `o` depends only on observations at positions
  `≤ o`, so rows after `g − h` cannot affect forecast `i`. That is exactly the information-set
  rule in `base.py`.
- Parameters are passed in, never re-estimated (FR-007).
- Computing the `h`-step moments from the system matrices is a few lines of NumPy. It avoids
  calling `get_forecast` once per row, which would be slow and awkward to vectorise.

**Determinism.** Filtering the same data with the same parameters is deterministic, and
recomputing a prefix gives identical floats. That makes the bit-for-bit claim in SC-004 testable.

**Alternatives considered.** `results.append(test, refit=False)` followed by `get_prediction`.
It is equivalent, but the `h`-step-ahead-from-`i − h` alignment is harder to read and harder to
test.

## R4. Initialization: exact diffuse

**Decision.** `use_exact_diffuse=True`. The log-likelihood excludes the diffuse periods (1 for
local level, 2 for local linear trend), and the standardized innovations are `NaN` there.

**Rationale.** No starting level has to be assumed. Results don't depend on the price scale,
which an approximate diffuse prior (a large fixed variance) would make them do.

## R5. Internal scaling for estimation

**Decision.** Before estimating, divide the observed series by a scale `c` computed **from the
training window only**: the standard deviation of the series' first differences (or of the
series itself for the log-return target), falling back to 1 if it is 0. All variances are
reported and used in original units (`σ²_original = c² · σ²_scaled`). The fitted summary records
`c`.

**Rationale.** Daily log returns have variances near 1e-4 to 1e-6, and FX log prices have very
small increments. Optimisers converge far more reliably when the data is O(1). Because `c` comes
from the training window only, this is a train-window transform as Principle II requires.

**Zero variance.** If the training series has zero variance, fitting raises (FR-009) before any
scaling.

## R6. Price target in log space and the back-transform

**Decision** (clarified in the spec).
- `price_space: log` (default): filter `y = ln(close)`. With `q = Φ⁻¹((1 + level)/2)`:
  - `y_pred = exp(μ)`, the median;
  - `lower = exp(μ − q s)`;
  - `upper = exp(μ + q s)`;
  - `sigma = sqrt((exp(s²) − 1) · exp(2μ + s²))`, the standard deviation of the lognormal
    forecast.
  `lower ≤ y_pred ≤ upper` holds by construction.
- `price_space: level`: filter `close` directly, with `y_pred = μ`, `sigma = s` and `μ ± q s`.
- `log_return` target: filter the return series directly (FR-002a), with `y_pred = μ`,
  `sigma = s` and `μ ± q s`. `price_space` is ignored.

**Non-positive prices** (FR-018, as amended during planning).
- In the training window, raise `ValueError` naming the first date and suggesting
  `price_space: level`.
- In the forecast window, set the value to `NaN` (unobserved) and issue a `UserWarning`. The shared
  conformance check perturbs future rows with large noise that often turns prices negative.
  Raising would fail that check even though no leak exists. A missing observation cannot change
  any earlier forecast.

## R7. Convergence and validity

**Decision.** Read `mle_retvals["converged"]`. If it is false, emit
`KalmanConvergenceWarning(UserWarning)` and keep the estimate. Raise `ValueError` if any
estimated parameter is non-finite or any variance is negative (clarified in the spec).
Statsmodels' positivity transform makes a negative variance practically impossible, but the
check is cheap. Optimiser: statsmodels' default `lbfgs`, with `maxiter` from config.

**Revised after code review.** L-BFGS often stops early, and statsmodels then reports "failed to
converge", when a variance sits on its zero boundary. That is the normal case for slope and level
variances on daily returns. So when statsmodels flags a fit:
1. polish it with the gradient-free Powell method, starting from the L-BFGS point, and keep the
   result if its likelihood is no worse;
2. decide convergence from first-order (KKT) conditions on the scaled series, per observation:
   - interior variances need `|σ² ∂ℓ/∂σ²| < 5e-3` (the gradient in log-variance, which is
     scale-free);
   - boundary variances (below 1e-6 × the largest) need `∂ℓ/∂σ² ≤ 5e-3`.

On BTC 2020–2025 this took false non-convergence flags from 7 of 61 folds to 0 (log return, local
linear trend), and the polished fits have a higher likelihood. A fit stopped at `maxiter=1` still
fails the check and warns.

## R8. Configuration: `configs/models/kalman.yaml`, read by the model module

**Decision.** The forecaster reads its own file through a small parser in `src/models/kalman.py`.
It reuses `src.config.resolve_config_dir()`, so `INFO7374_CONFIG_DIR` and the test `TmpConfig`
work unchanged; `TmpConfig` already copies the whole `configs/` tree, `models/` included.
`src/config.py` is not modified (FR-024; CLAUDE.md asks model features not to touch shared
files). Bad values raise the project's `ConfigError` naming the file, the key and the allowed
values (FR-022). The schema is in `contracts/config_schema.md`.

`KalmanForecaster.from_config(target)` reads the horizon from `experiment.yaml` (through
`BaseForecaster.from_config`) and the hyperparameters from `kalman.yaml`. Explicit keyword
arguments override file values, which is how tests build specific variants.

## R9. Standardized innovations

**Decision.** `standardized_innovations(df=None) -> pd.Series`, named `"innovation"`.
- With `df=None`, return the training window's innovations from the fit-time filter.
- With a `df` that starts after the training window, run the same continuous filter as R3 and
  return the rows of `df`.
- The values are statsmodels' `standardized_forecasts_error` (`v_t / √F_t`). They are `NaN` for
  missing observations and diffuse periods.
- Innovations are computed on the internally scaled series, but standardization makes them
  unitless, so the scale cancels.
- A `df` that overlaps or precedes the training window raises `ValueError`.

**Rationale.** This keeps innovations out of the forecast table, as the constitution requires,
while reusing the exact filter that produced the forecasts.

## R10. Test design for parameter recovery

**Decision.**
- Simulate with `numpy.random.default_rng(seed)` over three seeds and signal-to-noise ratios
  `Q/H ∈ {0.1, 1, 10}`, with 2,000 observations each.
- Local level: assert relative error ≤ 25% for `H` and `Q` (SC-002).
- Local linear trend: 25% for the level and observation variances, 50% for the slope variance
  (SC-003). Slope variance is chosen large enough to be identifiable (about 1% of the level
  variance).
- Pure random walk: assert `H` is close to 0 relative to `Q`, and that the one-step forecasts are
  within a small tolerance of the naive forecast.
- Interval coverage (SC-007): a correctly specified local level on a 500-row test window, with
  coverage between 0.92 and 0.98 at a 95% level.

If a seed is borderline, the tolerance stays where it is and the seed is reported. Seeds are not
cherry-picked silently.

## R11. Performance

Fitting `UnobservedComponents` on 2,000 observations normally takes about 0.1–1 s with `lbfgs`.
Filtering `train + test` with fixed parameters takes milliseconds. SC-005 (under 5 s per fold)
leaves a wide margin. SC-009 (module under 30 s) is met by using 2,000-point simulations only in
the recovery tests and short fixtures elsewhere.
