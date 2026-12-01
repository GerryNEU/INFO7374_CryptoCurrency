# Research: GARCH(1,1) Forecaster

**Feature**: `003-garch-forecaster` | **Date**: 2026-12-01 | **Plan**: [plan.md](./plan.md)

The findings below were checked against `arch` 9.0.0, scipy 1.18.1 and numpy 2.5.5 on Python
3.12, using prototypes in a scratch virtualenv (not committed). The evidence for each finding is
quoted where it matters.

---

## R1. Initial variance `σ_1²` set at the estimated parameters

**Decision**: subclass `arch.univariate.GARCH` (p=1, o=0, q=1) as `_InitVarianceGARCH`, and
override `compute_variance(parameters, resids, sigma2, backcast, var_bounds)`. On every call, the
override does three things:

1. It computes the target initial variance `V0(θ)` from the trial parameters. That is
   `ω/(1−α−β)` under `unconditional` and `ω/(1−α)` under `guideline`, with the R2 guard.
2. It converts the target into the backcast that makes `arch`'s first recursion step land on it:
   `bc = (V0 − ω)/(α + β)`. When `α + β = 0`, the backcast is `V0` itself.
3. It calls `super().compute_variance(...)` with that backcast.

`arch`'s GARCH recursion sets `σ²[0] = ω + (α + β)·bc`, so `σ²[0] = V0(θ)` exactly. Under
`unconditional` this reduces to `bc = V0`. The initial variance then holds both during
maximum-likelihood estimation and in the final result.

**Rationale**:
- `ARCHModel._loglikelihood` and the result's conditional volatility both go through
  `volatility.compute_variance`. A parameter-dependent backcast therefore puts the guideline's
  initial value inside the likelihood, as FR-006 requires.
- Prototype evidence: for both conventions and both distributions, on 2,500 simulated returns,
  `conditional_volatility[0]² / V0(θ̂) − 1 = 0.0`. This is far below the 1e-6 limit in SC-004.
  Each fit took about 0.02 s.

**Alternatives considered**:
- `fit(backcast=<float>)`: the backcast is a constant during optimization, but `V0` depends on
  `θ`. Making them agree would need a fixed-point loop of refits. That is slower, may not
  converge, and only approaches SC-004.
- A hand-written likelihood with scipy: this reimplements `arch` and loses its constraints, its
  starting values and its standard errors. It also goes against CLAUDE.md ("Implement with
  `arch`").
- Keeping `arch`'s default exponential-smoothing backcast: it violates FR-005 and FR-006.

## R2. Stationarity constraint and the degenerate-denominator guard

**Decision**:
- Use `arch`'s built-in GARCH constraints, which are `ω > 0`, `α ≥ 0`, `β ≥ 0` and `α + β ≤ 1`.
  `arch` enforces them in the SLSQP optimizer.
- Because the constraint is `≤ 1` and not `< 1`, the override guards `V0(θ)`. When the
  denominator (`1−α−β`, or `1−α`) is below `init_denominator_tol` (config, default `1e-6`), or
  `V0` is non-finite or ≤ 0, `V0` falls back to the sample variance of the scaled training
  returns. That sample variance is stored on the volatility object at fit time.
- After fitting, the guard is evaluated once more at `θ̂`. If it triggers there, the fitted state
  sets `init_fallback = True` (FR-007).

**Rationale**:
- `GARCH(1,0,1).constraints()` returns `A = [[1,0,0],[0,1,0],[0,0,1],[0,−1,−1]]` with
  `b = [0,0,0,−1]`, which is `α + β ≤ 1`. The spec's "`α + β < 1`" is therefore met as `α + β ≤ 1`
  plus the guard.
- The prototype printed `RuntimeWarning: divide by zero` from `w/(1−a−b)`. That shows the
  optimizer does probe `α + β = 1` during the search, so the guard is needed inside the
  likelihood, not only after the fit.
- The fallback is a small pure function, `initial_variance(omega, alpha, beta, mode, tol,
  fallback)`, so a unit test can cover it directly (FR-007). This is necessary because a real fit
  almost never reaches the fallback.

**Alternatives considered**:
- Tightening the constraint to `α + β ≤ 1 − ε` by subclassing `constraints()`: possible, but it
  changes `arch`'s inference near the boundary. The guard is simpler and is enough.
- Rejecting fits near the boundary: this goes against Clarification Q1, under which such fits must
  succeed and report high persistence.

## R3. Numerical scaling

**Decision**: fit on `scale · r`, where `scale` comes from config (default `100`, so returns are
in percent). Map the estimates back to raw units:
- `μ = μ_s / scale`;
- `ω = ω_s / scale²`;
- `α`, `β` and `ν` are unchanged.

All later computation, including the forecast recursion, uses the raw-unit parameters. Outputs
are therefore in raw log-return or price units (FR-012).

**Rationale**: `arch` warns (`DataScaleWarning`) and its optimizer works poorly when the variance
is around 1e-4 (BTC) or 1e-5 (FX). Scaling by 100 is the standard fix. Prototype parameters at
scale 100 came out well conditioned, for example `ω_s ≈ 0.12`, `α ≈ 0.096` and `β ≈ 0.88`.

**Alternatives considered**: `rescale=True` in `arch_model`, which picks the scale automatically.
It is rejected because the scale would then depend on the data and would not come from config
(Principle V).

## R4. The forecast recursion is written in NumPy at fixed parameters

**Decision**: `predict` does not call `arch`. It runs the GARCH filter itself, at the fitted
raw-unit parameters `(μ, ω, α, β)`, over the visible returns. Write `φ = α + β`, and let `s1[t]`
be the one-step variance of day `t+1` given information up to day `t`.

- **Filter.**
  - When `r_t` is observed: `s1[t] = ω + α (r_t − μ)² + β σ²_t`, where `σ²_t = s1[t−1]`.
  - When `r_t` is missing (FR-013), it is replaced by its expectation: `s1[t] = ω + φ σ²_t`.
- **Start state.** The filter starts from the fitted state at the end of training: the last
  training variance and the last training residual (data-model `FittedGarchState`).
- **k-step variance from origin `o`.** This general form needs no long-run variance, so it holds
  even if `φ → 1`:

  `E[σ²_{o+k} | F_o] = ω·Σ_{j=0}^{k−2} φ^j + φ^{k−1}·s1[o]`

- **Origin.** For test position `i`, the origin is position `o = i − h`. When `o < 0`, the origin
  is a training row. The fitted state keeps the last `h` training values of `s1` and of the close,
  for those first `h` test rows.

**Rationale**:
- It gives exact, inspectable control of the information set (FR-008), and the perturbation
  leakage test then follows from the code's structure.
- `arch`'s `forecast(start=…)` would need the model rebuilt on train plus test data with fixed
  parameters, and it treats missing values differently.
- Cross-checks in the tests:
  - over the training window, the NumPy filter must reproduce `arch`'s `conditional_volatility`;
  - at the end of training, the k-step variances must match
    `res.forecast(horizon=h, method="analytic").variance / scale²`.

**Alternatives considered**: `arch` forecasting with `fix()` on the concatenated data. It is
rejected because the information set is harder to verify, and it creates a model per `predict`
call.

## R5. Output formulas by target

**Decision**. Let `q` be the two-sided quantile for `interval_level` under the configured
distribution (R6). Let `v_h(o) = E[σ²_{o+h} | F_o]`, and let `S_h(o) = Σ_{k=1}^{h} v_k(o)`, the
variance of the cumulative return.

| Target | `y_pred` | `sigma` | `lower` / `upper` |
|---|---|---|---|
| `log_return` | `μ` | `√v_h(o)` | `μ ∓ q·√v_h(o)` |
| `price` | `P_o·exp(h·μ)` (median; Clarification Q2) | `exp(m + S/2)·√(exp(S) − 1)`, with `m = ln P_o + h·μ` (log-normal standard deviation, in price units) | `P_o·exp(h·μ ∓ q·√S_h(o))` |

**Inputs**:
- **Return source.** When the frame has a `log_return` column, it is used for both targets. That
  column comes from feature 001, which already voids returns around non-positive closes.
  Otherwise the returns are computed from `close` as `diff(log(close))`.
- **Origin price `P_o`.** This is the last close at or before the origin that is finite and
  positive. If there is none, a `GarchForecastError` names the date. This handles the negative
  WTI close in April 2020 (fixture `cl_negative`).

**Rationale**: the formulas implement FR-009 and FR-010 directly. Using the log-normal standard
deviation gives `sigma` price units for the price target, as the spec's Assumptions state.

## R6. Innovation distribution and interval quantile

**Decision**:
- `dist: normal` gives `arch` `Normal()`, with `q = Φ⁻¹((1 + level)/2)`.
- `dist: t` gives `arch` `StudentsT()`. This is `arch`'s standardized t with unit variance and
  `ν` bounded above 2, as FR-011 requires. Here
  `q = t_ν⁻¹((1 + level)/2) · √((ν − 2)/ν)`.
- For the price target with `h > 1`, the same standardized-t quantile is applied to `√S_h`. This
  is an approximation, because sums of t innovations are not t-distributed and are closer to
  normal, so the price interval is slightly conservative. It is documented in the model docstring
  and the module docs.

**Rationale**:
- Prototype on 10 simulated Student-t series (`ν = 6`, n = 2,500): the estimates of `ν` ranged
  from 5.42 to 7.48, so a test tolerance of ±3 (FR-020) is safe.
- An exact multi-step t interval would need simulation, which is slow and random, for a small gain.

**Alternatives considered**: simulation-based intervals (rejected, too slow and random); normal
quantiles for `h > 1` under `dist: t` (rejected, inconsistent with the chosen distribution).

## R7. Errors, warnings and diagnostics

**Decision**: `src/models/garch.py` defines `GarchFitError(ValueError)` and
`GarchForecastError(ValueError)`. It does not touch the shared error module.

**Fit errors** (FR-017):
- **Too few observations.** Fewer than `min_train_obs` non-missing training returns. The default
  is 250, about one BTC year or one FX year. The message gives the number required and the number
  available.
- **Constant returns.** The sample standard deviation of the raw returns is below
  `min_return_std` (default `1.0e-10`).
- **Optimizer failure.** `res.convergence_flag != 0`. The message includes `arch`'s optimizer
  message.

**Warnings**: warnings raised during `fit` (`ConvergenceWarning`, `DataScaleWarning`,
`StartingValueWarning`) are captured with `warnings.catch_warnings(record=True)` and stored, as
strings, in `FittedGarchState.warnings` (FR-014). The `RuntimeWarning`s from the guarded division
are suppressed locally with `np.errstate`.

**Rationale**: the walk-forward runner (feature 002) already turns a fit exception into a run
error that names the fold. A clear exception class and message are all that is needed here.

## R8. Configuration file without touching shared code

**Decision**: add `configs/models/garch.yaml`. `src/models/garch.py` reads it with
`yaml.safe_load`, from `resolve_config_dir() / "models" / "garch.yaml"`. `resolve_config_dir` is
the existing public helper in `src/config.py`, which honours `INFO7374_CONFIG_DIR`. Values are
validated in the module, and invalid values raise `src.data.errors.ConfigError`, the existing
class.

Constructor keyword arguments override the file:
`GarchForecaster(target, horizon, init_variance="guideline")`. This also works with
`from_config(target, **hyperparams)`.

**Rationale**:
- CLAUDE.md says model features must not edit shared files, and the registry belongs to feature
  006.
- The test conftest copies all of `configs/` with `copytree`, so `configs/models/` reaches the
  temporary config directory automatically.
- Validating at construction means a bad option is rejected "when the model is built" (US3
  scenario 3), not later at fit.

**Alternatives considered**: a `GarchCfg` section in `src/config.py` (rejected, shared file, and
it would conflict with 004 and 005).

## R9. Determinism and performance

**Decision**: no randomness is involved. `arch`'s SLSQP fit is deterministic for identical inputs
and starting values. `fit` makes no use of `numpy.random`.

**Performance**: the prototype took about 0.02 s per fit on 2,500 observations, and the NumPy
filter in `predict` is O(n). Walk-forward over about 10 years of BTC (about 110 folds) costs
about 2–3 s, which is well inside SC-006. The full test module, including 10 seeded recovery
simulations, is estimated at under 20 s (SC-007).

## R10. Dependencies

**Decision**: add `arch>=7.0` and `scipy>=1.11` to `requirements.txt`.
- Verified on 9.0.0. Version 7.0 is the floor for numpy 2 support.
- `scipy` is already pulled in by `arch`, but it is listed explicitly because the module imports
  `scipy.stats` for the quantiles.

Feature 005 will add `torch` to the same file. Merge conflicts there are expected and resolved by
hand (CLAUDE.md).

## R11. Pre-existing blocker: the data layer is not under version control

**Finding**: `.gitignore` contains `data/`, which matches **every** directory named `data`, not
only the top-level cache.
- As a result, `src/data/` (loader, cleaning, holdout, errors, transforms, …) and `tests/data/`
  were never committed, and `git ls-files src/data` is empty.
- They exist only, untracked, in the main checkout. This worktree, and any fresh clone, cannot
  import `src.models.base`, because it imports `src.data.errors`.

**Decision**: this has to be fixed before `/speckit-implement`. The fix is to anchor the pattern
as `/data/` in `.gitignore` and commit `src/data/` and `tests/data/`.
- It touches a shared file and recovers feature 001's code, so it belongs on `main`, as a small
  separate fix PR, merged before this feature's implementation. It does not belong in this
  feature's diff.
- The plan lists it as prerequisite P0. Tasks for this feature assume that PR is merged and the
  worktree is rebased onto it.
