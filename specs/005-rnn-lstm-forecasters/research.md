# Phase 0 Research: RNN and LSTM Forecasters

Each entry is recorded as **Decision**, then **Rationale**, then **Alternatives considered**.
Notation:

- `L` is the input window length, `h` the horizon and `r_t` the log return at row `t`.
- "Combined history" means the stored training tail followed by `test_df`.
- The decision time for test position `i` is the combined-history row of test position `i − h`.

## R0. Blocking prerequisite: `src/data/` is not tracked by git

- **Finding**: the `.gitignore` line `data/` matches every directory named `data`, so it also
  matches `src/data/`. `git ls-tree main` has no `src/data/` files. Those files exist only in the
  main checkout, so a fresh worktree or clone cannot import `src.models.base`, which imports
  `src.data.errors`.
- **Decision**: before any work on this feature, change the rule to `/data/`, which anchors it at
  the repository root, and commit `src/data/` from the main checkout. Do this in a small separate
  PR to `main`, then merge `main` into this branch. This is task T001 and blocks everything else.
- **Rationale**: this feature depends on `src.data.transforms.StandardScaler` and
  `src.data.errors`. Making the fix on `main` avoids three model branches (003, 004 and 005) each
  committing the same files and conflicting.
- **Alternatives considered**: copying `src/data/` into this branch only was rejected because it
  would cause add/add merge conflicts with 003 and 004. Force-adding with `git add -f` was
  rejected because it leaves the bad ignore rule in place.

## R1. Library: PyTorch on CPU, float64

- **Decision**: add `torch>=2.2` to `requirements.txt`. Install the CPU wheel. All tensors and
  parameters use `float64`. Training and inference run on `torch.device("cpu")` only (FR-020).
- **Rationale**:
  - The constitution names PyTorch for RNN and LSTM.
  - Using float64 keeps the conformance perturbation check exact (`|Δ| ≤ 1e-12`). A row's
    forecast never depends on other rows of the batch. With networks of about 16 units, float64
    costs very little.
  - Running on CPU only avoids GPU nondeterminism (SC-004).
- **Alternatives considered**:
  - A NumPy implementation was rejected: it would need hand-written backpropagation through time.
  - Keras/TensorFlow was rejected: the constitution names PyTorch.
  - float32 was rejected: last-digit differences across batch layouts would make the 1e-12
    leakage tolerance fragile.

## R2. Architecture matches the guideline equations

- **Decision**:
  - The RNN is `torch.nn.RNN(nonlinearity="tanh", num_layers=n_layers, hidden_size=H)`.
  - The LSTM is `torch.nn.LSTM(num_layers=n_layers, hidden_size=H)`.
  - Both use `batch_first=True` and `input_size=1`.
  - The head is `torch.nn.Linear(H, 1)` applied to the top layer's hidden state at the last time
    step.
  - `dropout` between stacked layers is configurable, with a default of `0.0`. It is active only
    in training.
- **Rationale**:
  - `nn.RNN` computes `h_t = tanh(W_ih x_t + b_ih + W_hh h_{t−1} + b_hh)`, which is the
    guideline's `a(t) = b + W h(t−1) + U x(t)` with `b = b_ih + b_hh` (FR-007).
  - `nn.LSTM` implements exactly the gates, `c(t) = f∘c(t−1) + i∘C̃(t)` and
    `h(t) = o∘tanh(c(t))` (FR-008).
  - The linear head is `o(t) = c + V h(t)` or `y(t) = h(t) W_y + b_y`, so the output is linear and
    there is no softmax (FR-009).
- **Alternatives considered**: hand-written cells were rejected because they are slower, add
  more code to test, and are mathematically identical. Using every time step's output
  (sequence-to-sequence) was rejected because the target is one value per window.

## R3. Inputs and targets

- **Decision**:
  - **Input series**: `r = df["log_return"]` when that column exists. Otherwise it is
    `log(close).diff()`. Non-positive closes give NaN. All other columns are ignored (FR-010).
  - **Training sample** with decision row `t` (`t ≥ L − 1`):
    - inputs `x = r[t−L+1 .. t]`;
    - target `y = Σ r[t+1 .. t+h]` for the price target, or `y = r[t+h]` for the log-return
      target (FR-011).
  - A sample is dropped if any target term is NaN, or if the target reaches past the end of the
    training window. Dropped counts go into `TrainingSummary.dropped_samples`.
- **Rationale**:
  - Using the same input for both targets gives one windowing code path.
  - The log-return target scores `y_pred[i]` against `log_return[i]`, so the network learns the
    single return `h` bars ahead.
  - The price target rebuilds `close[i] = close[i−h] · exp(Σ r[i−h+1..i])`, so the network
    learns the cumulative return.
- **Alternatives considered**: one cumulative-return network for both targets, with the
  log-return forecast taken as `Σ/h`, was rejected because it optimizes the wrong loss for the
  scored quantity.

## R4. Prediction-time history (first test rows)

- **Decision**: at the end of `fit`, store the last `L + h` rows of `r` and of `close` from
  `train_df` as `history_tail`. In `predict`, build the combined history `history_tail ++ test_df`
  and compute `r` on it. If `close` is used for `r`, it is recomputed across the seam.
  - For test position `i`, the decision row is `d = len(tail) + i − h`.
  - Inputs are `r[d−L+1 .. d]`.
  - The price anchor is the most recent row `≤ d` with a finite positive `close`.
  - `predict` assumes `test_df` starts right after `train_df`. This holds in walk-forward, where
    purge rows come first, and in `check_conformance`.
- **Rationale**: this meets FR-005 and the "History for the first test rows" edge case. Every
  value used at position `i` comes from the stored training tail or from test rows `≤ i − h`. The
  perturbation test changes rows from `i − h + 1` onward, so it cannot affect the forecast.
- **Alternatives considered**: returning NaN for the first `L + h` test rows was rejected because
  002 treats a NaN forecast as a failed fold. Keeping all of `train_df` was rejected because the
  `L + h` tail is enough and keeps fitted models small to deepcopy.

## R5. Missing inputs

- **Decision**: input windows are scaled first. Any NaN left after scaling is replaced by `0.0`,
  which is the training mean in the original units.
- **Rationale**: this follows the spec's edge case ("treated as no change (0) after scaling"). It
  keeps a forecast for every row, as 002 requires. For returns the training mean is about 0, so
  the difference from a raw-zero fill is negligible.
- **Alternatives considered**: forward-filling returns was rejected because it would invent
  momentum. Dropping the forecast row was rejected because 002 fails the fold.

## R6. Fit portion, purge and validation slice (early stopping)

- **Decision**:
  - Order the `N` valid samples by decision row.
  - The validation slice is the last `n_val = max(2, ceil(val_fraction · N))` samples (FR-016).
  - The fit portion is every sample whose decision row is `≤ t_v − 2h`, where `t_v` is the first
    validation decision row.
  - The `2h − 1` samples in between are purged.
  - If the fit portion has fewer than `min_fit_samples` samples (config, default 32), `fit` raises
    `TrainingWindowTooShortError`. So does a validation slice with fewer than 2 samples (FR-026).
    The error states rows needed against rows given.
- **Rationale**: a fit sample's target covers rows `t+1 .. t+h`, and a validation sample's covers
  `t_v+1 .. t_v+h`. The number of rows strictly between them is `t_v − t − h`. Requiring
  `≥ h` gives `t ≤ t_v − 2h`, which is spec US3 scenario 3 taken literally. With `h ≤ 10`, this
  costs at most 19 samples.
- **Rows needed**: `L + 2h + n_val + min_fit_samples` (approximately). The error message prints
  the exact figure computed from the same formula.
- **Alternatives considered**: a purge of `h` samples was rejected because it gives target
  windows that touch, not a gap of `h` rows. Random validation sampling is forbidden by FR-016.

## R7. Scaling

- **Decision**: reuse `src.data.transforms.StandardScaler` twice:
  - `x_scaler` is fit on `r` over the rows covered by fit-portion input windows, from row `0` to
    the last fit decision row.
  - `y_scaler` is fit on the fit-portion targets.
  - Both are reused, never refit, for the validation slice and for `predict`. Forecasts are
    turned back into original units with `ŷ = μ_y + σ_y · ŷ_scaled` (FR-014).
  - A zero spread becomes 1, which the existing scaler already does for constant series.
- **Rationale**: the constitution requires transforms from `src/data/transforms.py` fit on the
  training window. Excluding the validation slice makes the early-stopping loss honest too
  (FR-015).
- **Alternatives considered**: no target scaling was rejected because return targets around
  1e-2 make MSE gradients tiny. A min-max scaler was rejected because it is sensitive to the
  extreme returns that BTC has.

## R8. Trainer

- **Decision**:
  - Adam (`lr`), MSE loss, mini-batches of `batch_size` in chronological order with no shuffle
    (FR-017), and gradient-norm clipping (`grad_clip`, default 1.0).
  - Each epoch: train on the fit portion, then compute the validation MSE in `eval()` mode with
    `no_grad`.
  - Keep a deep copy of the `state_dict` from the best validation epoch. Stop after `patience`
    epochs with no improvement greater than `min_delta`, or at `max_epochs`. Restore the best
    weights (FR-018).
  - A non-finite loss raises `TrainingDivergedError(epoch=…)` (edge case).
  - `fit` seeds `torch.manual_seed(seed)` and NumPy itself from `seed`, which defaults to
    `experiment.seed`. A model fitted on its own and one fitted through the 002 runner are
    therefore equally reproducible (FR-023, SC-004).
  - `torch.use_deterministic_algorithms(True)` is turned on only inside `fit`/`predict` (context
    manager) and restored afterwards.
- **Rationale**: these are standard settings for small recurrent regressors. Clipping prevents
  the exploding gradients that RNNs are known for. Restoring the best epoch matches the spec's
  edge case "No early stopping triggered".
- **Alternatives considered**: a learning-rate scheduler was left out of v1 as unnecessary.
  Weight averaging and seed ensembles were left out because they are not required, and
  ensembles multiply training cost.

## R9. Uncertainty: residual spread `σ_r`

- **Decision**:
  - After restoring the best weights, compute `σ_r = sqrt(mean((ŷ_val − y_val)²))` in original
    units. That is the single log return for the log-return target and the `h`-bar cumulative
    return for the price target (FR-026).
  - `z = NormalDist().inv_cdf(0.5 + interval_level/2)`, from the standard library's
    `statistics` module.
  - Log-return target: `sigma = σ_r`, `lower/upper = ŷ ∓ z·σ_r` (FR-027).
  - Price target: `y_pred = A·exp(r̂)`, `lower/upper = A·exp(r̂ ∓ z·σ_r)` and
    `sigma = y_pred·σ_r` (FR-028).
- **Rationale**: the error spread on the validation slice is out of sample with respect to the
  weights, and the result is deterministic. `NormalDist` avoids adding scipy.
- **Alternatives considered**: Monte Carlo dropout and the `σ` of a Gaussian output head were
  rejected (Clarification Q2). A conformal quantile of absolute errors was rejected for now: it
  is distribution-free, but with only about 50 validation samples, the 95% quantile is noisy.

## R10. Collapse flag

- **Decision**: `ratio = std(ŷ_val) / std(y_val)`, with `ddof=0` and `ratio = 0` when
  `std(y_val) = 0`. `collapsed = ratio < collapse_threshold` (default 0.10). Both values are
  stored in `TrainingSummary` (FR-029).
- **Rationale**: this is cheap and uses data `fit` already has. It is unit-free, so one
  threshold works for every asset and target.
- **Alternatives considered**: comparing with the always-zero forecast's MSE was rejected because
  it mixes collapse with lack of skill.

## R11. Configuration: one YAML file per model, loaded inside `src/models/`

- **Decision**:
  - Add `configs/models/rnn.yaml` and `configs/models/lstm.yaml`, which share one schema
    (contracts/config_schema.md).
  - `src/models/recurrent.py` reads them through `src.config.resolve_config_dir()` and
    `src.config._read`-style validation. `ConfigError` names the file and key.
  - `src/config.py` is **not** edited (CLAUDE.md: model features do not touch shared files). The
    `TmpConfig` test fixture already copies `configs/` recursively, so tests get the model files
    too.
  - Precedence: constructor kwargs > model YAML > code defaults. There are no code defaults for
    hyperparameters, so a missing key is a `ConfigError`.
  - `seed` comes from `experiment.yaml` unless overridden.
- **Rationale**: Constitution V and FR-021/FR-022. Each model branch owns its own file, so
  merges stay conflict-free.
- **Alternatives considered**: adding `models` to the central `Config` dataclass was rejected
  because it would edit a shared file and conflict with 003 and 004.

## R12. Test speed: fast tests vs `slow` tests

- **Decision**:
  - Register a `slow` marker in `pyproject.toml` and change `addopts` to
    `-m 'not network and not slow'`.
  - Fast tests pass a tiny configuration explicitly, through constructor overrides or a
    test-only YAML written by `TmpConfig`: `n_layers=1`, `hidden_size=4`, `max_epochs=3`,
    `window=5`, about 200 synthetic rows. Each one must finish in under 5 s (SC-005). A
    `conftest` timing guard fails any unmarked test in `tests/models/test_rnn*`/`test_lstm*`/
    `test_recurrent*`/`test_sequence*` that exceeds 5 s.
  - Full-training tests (SC-002 accuracy against AR(1), SC-008 interval coverage, the
    walk-forward naive comparison for SC-007) use the production YAML. They are marked
    `@pytest.mark.slow` and have no time limit.
  - Production defaults stay `max_epochs: 200`, `patience: 10`.
- **Rationale**: this is the user's revision of SC-005/SC-006. Speed limits for tests do not
  change production defaults.
- **Alternatives considered**: `pytest-timeout` was rejected because it would add a dependency for
  one guard that a ~10-line `conftest` hook can do.
- **Shared-file note**: `pyproject.toml` is a shared file. The change is one marker line plus
  `addopts`. Expect a trivial merge with any other branch that adds markers.

## R13. Shared module layout

- **Decision**:
  - `src/models/sequence.py` holds windowing and the split, with no torch (FR-013).
  - `src/models/recurrent.py` holds the abstract `RecurrentForecaster` (config, scaler, trainer,
    predict, σ, collapse) and `TrainingSummary`.
  - `src/models/rnn.py` holds `RNNForecaster`, and `src/models/lstm.py` holds `LSTMForecaster`.
    Each is a thin subclass that only builds its `nn.Module`.
- **Rationale**: one code path for everything except the cell type, so both models get the same
  leakage guarantees. Windowing stays NumPy-only and fast to test.
- **Alternatives considered**: putting everything in one `rnn_lstm.py` was rejected because
  CLAUDE.md lists `rnn.py` and `lstm.py`, and the UI registry in feature 006 imports them by file.
