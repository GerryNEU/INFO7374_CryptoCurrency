# Implementation Plan: RNN and LSTM Forecasters

**Branch**: `005-rnn-lstm-forecasters` | **Date**: 2026-12-01 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `specs/005-rnn-lstm-forecasters/spec.md`

## Summary

This feature adds two contract-conforming forecasters, `rnn` and `lstm`, in PyTorch (CPU,
float64). They share one code path, and only the recurrent cell differs.

1. **Windowing.** `src/models/sequence.py` is NumPy only. It turns the asset's own log returns
   into windows of `L` past returns. The target is `r[t+h]` for the log-return target and
   `Σ r[t+1..t+h]` for the price target. It then splits samples chronologically into a fit
   portion, a purge of `2h − 1` samples and an early-stopping validation tail, so that the
   targets are separated by at least `h` rows (R3, R6).
2. **Scaling and training.** `src/models/recurrent.py` fits the existing
   `src.data.transforms.StandardScaler` on the fit portion only (R7). It trains with Adam and
   MSE on chronological, unshuffled batches, with gradient clipping and early stopping that
   restores the best epoch (R8).
3. **Uncertainty and diagnostics.** After training, the model computes `σ_r` from the
   validation errors and the collapse flag (R9, R10).
4. **Prediction.** The model stores a tail of `L + h` training rows. For test position `i` it
   uses only that tail plus test rows `≤ i − h` (R4). Price forecasts are rebuilt as
   `anchor · exp(r̂)`, and intervals are `anchor · exp(r̂ ∓ zσ_r)` (R9).
5. **Configuration and tests.** Hyperparameters live in `configs/models/{rnn,lstm}.yaml` (R11).
   Fast tests use tiny overrides and finish in under 5 s each. Full-training tests are marked
   `slow` (R12).

**Blocking prerequisite (R0):** `src/data/` is untracked because `.gitignore` has `data/`. Fix
it on `main` first (T001).

## Technical Context

**Language/Version**: Python 3.12 (the existing `.venv` in the main checkout; this worktree
needs its own venv or a symlink).

**Primary Dependencies**:
- **New**: `torch>=2.2`, the CPU wheel. The constitution names PyTorch for RNN and LSTM.
- **Reused**: pandas and numpy, `src.config`, `src.seed`, `src.models.base`,
  `src.data.transforms.StandardScaler`, `src.data.errors`, and `src.validation` (tests only).
- The normal quantile comes from the standard library (`statistics.NormalDist`), so scipy is not
  needed.

**Storage**: new YAML files `configs/models/rnn.yaml` and `configs/models/lstm.yaml`. Fitted
models live in memory only, with no checkpoints.

**Testing**: pytest.
- Fast tests use tiny overrides (1 layer, 4 units, 3 epochs, `L = 5`, about 200 synthetic rows).
  Each one must finish in under 5 s, enforced by a `conftest` timing guard.
- Full-training tests are marked `@pytest.mark.slow` and excluded by default (R12).

**Target Platform**: macOS and Linux laptop, CPU only.

**Project Type**: a single Python library under `src/`.

**Performance Goals**:
- Fast tests: under 5 s each, and under 60 s for the whole feature suite without `slow` tests
  (SC-005, SC-006).
- Production training (`max_epochs = 200` with early stopping) has no time target, as you
  decided.

**Constraints**:
- Bit-identical forecasts for the same seed.
- Perturbation-leakage tolerance of 1e-12.
- No softmax.
- No model-specific output columns.
- No edits to `src/config.py`, which is a shared file.

**Scale/Scope**:
- Series of up to about 5.5k rows; training windows of about 365–2,000 rows.
- 2 models × 2 targets × 3 horizons.

All Technical Context items are resolved. See [research.md](./research.md), R0–R13.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | Gate | Pre-design | Post-design |
|---|---|---|---|
| I. Guideline Fidelity | RNN and LSTM for both targets; every asset | ✅ FR-001, FR-002, FR-007, FR-008 | ✅ `nn.RNN(tanh)` and `nn.LSTM` match the guideline's equations (R2), verified by an equation test. Inputs are univariate returns, so the models work for every asset and calendar. |
| II. Leakage Prevention (NN) | Train-only transforms; chronological; no future rows | ✅ FR-005, FR-013–017 | ✅ Scalers are fit on the fit portion only (R7). Samples are never shuffled (R8). The purge of `2h − 1` samples gives a target gap of at least `h` (R6). `predict` uses the tail plus rows `≤ i − h` (R4). The holdout is untouched because no data is loaded here. |
| III. Unified Interface (NN) | `fit`/`predict`, the schema, linear output with MSE | ✅ FR-004, FR-009 | ✅ Subclasses `BaseForecaster`. The output is `y_pred`, `sigma`, `lower` and `upper` through `_finalize_output`. Training diagnostics go in `.summary`, not in `predict` columns. The head is `nn.Linear` and the loss is MSE. The price target is rebuilt from returns, as the constitution requires for return-native models. |
| IV. Transaction Costs (NN) | Backtests charge costs | N/A | N/A (no backtest) |
| V. Reproducibility & Config (NN) | Seed from config; hyperparameters in YAML | ✅ FR-021–023 | ✅ `configs/models/*.yaml`, with no hyperparameter literals in code (R11). `fit` seeds from `experiment.seed`. CPU and float64 with deterministic algorithms (R1, R8). |
| VI. Logic in `src/` | No notebook logic | ✅ | ✅ Everything is in `src/models/`. The quickstart only calls the API. |
| VII. Tests & Leakage Tests (NN) | One test module per source module; leakage tests; tiny, fast NN tests; known-process recovery | ✅ | ✅ There are `tests/models/test_{sequence,recurrent,rnn,lstm}.py`. Leakage tests cover windowing, the split gap, scaler isolation and conformance perturbation. Known-process recovery is the AR(1) accuracy check (`slow`). Fast tests use tiny networks on CPU. |

**Result**: PASS. Two shared files are touched: `requirements.txt` (expected under CLAUDE.md) and
`pyproject.toml` (the `slow` marker). Neither is a constitution violation. Both are noted in
Complexity Tracking for merge awareness.

## Project Structure

### Documentation (this feature)

```text
specs/005-rnn-lstm-forecasters/
├── plan.md              # This file
├── research.md          # Phase 0: R0–R13
├── data-model.md        # Phase 1
├── quickstart.md        # Phase 1
├── contracts/
│   ├── recurrent_api.md # public API, behaviour, test obligations
│   └── config_schema.md # configs/models/{rnn,lstm}.yaml + pyproject/requirements changes
├── checklists/requirements.md
└── tasks.md             # Phase 2 (/speckit-tasks)
```

### Source Code (repository root)

```text
configs/models/
├── rnn.yaml                    # new
└── lstm.yaml                   # new
src/models/
├── base.py                     # unchanged (feature 001)
├── naive.py                    # unchanged
├── sequence.py                 # new: make_samples, split_samples, prediction_windows (NumPy)
├── recurrent.py                # new: RecurrentConfig, TrainingSummary, RecurrentForecaster, trainer
├── rnn.py                      # new: RNNForecaster (nn.RNN tanh + Linear)
└── lstm.py                     # new: LSTMForecaster (nn.LSTM + Linear)
tests/models/
├── conftest.py                 # new: tiny-config fixture, AR(1) generator, 5 s guard for fast tests
├── test_sequence.py            # windowing + split leakage tests
├── test_recurrent.py           # config, scaler isolation, σ/bounds, collapse, reproducibility
├── test_rnn.py                 # equation test, conformance ×6, slow AR(1)/coverage
├── test_lstm.py                # equation test, conformance ×6, slow AR(1)/coverage
└── test_recurrent_walkforward.py  # slow: compare_models vs naive on a price series
pyproject.toml                  # + slow marker, addopts excludes slow
requirements.txt                # + torch>=2.2
.gitignore                      # T001 (on main): data/ → /data/
```

**Structure Decision**: this follows the existing single-library layout. The shared recurrent
logic lives in `recurrent.py`, and `rnn.py`/`lstm.py` are thin subclasses, matching the file
names in CLAUDE.md (R13). No registry or UI changes are made here; those belong to feature 006.

## Complexity Tracking

No constitution violations. Shared-file edits are listed for merge awareness:

| Shared file | Change | Why needed | Simpler alternative rejected because |
|---|---|---|---|
| `requirements.txt` | `+ torch>=2.2` | PyTorch is required for RNN/LSTM | No other option; the conflict with 003's `arch` is expected (CLAUDE.md) |
| `pyproject.toml` | `slow` marker; `addopts` excludes slow | SC-005/SC-006: full training must not run in the default suite | `pytest-timeout` or custom flags add a dependency or are non-standard |
| `.gitignore` | `data/` → `/data/` (separate PR on `main`) | `src/data/` is untracked, so the branch cannot import `src.models.base` | Copying `src/data/` per branch causes add/add conflicts with 003 and 004 |
