# Implementation Plan: Direction Classifier

**Branch**: `010-direction-classifier` | **Date**: 2026-12-01 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `specs/010-direction-classifier/spec.md`

## Summary

This feature adds a softmax three-class (down / flat / up) **direction classifier**, built on the
RNN and LSTM cells of 005, together with the pieces that make it useful:

- **Labels.** Each label is the h-step cumulative log return, classified against a flat band of
  `k · σ_train · √h`. Both σ and the labels come from the training window only.
- **Contract.** Classifiers follow their own contract, `DirectionClassifier`, which returns
  probabilities plus a class. The forecaster schema stays unchanged (constitution III).
- **Validation.** A parallel walk-forward runner reuses 002's fold plans. It scores accuracy,
  balanced accuracy, macro-F1, log loss and the confusion matrix against majority and persistence
  baselines, and supports gated final-holdout evaluation.
- **Trading.** Classes become long/flat/short directions and go through the 007 engine's existing
  direction-to-ledger path, so timing, sleeves, costs and buy-and-hold are shared code. The dead
  band is skipped, and a new `min_confidence` setting filters weak calls.
- **App.** The classifiers join the registry and the sidebar Model list. For a classifier run,
  the Forecast tab shows only classification scores, the Backtest tab works as it does for
  forecasters, and the Compare-models leaderboard gets classifier rows. Error metrics that do not
  apply show "n/a" there, and directional accuracy follows FR-021a.

The 005 regressors are not modified (FR-007). The design is in [research.md](./research.md).

## Technical Context

**Language/Version**: Python 3.11+

**Primary Dependencies**: PyTorch (`nn.RNN`, `nn.LSTM`, `CrossEntropyLoss`), NumPy, pandas,
Streamlit and Plotly. It reuses `src.models.sequence`, `src.data.transforms.StandardScaler`,
`src.validation` (folds and errors) and `src.strategy` (engine). **No new dependency**: the
metrics are written in NumPy rather than taken from scikit-learn (R3, R6).

**Storage**: none. There is the `final_eval_log` JSON-lines file (existing) and Streamlit
`session_state` for app results.

**Testing**: pytest, offline, on synthetic and fixture data. Networks are tiny (R10). The
statistical SC-001 test is marked `@pytest.mark.slow`. Page tests use `AppTest`.

**Target Platform**: a local macOS/Linux laptop, CPU only.

**Project Type**: a single-project Python library plus a Streamlit page.

**Performance Goals**:
- The fast classifier tests add ≤ about 30 s (SC-006).
- A classifier walk-forward run costs about the same as the 005 regressor of the same size.
- Backtest recomputes after a knob change take < 1 s (no refit).

**Constraints**:
- Leakage rules (constitution II): labels and the band come from the training window only, the
  purge gap is ≥ h, and fills happen at t+1.
- Float64 and deterministic results.
- Every number comes from YAML.

**Scale/Scope**: 11 assets, 2 new model keys and h ∈ {1, 5, 10}.

## Constitution Check

*GATE: checked before Phase 0, re-checked after Phase 1 design.*

| Principle | Gate | Pre | Post-design |
|-----------|------|-----|-------------|
| I. Guideline fidelity | The 4 required families and both targets are untouched, and so are all 11 assets and the UI inputs. The classifier is additive. | PASS | PASS. The registry adds keys without changing existing entries, and the forecaster pages are unchanged (an AppTest regression test). |
| II. Leakage & holdout (NN) | Train-window-only band and labels; chronological, purged early stopping; purge gap ≥ h; t+1 fills; no holdout access. | PASS | PASS. Labels come from `make_samples` (t ≤ n−h−1). The band is fitted per fold. The conformance check includes a perturbation probe. `check_classifier_walk_forward_leakage` and a strategy leakage test are added. `final_classification` reuses the gating and the log. |
| III. Unified interface (NN) | The forecaster schema is not widened. Softmax appears only in the explicit direction extension. Consumers use a declared contract. | PASS (after amendment) | PASS under constitution 2.1.0 §III, direction-classification clause. `DirectionClassifier` is the declared classifier contract: columns `p_down/p_flat/p_up/y_class`, the same information-set rule, and `check_classifier_conformance` with a perturbation probe. `BaseForecaster` and `ALLOWED_COLUMNS` are unchanged, and consumers reach classifiers only via the registry, `ClassificationResult` and `run_class_backtest`. (`/speckit-analyze` C1 found that 2.0.1 had no such clause; the amendment was made before implementation.) |
| IV. Costs (NN) | Every backtest charges costs and reports gross and net. | PASS | PASS. Class runs go through the shared `_run_directions` with `cost_per_side`, and the UI still requires cost > 0. |
| V. Reproducibility & config (NN) | Seeds and all values come from YAML; annualization comes from the calendar. | PASS | PASS. `rnn_dir.yaml`/`lstm_dir.yaml` hold `band_k`, `class_weighting` and `collapse_share`; `min_confidence` is in `backtest.yaml`; the UI bounds are in `app.yaml`. |
| VI. Logic in `src/` | No notebook logic. | PASS | PASS |
| VII. Tests & leakage tests (NN) | Every new module has tests, plus leakage tests and recovery of known structure on simulated processes. | PASS | PASS. There is a test module for each new module (see the contracts). SC-001 uses simulated regime and random-walk data. Classifier conformance and walk-forward leakage are tested, as are signal leakage at t and the existing 005–008 suites, unedited. |
| Quality gates | `pytest -m "not network"` green; reported metrics labelled with asset, dates, target, horizon, scheme and evaluation. | PASS | PASS. Classifier reports carry `target: direction`, `band_k`, the per-fold bands, the scheme and the evaluation (FR-014). |

No violations, so Complexity Tracking is empty.

## Project Structure

### Documentation (this feature)

```text
specs/010-direction-classifier/
├── plan.md                          # this file
├── research.md                      # Phase 0: R1–R10
├── data-model.md                    # Phase 1
├── quickstart.md                    # Phase 1
├── contracts/
│   ├── classifier.md                # DirectionClassifier, labels, band, conformance
│   ├── classification_validation.md # walk-forward, metrics, final eval, leakage check
│   ├── strategy_signals.md          # class_directions, run_class_backtest, min_confidence
│   ├── app_ui.md                    # registry, service, backtesting, page
│   └── config_schema.md             # rnn_dir/lstm_dir.yaml, backtest.yaml, app.yaml
├── checklists/requirements.md
└── tasks.md                         # Phase 2 (/speckit-tasks)
```

### Source Code (repository root)

```text
configs/
├── models/rnn_dir.yaml                      # NEW
├── models/lstm_dir.yaml                     # NEW
├── backtest.yaml                            # + min_confidence
└── app.yaml                                 # + slow_models, backtest_ui.max_min_confidence / min_confidence_step

src/models/
├── direction.py                             # NEW: DirectionConfig, DirectionClassifier, RecurrentDirectionClassifier,
│                                            #      RNN/LSTMDirectionClassifier, flat_band, direction_labels,
│                                            #      check_classifier_conformance
└── registry.py                              # + kind, rnn_dir, lstm_dir, selectable(kind)

src/validation/
├── classification.py                        # NEW: walk_forward_classifier, ClassificationResult
├── classification_metrics.py                # NEW: classification_metrics, confusion_matrix
├── final_eval.py                            # + final_classification (shared helpers extracted)
├── leakage.py                               # + check_classifier_walk_forward_leakage
└── __init__.py                              # exports

src/strategy/
├── settings.py                              # + min_confidence
├── signals.py                               # + class_directions
├── engine.py                                # _run_directions split out; + run_class_backtest; backtest() dispatch
├── results.py                               # BacktestDescription + signal_source, min_confidence, dead_band_used
└── __init__.py                              # exports

src/app/
├── service.py                               # RunRequest normalisation, ScoredClassification, run_classified, run() branch
├── report.py                                # classifier report and CSV
├── backtesting.py                           # min_confidence knob, dispatch, comparison and leaderboard columns
├── settings.py                              # backtest_ui new keys
└── streamlit_app.py                         # render_classification, target caption, knob, compare default

tests/
├── models/_direction_sim.py                 # NEW: regime-drift and random-walk simulators
├── models/test_direction.py                 # NEW
├── models/test_direction_config.py          # NEW
├── models/test_direction_conformance.py     # NEW
├── models/test_direction_slow.py            # NEW (@slow, SC-001)
├── models/test_registry.py                  # + classifier entries
├── validation/test_classification.py        # NEW
├── validation/test_classification_metrics.py# NEW
├── validation/test_final_eval.py            # + final_classification
├── strategy/test_signals.py, test_engine.py, test_leakage.py, test_compare.py, test_settings.py, test_export.py  # +
└── app/conftest.py (TINY += rnn_dir, lstm_dir), test_service.py, test_report.py, test_backtesting.py,
    test_settings.py, test_streamlit_app.py  # +
```

**Structure Decision**: this is the existing single-project layout. The classifier sits next to
the forecasters in `src/models/`, its evaluation in `src/validation/`, its signal path in
`src/strategy/` and its UI wiring in `src/app/`, each mirrored under `tests/` (constitution VII).

## Implementation Order (for `/speckit-tasks`)

1. **Config + model (US1 core)**: `rnn_dir.yaml`/`lstm_dir.yaml`, `direction.py`, the model tests
   and conformance. *Checkpoint*: both classifiers pass conformance for h ∈ {1, 5, 10}, and the
   005 tests are unchanged.
2. **Validation (US1)**: the metrics, `walk_forward_classifier`, the baselines, the leakage
   check and `final_classification`. *Checkpoint*: US1 is testable on its own.
3. **Strategy (US2)**: `min_confidence`, `class_directions`, the `_run_directions` split,
   `run_class_backtest`, the `backtest()` dispatch and the description fields. *Checkpoint*: the
   SC-004 equivalence passes, and the 007 suite is green.
4. **Comparison (US3)**: mixed `backtest_comparison`, the comparison table with NaN error
   columns, and dir_acc per FR-021a.
5. **App (US4)**: the registry, service, report, backtesting knobs and leaderboard, the page and
   the AppTest tests. *Checkpoint*: quickstart §3 passes by hand.
6. **Polish**: the `@slow` SC-001 test, the CLAUDE.md roadmap status and architecture notes, and
   the `pytest --durations` check for SC-006.

## Complexity Tracking

No constitution violations to justify.
