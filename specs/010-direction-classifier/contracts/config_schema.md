# Contract: Configuration (010)

Every value below lives in `configs/`, never as a literal in code (constitution V).

## `configs/models/rnn_dir.yaml` and `configs/models/lstm_dir.yaml` (new)

```yaml
# Direction classifier (spec 010). Seed and horizon come from experiment.yaml.
architecture:
  n_layers: 2            # 1..3
  hidden_size: 16
  dropout: 0.0
inputs:
  window: 20             # past log returns per sample
training:
  learning_rate: 0.001
  batch_size: 32         # chronological, never shuffled
  max_epochs: 200
  patience: 10
  min_delta: 0.0
  grad_clip: 1.0         # null disables
  val_fraction: 0.15     # chronological tail of the training window
  min_fit_samples: 32
  class_weighting: inverse_frequency   # inverse_frequency | none
labels:
  band_k: 0.25           # flat band = band_k × σ_train × √h; [0, 5]
diagnostics:
  collapse_share: 0.95   # flag when one class gets ≥ this share of predictions; (1/3, 1]
```

Validation:
- An unknown section or key, a missing key, or an out-of-range value raises `ConfigError`
  naming `models/<name>.yaml: <section>.<key>`.

## `configs/backtest.yaml` (one key added)

```yaml
min_confidence: 0.0           # class signals only: flat when max class probability < this; [0, 1)
```

## `configs/app.yaml` (changed)

```yaml
slow_models: [rnn, lstm, rnn_dir, lstm_dir]
backtest_ui:
  # ... existing keys ...
  max_min_confidence: 0.95    # must be >= backtest.yaml min_confidence and < 1
  min_confidence_step: 0.05   # must be <= max_min_confidence
```

## Tests

`tests/models/test_direction_config.py`, `tests/strategy/test_settings.py` and
`tests/app/test_settings.py` check that:
- the defaults load;
- every bound is enforced;
- the temp config in `tests/conftest.py` gets the new files and keys.
