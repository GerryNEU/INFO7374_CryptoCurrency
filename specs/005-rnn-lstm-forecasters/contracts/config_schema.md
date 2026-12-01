# Contract: `configs/models/rnn.yaml` and `configs/models/lstm.yaml`

Both files share one schema. Every key is required, and an unknown key raises `ConfigError`.
The validation rules are in data-model.md (`RecurrentConfig`). The defaults below are the
**production** values. Fast tests override them explicitly; they never edit these files to make
tests faster (SC-005).

```yaml
# configs/models/lstm.yaml (rnn.yaml is identical apart from the comment)
architecture:
  n_layers: 2            # 1..3 stacked recurrent layers
  hidden_size: 16
  dropout: 0.0           # between stacked layers, training only
inputs:
  window: 20             # L, rows of past log returns per sample
training:
  learning_rate: 0.001   # Adam
  batch_size: 32         # chronological mini-batches, never shuffled
  max_epochs: 200
  patience: 10           # production range 10–20
  min_delta: 0.0
  grad_clip: 1.0         # max grad norm; null disables
  val_fraction: 0.15     # chronological tail of the training window
  min_fit_samples: 32
uncertainty:
  interval_level: 0.95
diagnostics:
  collapse_threshold: 0.10
```

`seed` is **not** set in these files. It comes from `configs/experiment.yaml → seed` and can be
overridden with the `seed=` constructor argument. The `horizon` also comes from
`experiment.yaml`, through `from_config`.

**Overrides**: constructor keyword arguments use the flat field names, for example
`LSTMForecaster("price", 5, max_epochs=3, hidden_size=4)`. An override name that is not a field
raises `TypeError`.

## `pyproject.toml` change (shared file)

```toml
addopts = "-m 'not network and not slow'"
markers = [
    "network: tests that download live data from Yahoo Finance (deselected by default)",
    "slow: full-training model tests with no time limit (deselected by default; run with -m slow)",
]
```

## `requirements.txt` change (shared file)

Add `torch>=2.2`. Merge conflicts with 003 (`arch`) are expected and resolved by hand (CLAUDE.md).
