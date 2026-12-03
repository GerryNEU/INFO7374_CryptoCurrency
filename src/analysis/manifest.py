"""Frozen manifest of the final configuration (spec 009 FR-013, FR-014, FR-016; research R5).

Only the ``settings`` block is fingerprinted. ``created_at``, ``code_version``, ``grid_source`` and
``prior_holdout_runs`` are metadata outside the fingerprint (data-model.md FrozenManifest).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, fields, is_dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from src.analysis.errors import ManifestError
from src.analysis.guard import require_dev_mode
from src.analysis.settings import BASELINE_KEY, AnalysisSettings, load_analysis_settings
from src.config import PROJECT_ROOT, load_config
from src.strategy.settings import SIZING_KEYS, load_backtest_settings

__all__ = ["FrozenManifest", "current_settings", "fingerprint", "freeze", "active_manifest",
           "list_manifests", "diff_manifest", "count_completed_runs", "ACTIVE_FILE", "RUNS_FILE"]

ACTIVE_FILE = "ACTIVE"
RUNS_FILE = "runs.jsonl"


def _default(o: Any) -> Any:
    if isinstance(o, (date, datetime)):
        return o.isoformat()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, Mapping):
        return dict(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if is_dataclass(o):
        return asdict(o)
    if hasattr(o, "item"):         # numpy scalar
        return o.item()
    raise TypeError(f"not JSON-serializable: {type(o).__name__}")


def _canon(x: Any) -> Any:
    """JSON-normal form: tuples → lists, mappings → dicts, dates → ISO strings."""
    return json.loads(json.dumps(x, sort_keys=True, default=_default))


def current_settings(settings: AnalysisSettings) -> dict[str, Any]:
    """The fingerprinted block, built from the current configuration files."""
    from src.models.registry import model_config   # lazy: pulls in torch

    cfg = load_config()
    bt = load_backtest_settings()
    validation = {f.name: getattr(cfg.validation, f.name) for f in fields(cfg.validation)
                  if f.name != "final_eval_log"}
    backtest = {f.name: getattr(bt, f.name) for f in fields(bt)}
    if bt.sizing == "sign":
        # spec 012: with sign sizing the other sizing keys have no effect, so they are left out and
        # the fingerprint of an unsized configuration is the one frozen before sizing existed.
        for key in SIZING_KEYS:
            backtest.pop(key, None)
    elif bt.vol_source == "ewma":
        # the EWMA sizing reads its decay and seed length from configs/volatility.yaml
        from src.models.volatility import load_volatility_config
        b = load_volatility_config().baselines
        backtest["vol_ewma"] = {"ewma_lambda": b.ewma_lambda, "ewma_init_obs": b.ewma_init_obs}
    models = []
    for target, horizon in settings.groups():
        for key in [*settings.models_for(target, horizon), BASELINE_KEY]:
            models.append({"key": key, "target": target, "horizon": horizon,
                           "hyperparams": model_config(key)})
    models.sort(key=lambda m: (m["key"], m["target"], m["horizon"]))
    return _canon({
        "asset": settings.asset,
        "price_source": settings.price_source,
        "start": settings.comparison_start,
        "end": settings.dev_end,
        "seed": cfg.experiment.seed,
        "validation": validation,
        "backtest": backtest,
        "models": models,
    })


def fingerprint(block: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of ``block`` (sorted keys, no whitespace, floats via repr)."""
    text = json.dumps(_canon(block), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FrozenManifest:
    settings: dict[str, Any]
    fingerprint: str
    created_at: str
    code_version: str
    grid_source: str | None
    prior_holdout_runs: int

    @property
    def short(self) -> str:
        return self.fingerprint[:12]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_file(cls, path: Path) -> "FrozenManifest":
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            m = cls(**{f.name: raw[f.name] for f in fields(cls)})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ManifestError(f"cannot read manifest {path}: {exc}") from exc
        if fingerprint(m.settings) != m.fingerprint:
            raise ManifestError(f"manifest {path} is corrupt: its settings do not match its fingerprint")
        return m


def _code_version() -> str:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
                              text=True, check=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT, capture_output=True,
                               text=True, check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return f"{head}-dirty" if dirty else head


def count_completed_runs(holdout_dir: Path, fingerprint_: str | None = None) -> int:
    """Completed holdout runs in ``runs.jsonl`` (all fingerprints, or just ``fingerprint_``)."""
    path = Path(holdout_dir) / RUNS_FILE
    if not path.is_file():
        return 0
    n = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("status") == "completed" and (fingerprint_ is None or rec.get("fingerprint") == fingerprint_):
            n += 1
    return n


def _default_dir(directory: Path | None) -> Path:
    return Path(directory) if directory is not None else load_analysis_settings().outputs.manifests


def freeze(settings: AnalysisSettings, *, grid_source: Path | str | None = None) -> FrozenManifest:
    """Record the current settings as the active manifest. Development mode only; reads no data."""
    require_dev_mode()
    block = current_settings(settings)
    fp = fingerprint(block)
    folder = settings.outputs.manifests
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"manifest-{fp[:12]}.json"
    if path.is_file():
        manifest = FrozenManifest.from_file(path)
    else:
        manifest = FrozenManifest(
            settings=block, fingerprint=fp,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            code_version=_code_version(),
            grid_source=None if grid_source is None else str(grid_source),
            prior_holdout_runs=count_completed_runs(settings.outputs.holdout),
        )
        path.write_text(manifest.to_json() + "\n", encoding="utf-8")
    (folder / ACTIVE_FILE).write_text(fp[:12] + "\n", encoding="utf-8")
    return manifest


def active_manifest(directory: Path | None = None) -> FrozenManifest:
    folder = _default_dir(directory)
    pointer = folder / ACTIVE_FILE
    if not pointer.is_file():
        raise ManifestError(f"no active manifest in {folder}; run freeze() in development mode first")
    short = pointer.read_text(encoding="utf-8").strip()
    path = folder / f"manifest-{short}.json"
    if not path.is_file():
        raise ManifestError(f"{pointer} points to {path.name}, which does not exist")
    return FrozenManifest.from_file(path)


def list_manifests(directory: Path | None = None) -> list[FrozenManifest]:
    folder = _default_dir(directory)
    found = [FrozenManifest.from_file(p) for p in sorted(folder.glob("manifest-*.json"))]
    return sorted(found, key=lambda m: m.created_at)


def _model_key(m: Mapping[str, Any]) -> str:
    return f"{m['key']}/{m['target']}/{m['horizon']}"


def _diff(a: Any, b: Any, path: str, out: list[str]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            sub = f"{path}.{k}" if path else str(k)
            if k not in a or k not in b:
                out.append(sub)
            else:
                _diff(a[k], b[k], sub, out)
    elif a != b:
        out.append(path)


def diff_manifest(manifest: FrozenManifest, settings: AnalysisSettings) -> list[str]:
    """Dotted paths whose values differ between the manifest and the current settings."""
    old, new = dict(manifest.settings), current_settings(settings)
    out: list[str] = []
    old_models = {_model_key(m): m for m in old.pop("models", [])}
    new_models = {_model_key(m): m for m in new.pop("models", [])}
    _diff(old, new, "", out)
    for k in sorted(set(old_models) | set(new_models)):
        if k not in old_models or k not in new_models:
            out.append(f"models[{k}]")
        else:
            _diff(old_models[k]["hyperparams"], new_models[k]["hyperparams"],
                  f"models[{k}].hyperparams", out)
    return out
