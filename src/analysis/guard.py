"""Development-data guard for the EDA, comparison and freeze paths (spec 009 FR-007; research R4).

The mode is read from configuration only; there is deliberately no argument that can override it.
"""

from __future__ import annotations

from src.analysis.errors import AnalysisModeError
from src.config import load_config

__all__ = ["require_dev_mode"]


def require_dev_mode() -> None:
    """Raise ``AnalysisModeError`` unless ``holdout.mode`` is ``dev``. Call before any data access."""
    mode = load_config().data.holdout.mode
    if mode != "dev":
        raise AnalysisModeError(
            f"This analysis uses development data only; holdout.mode is {mode!r}. "
            f"Set holdout.mode: dev in configs/data.yaml and re-run."
        )
