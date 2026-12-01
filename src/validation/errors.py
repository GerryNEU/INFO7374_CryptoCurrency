"""Errors and warnings raised by the validation layer (data-model.md "Errors and warnings")."""

from __future__ import annotations

from src.data.errors import HoldoutViolationError


class FoldConfigError(ValueError):
    """Invalid fold settings: purge gap < horizon, series too short, too many folds, bad index."""


class WalkForwardError(RuntimeError):
    """A fold failed: fit/predict raised, a forecast was NaN, or the holdout range is empty."""


class HoldoutModeError(HoldoutViolationError):
    """A final holdout evaluation was requested while ``holdout.mode`` is not ``final_eval``."""


class HoldoutReuseWarning(UserWarning):
    """The final-evaluation run log already has an entry for this (asset, model, target, horizon)."""
