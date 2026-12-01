"""User-facing errors for the forecast UI (spec 006, FR-023, research R10).

The page shows ``UserFacingError`` messages only; tracebacks go to the server log.
"""

from __future__ import annotations

import logging

from src.data.errors import (ConfigError, DataUnavailableError, HoldoutViolationError,
                             InvalidDateRangeError, UnknownAssetError)
from src.validation.errors import FoldConfigError, WalkForwardError

log = logging.getLogger(__name__)

STEPS: tuple[str, ...] = ("input", "data", "fit", "forecast", "config", "backtest")


class UserFacingError(Exception):
    """A failure explained in plain language; ``step`` names where it happened."""

    def __init__(self, step: str, message: str, hint: str | None = None):
        if step not in STEPS:
            raise ValueError(f"step must be one of {STEPS}, got {step!r}")
        super().__init__(f"{step}: {message}")
        self.step = step
        self.message = message
        self.hint = hint


def to_user_error(exc: BaseException, *, step: str) -> UserFacingError:
    """Map ``exc`` to a ``UserFacingError``; ``step`` is used for errors the mapping doesn't know."""
    if isinstance(exc, UserFacingError):
        return exc
    text = str(exc).strip() or type(exc).__name__
    if isinstance(exc, (HoldoutViolationError, InvalidDateRangeError, UnknownAssetError)):
        return UserFacingError("input", text, hint="Choose a start date before the holdout cutoff "
                               "and a start date earlier than the end date.")
    if isinstance(exc, FoldConfigError):
        return UserFacingError("input", f"The date range is too short for this evaluation: {text}",
                               hint="Choose a longer date range or the quick scheme.")
    if isinstance(exc, DataUnavailableError):
        return UserFacingError("data", f"Data unavailable: {text}",
                               hint="Check the network connection or choose another range.")
    if isinstance(exc, WalkForwardError):
        return UserFacingError("fit", text, hint="Try another model, target or a longer range.")
    if isinstance(exc, ConfigError):
        return UserFacingError("config", f"Configuration problem: {text}",
                               hint="Fix the named file under configs/.")
    log.error("unexpected error during %s", step, exc_info=(type(exc), exc, exc.__traceback__))
    return UserFacingError(step, f"Unexpected error during {step} ({type(exc).__name__}). "
                                 "Details are in the server log.")
