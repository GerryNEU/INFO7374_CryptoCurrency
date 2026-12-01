"""Mapping of internal exceptions to user-facing messages (spec 006, research R10)."""

import pytest

from src.app.errors import UserFacingError, to_user_error
from src.data.errors import ConfigError, DataUnavailableError, HoldoutViolationError
from src.validation.errors import FoldConfigError, WalkForwardError


@pytest.mark.parametrize("exc,step", [
    (HoldoutViolationError("BTC-USD 2026-07-01..2026-08-01 lies entirely on/after the cutoff"), "input"),
    (FoldConfigError("series too short for one fold: needs 380 rows, got 200"), "input"),
    (DataUnavailableError("no data returned for CNY=X"), "data"),
    (WalkForwardError("kalman: fit failed in fold 3 (test 2022-01-01..2022-01-30): ValueError: x"), "fit"),
    (ConfigError("app.yaml: default_years: must be >= 1"), "config"),
])
def test_known_errors_map_to_steps(exc, step):
    err = to_user_error(exc, step="fit" if step != "fit" else "data")
    assert isinstance(err, UserFacingError)
    assert err.step == step
    assert err.message
    assert "Traceback" not in err.message


def test_known_error_messages_keep_the_cause():
    err = to_user_error(WalkForwardError("kalman: fit failed in fold 3: boom"), step="fit")
    assert "kalman" in err.message and "fold 3" in err.message
    err = to_user_error(DataUnavailableError("no data returned for CNY=X"), step="data")
    assert "data unavailable" in err.message.lower() and "CNY=X" in err.message


def test_unexpected_error_is_generic_for_given_step(caplog):
    err = to_user_error(RuntimeError("segfault-ish"), step="forecast")
    assert err.step == "forecast"
    assert "unexpected error" in err.message.lower()
    assert "Traceback" not in err.message
    assert any("segfault-ish" in r.getMessage() or r.exc_info for r in caplog.records)


def test_user_facing_error_passes_through():
    original = UserFacingError("input", "Start must be before end.", hint="pick another date")
    assert to_user_error(original, step="data") is original


def test_str_names_the_step():
    err = UserFacingError("data", "Data unavailable for X.", hint="check your connection")
    assert str(err).startswith("data: ")
    assert err.hint == "check your connection"
