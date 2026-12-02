"""Development-mode guard (spec 009 T009; FR-007)."""

from __future__ import annotations

import inspect

import pytest

from src.analysis.errors import AnalysisModeError
from src.analysis.guard import require_dev_mode
from tests.analysis._helpers import set_mode


def test_dev_mode_passes():
    assert require_dev_mode() is None


def test_final_eval_refuses(tmp_config_dir):
    set_mode(tmp_config_dir, "final_eval")
    with pytest.raises(AnalysisModeError) as exc:
        require_dev_mode()
    assert "holdout.mode: dev" in str(exc.value)
    assert "configs/data.yaml" in str(exc.value)


def test_guard_takes_no_arguments():
    assert len(inspect.signature(require_dev_mode).parameters) == 0
