"""Shared formatters (spec 013, contracts/views.md formatting.py): unchanged behaviour after the move."""

import math

import pytest

from src.app import formatting as f
from src.app import theme as th

MISSING = [None, float("nan"), math.inf, -math.inf, "x"]


def test_theme_reexports_the_same_functions():
    for name in ("num", "pct", "fixed", "count", "pp_delta", "ratio_delta", "diff_delta", "same_as",
                 "signed_pct", "_finite"):
        assert getattr(th, name) is getattr(f, name)


@pytest.mark.parametrize("x,expected", [(1234.5678, "1,235"), (0.000123456, "0.0001235"), (-2.5, "-2.5")])
def test_num(x, expected):
    assert f.num(x) == expected


def test_pct_and_signed():
    assert f.pct(0.1234) == "12.3%"
    assert f.pct(0.1234, 2, signed=True) == "+12.34%"
    assert f.pct(-0.05, signed=True) == "-5.0%"
    assert f.signed_pct(0.0) == "+0.0%"


def test_fixed_and_count():
    assert f.fixed(2)(1234.567) == "1,234.57"
    assert f.count(1234.4) == "1,234"


@pytest.mark.parametrize("x", MISSING)
def test_missing_values(x):
    assert f.num(x) == f.pct(x) == f.fixed(3)(x) == f.count(x) == "n/a"
    assert f.tone(x) is None
    assert f.ratio_delta(x, against="naive") is None
    assert f.pp_delta(x, 0.1, against="B&H") is None
    assert f.diff_delta(0.1, x, against="B&H") is None


def test_deltas():
    assert f.pp_delta(0.55, 0.50, against="naive") == "+5.0 pp vs naive"
    assert f.pp_delta(0.5, 0.50004, against="naive") == "same as naive"
    assert f.ratio_delta(0.69, against="naive") == "-31.0% vs naive"
    assert f.diff_delta(1.25, 1.0, against="B&H") == "+0.25 vs B&H"
    assert f.diff_delta(1.0, 1.001, against="B&H") == "same as B&H"


def test_tone_and_sign_color():
    assert f.tone(0.1) == "pos" and f.tone(-0.1) == "neg" and f.tone(0) is None
    assert th.sign_color(0.1) == f"color: {th.POS_TEXT}"
    assert th.sign_color(-0.1) == f"color: {th.NEG_TEXT}"
    assert th.sign_color(0) == ""
