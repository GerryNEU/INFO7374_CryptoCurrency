"""Value formatting shared by every front end (spec 013, contracts/views.md ``formatting.py``).

Pure functions: no Streamlit, no Plotly. They were defined in ``src/app/theme.py`` (spec 006/008)
and moved here unchanged so the Streamlit page and the HTTP API show the same text for the same
value; ``theme.py`` re-imports them under their old names.
"""

from __future__ import annotations

import math
from typing import Callable, Literal

Tone = Literal["pos", "neg"]


def finite(x) -> bool:
    """True for a real, finite number (``None``, NaN, ±inf and non-numbers are not)."""
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


_finite = finite      # old private name, kept for callers of theme._finite


def num(x, digits: int = 4) -> str:
    """Significant-digit number, thousands separators; ``n/a`` when missing."""
    return f"{float(x):,.{digits}g}" if finite(x) else "n/a"


def pct(x, digits: int = 1, *, signed: bool = False) -> str:
    """A fraction as a percentage (0.123 → 12.3%)."""
    if not finite(x):
        return "n/a"
    return f"{float(x) * 100:{'+' if signed else ''}.{digits}f}%"


def signed_pct(x, digits: int = 1) -> str:
    return pct(x, digits, signed=True)


def same_as(against: str) -> str:
    """Delta text when a value equals its benchmark."""
    return f"same as {against}"


def pp_delta(a, b, *, against: str, digits: int = 1) -> str | None:
    """Difference of two fractions in percentage points."""
    if not (finite(a) and finite(b)):
        return None
    d = (float(a) - float(b)) * 100
    if abs(d) < 0.5 * 10 ** -digits:
        return same_as(against)
    return f"{d:+.{digits}f} pp vs {against}"


def ratio_delta(ratio, *, against: str, digits: int = 1) -> str | None:
    """A model/baseline ratio as a relative change (0.69 → "-31.0% vs naive")."""
    if not finite(ratio):
        return None
    return f"{(float(ratio) - 1.0) * 100:+.{digits}f}% vs {against}"


def diff_delta(a, b, *, against: str, digits: int = 2) -> str | None:
    """Plain difference of two numbers."""
    if not (finite(a) and finite(b)):
        return None
    d = float(a) - float(b)
    if abs(d) < 0.5 * 10 ** -digits:
        return same_as(against)
    return f"{d:+.{digits}f} vs {against}"


def fixed(digits: int) -> Callable[[object], str]:
    """Formatter with a fixed number of decimals (``n/a`` when missing)."""
    return lambda x: f"{float(x):,.{digits}f}" if finite(x) else "n/a"


def count(x) -> str:
    return f"{float(x):,.0f}" if finite(x) else "n/a"


def tone(x) -> Tone | None:
    """``"pos"`` for a gain, ``"neg"`` for a loss, ``None`` for zero or a non-number."""
    if not finite(x) or float(x) == 0:
        return None
    return "pos" if float(x) > 0 else "neg"
