"""The committed front-end fixtures have the same shape as a fresh API export (spec 013 T043).

Regenerate with ``python -m tests.api.export_fixtures``.
"""

from __future__ import annotations

import json


from tests.api import export_fixtures


def shape(obj, depth=0):
    """Keys and value kinds, ignoring values and list lengths (first element only)."""
    if isinstance(obj, dict):
        return {k: shape(v, depth + 1) for k, v in sorted(obj.items())}
    if isinstance(obj, list):
        return [shape(obj[0], depth + 1)] if obj else []
    return type(obj).__name__ if obj is not None else "null"


def test_committed_fixtures_match_a_fresh_export(tmp_path, fetcher, tiny):
    fresh = export_fixtures.export(tmp_path)
    committed = {p.stem: json.loads(p.read_text()) for p in export_fixtures.OUT.glob("*.json")}
    assert set(committed) == set(fresh), "run python -m tests.api.export_fixtures"
    for name in fresh:
        assert shape(committed[name]) == shape(fresh[name]), f"{name}.json is stale"
