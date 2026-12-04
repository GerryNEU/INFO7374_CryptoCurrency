"""The presentation site (docs/presentation): numbers generated from reports/, links that resolve."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

from src.analysis import presentation

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "docs" / "presentation"
REPORTS = ROOT / "reports"
COMMITTED = SimpleNamespace(tables=REPORTS / "tables", manifests=REPORTS / "manifests",
                            holdout=REPORTS / "holdout", dev=REPORTS / "dev")


def pages() -> list[Path]:
    return sorted(SITE.rglob("*.html"))


def test_results_js_is_current():
    assert presentation.TARGET.read_text() == presentation.render(COMMITTED), (
        "docs/presentation/shared/results.js is stale: run python -m src.analysis.presentation")


def test_every_number_key_on_the_pages_exists():
    keys = set(presentation.numbers(COMMITTED))
    used = {k for p in pages() for k in re.findall(r'data-r="([a-z0-9_]+)"', p.read_text())}
    assert used and used <= keys, used - keys


def test_local_links_and_images_resolve():
    broken = []
    for p in pages():
        for ref in re.findall(r'(?:src|href)="([^"#]+)', p.read_text()):
            if re.match(r"^(https?:|mailto:)", ref):
                continue
            if not (p.parent / ref).resolve().exists():
                broken.append(f"{p.relative_to(SITE)} → {ref}")
    assert broken == []


def test_every_text_block_is_bilingual():
    for p in pages():
        text = p.read_text()
        assert text.count('class="en"') == text.count('class="zh"'), p.name
