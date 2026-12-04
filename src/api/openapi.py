"""``python -m src.api.openapi``: write the API schema for the web client's generated types (R5)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.api.main import ROOT, create_app

TARGET = ROOT / "web" / "src" / "api" / "openapi.json"


def schema() -> dict:
    return create_app(static_dir=None).openapi()


def render() -> str:
    return json.dumps(schema(), indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    path = Path(argv[0]) if argv else TARGET
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render())
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
