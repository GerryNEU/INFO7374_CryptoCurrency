"""``python -m tests.api.e2e_server [--port N] [--static DIR]``: the real API on synthetic data.

Used by the Playwright suite (web/playwright.config.ts) and for local UI checks without the network:
a temporary copy of configs/ (never the real data/ directory), the test FakeFetcher and tiny neural
networks. Serves the built web app from ``web/dist`` when it exists.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path


def build_app(static_dir: Path | None):
    from tests.conftest import CONFIG_ENV, FakeFetcher, TmpConfig

    cfg = TmpConfig(Path(tempfile.mkdtemp(prefix="cfl-e2e-")))
    os.environ[CONFIG_ENV] = str(cfg.dir)

    from src.api.main import DEFAULT_STATIC, create_app
    from src.app import service
    from tests.app.conftest import TINY

    fetcher = FakeFetcher(use_fixtures=False)
    service.get_fetcher = lambda: fetcher
    service.MODEL_OVERRIDES = TINY
    return create_app(static_dir=static_dir or DEFAULT_STATIC)


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--static", type=Path, default=None)
    args = parser.parse_args()
    uvicorn.run(build_app(args.static), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
