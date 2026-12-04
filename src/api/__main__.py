"""``python -m src.api``: serve the API and the built web app from one local address (spec 013 FR-027).

Build the web app first with ``npm --prefix web run build``; host and port come from
``configs/app.yaml → api`` (127.0.0.1 by default: there is no authentication).
"""

from __future__ import annotations

import argparse


def main() -> None:
    import uvicorn

    from src.api.main import DEFAULT_STATIC, create_app
    from src.app.settings import load_app_settings

    settings = load_app_settings()
    parser = argparse.ArgumentParser(description="Crypto Forecast Lab: API + web app")
    parser.add_argument("--host", default=settings.api.host)
    parser.add_argument("--port", type=int, default=settings.api.port)
    args = parser.parse_args()
    if not (DEFAULT_STATIC / "index.html").is_file():
        print("web/dist is missing: run `npm --prefix web run build` to serve the web app (API only for now).")
    print(f"Crypto Forecast Lab on http://{args.host}:{args.port}")
    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
