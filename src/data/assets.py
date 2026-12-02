"""Registry of the configured assets, backed by configs/assets.yaml.

``list_assets()`` returns the assets in the project's scope (``in_scope: true``, the crypto team's
coins); ``resolve_asset()`` still resolves every configured ticker, so hidden guideline assets (FX,
commodities) keep working programmatically and can be brought back with a one-line config edit.
"""

from __future__ import annotations

from src.config import AssetCfg, Config, load_config
from src.data.errors import UnknownAssetError

Asset = AssetCfg


def list_assets(cfg: Config | None = None, *, include_out_of_scope: bool = False) -> list[Asset]:
    """Assets in config order; only ``in_scope`` ones unless ``include_out_of_scope``."""
    assets = (cfg or load_config()).assets
    return [a for a in assets if include_out_of_scope or a.in_scope]


def resolve_asset(ticker_or_alias: str, cfg: Config | None = None) -> Asset:
    """Return the asset whose ticker or alias matches exactly (aliases e.g. ``JPY=X``)."""
    symbol = (ticker_or_alias or "").strip()
    for asset in (cfg or load_config()).assets:
        if symbol == asset.ticker or symbol in asset.aliases:
            return asset
    raise UnknownAssetError(f"{ticker_or_alias!r} is not one of the configured assets")
