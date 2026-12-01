"""Registry of the 10 guideline assets, backed by configs/assets.yaml."""

from __future__ import annotations

from src.config import AssetCfg, Config, load_config
from src.data.errors import UnknownAssetError

Asset = AssetCfg


def list_assets(cfg: Config | None = None) -> list[Asset]:
    return list((cfg or load_config()).assets)


def resolve_asset(ticker_or_alias: str, cfg: Config | None = None) -> Asset:
    """Return the asset whose ticker or alias matches exactly (aliases e.g. ``JPY=X``)."""
    symbol = (ticker_or_alias or "").strip()
    for asset in (cfg or load_config()).assets:
        if symbol == asset.ticker or symbol in asset.aliases:
            return asset
    raise UnknownAssetError(f"{ticker_or_alias!r} is not one of the configured guideline assets")
