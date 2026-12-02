"""Fixtures for the analysis tests (spec 009 T006).

The autouse ``tmp_config_dir`` fixture in ``tests/conftest.py`` copies ``configs/`` (including
``analysis.yaml``) into ``tmp_path``; relative output paths therefore resolve under ``tmp_path``.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import pytest  # noqa: E402

from tests.analysis._helpers import btc_fetcher, synthetic_btc, tiny_analysis  # noqa: E402


@pytest.fixture
def btc_frame():
    return synthetic_btc()


@pytest.fixture
def fetcher(btc_frame):
    return btc_fetcher(btc_frame)


@pytest.fixture
def tiny(tmp_config_dir):
    """The temp config with the tiny analysis grid applied; returns the TmpConfig."""
    tiny_analysis(tmp_config_dir)
    return tmp_config_dir
