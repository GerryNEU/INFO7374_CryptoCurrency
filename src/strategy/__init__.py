"""Backtest engine: forecasts -> positions -> gross/net performance (spec 007).

Public API (contracts/backtest_api.md). The engine reads only the forecasts and prices it is given and
never loads data, so it cannot reach the locked holdout.
"""

from src.strategy.compare import backtest_comparison
from src.strategy.engine import backtest, run_backtest, run_class_backtest
from src.strategy.errors import BacktestError
from src.strategy.export import ledger_csv, summary_json
from src.strategy.results import BacktestComparison, BacktestDescription, BacktestResult
from src.strategy.settings import BacktestSettings, annualization_factor, load_backtest_settings

__all__ = [
    "BacktestSettings", "load_backtest_settings", "annualization_factor",
    "run_backtest", "run_class_backtest", "backtest", "backtest_comparison",
    "BacktestResult", "BacktestComparison", "BacktestDescription", "BacktestError",
    "ledger_csv", "summary_json",
]
