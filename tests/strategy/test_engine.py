"""run_backtest / backtest: ledgers, costs, fills, edge cases (spec 007 US1–US3, SC-001/003/004/005/007)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.data.errors import ConfigError
from src.strategy.engine import LEDGER_COLUMNS, OPEN_NOTE, backtest, run_backtest
from src.strategy.errors import BacktestError
from src.strategy.settings import load_backtest_settings
from tests.conftest import load_fixture
from tests.strategy.conftest import forecast_series, make_wf_result, price_frame, random_prices

C = 0.001


def settings(**kw):
    return load_backtest_settings().with_overrides(min_days=2, **kw)


# ---------------------------------------------------------------------------------------------
# Independent reference: an event-by-event loop with explicit sleeves (no engine helpers).
# ---------------------------------------------------------------------------------------------

def reference_ledger(prices, forecast, *, target, h, fill, c, band=0.0, mode="long_short", policy="flat"):
    close = prices["close"].to_numpy(float)
    opens = prices["open_raw"].to_numpy(float)
    index = prices.index
    rows = {index.get_loc(d) - h: float(v) for d, v in forecast.items()}
    k_first, k_last = min(rows), max(rows)
    t0, T = k_first + 1, k_last + h

    def direction(k):
        if k not in rows or math.isnan(rows[k]):
            return None
        y = rows[k]
        if target == "log_return":
            m = y
        else:
            if y <= 0 or close[k] <= 0:
                return None
            m = math.log(y / close[k])
        d = 0.0 if abs(m) <= band else (1.0 if m > 0 else -1.0)
        if mode == "long_only" and d < 0:
            d = 0.0
        return d

    slots = [0.0] * h

    def apply_decision(k):
        if k < k_first:
            return
        d = direction(k)
        if d is None:
            if policy == "flat":
                slots[k % h] = 0.0
            # hold: keep the slot as it is
        else:
            slots[k % h] = d

    def undefined(t):
        return close[t - 1] <= 0

    out = []
    pos = 0.0   # exposure held entering the row (after the previous row's last fill)
    for t in range(t0, T + 1):
        if fill == "close_next":
            held = pos
            g = 0.0 if undefined(t) else held * (close[t] / close[t - 1] - 1.0)
            apply_decision(t - 1)
            target_exp = sum(slots) / h
            if t == T or undefined(t + 1):
                target_exp = 0.0
            traded = abs(target_exp - pos)
            trade = target_exp - pos
            fallback = False
            pos = target_exp
        else:
            apply_decision(t - 1)
            target_exp = sum(slots) / h
            if undefined(t):
                target_exp = 0.0
            valid = opens[t] > 0 and not math.isnan(opens[t])
            before = pos
            if undefined(t):
                g = 0.0
                after_open = target_exp if valid else before
            elif valid:
                f_on = 1.0 + before * (opens[t] / close[t - 1] - 1.0)
                after_open = target_exp
                g = f_on * (1.0 + after_open * (close[t] / opens[t] - 1.0)) - 1.0
            else:
                after_open = before
                g = before * (close[t] / close[t - 1] - 1.0)
            after_close = target_exp
            if t == T or undefined(t + 1):
                after_close = 0.0
            traded = abs(after_open - before) + abs(after_close - after_open)
            trade = after_close - before
            held = after_open
            fallback = not valid
            pos = after_close
        cost = c * traded * (1.0 + g)
        out.append({"position": held, "trade": trade, "traded": traded, "gross_return": g,
                    "cost": cost, "net_return": g - cost, "flag_open_fallback": fallback})
    ref = pd.DataFrame(out, index=index[t0:T + 1])
    ref["equity_gross"] = (1 + ref["gross_return"]).cumprod()
    ref["equity_net"] = (1 + ref["net_return"]).cumprod()
    return ref


def scenario(seed=7, n=30):
    """30 rows; forecasts with entries, holds, a flip, an exit and a 3-row gap (targets 14..16)."""
    prices = random_prices(n, seed=seed)
    pattern = [0.01, 0.01, 0.01, -0.02, -0.02, 0.0, 0.0, 0.03, 0.01, -0.01, 0.02, 0.0, -0.01,
               0.01, 0.02, -0.03, 0.01, 0.01, 0.0, -0.01, 0.02, 0.01]
    targets = [t for t in range(6, 28) if t not in (14, 15, 16)]
    f = pd.Series([pattern[i % len(pattern)] for i in range(len(targets))],
                  index=prices.index[targets], name="y_pred")
    return prices, f


COLS = ["position", "trade", "traded", "gross_return", "cost", "net_return", "equity_gross", "equity_net"]


@pytest.mark.parametrize("h", [1, 5])
@pytest.mark.parametrize("fill", ["close_next", "open_next"])
@pytest.mark.parametrize("policy", ["flat", "hold"])
def test_matches_reference_ledger(h, fill, policy):
    """SC-001: every row matches the event-by-event reference to 1e-12."""
    prices, f = scenario()
    res = run_backtest(f, prices, asset="BTC-USD", target="log_return", horizon=h,
                       settings=settings(fill=fill, missing_forecast=policy))
    ref = reference_ledger(prices, f, target="log_return", h=h, fill=fill, c=C, policy=policy)
    assert len(res.ledger) >= 20
    pd.testing.assert_index_equal(res.ledger.index, ref.index, check_names=False)
    for col in COLS:
        np.testing.assert_allclose(res.ledger[col].to_numpy(), ref[col].to_numpy(), rtol=0, atol=1e-12,
                                   err_msg=col)


@pytest.mark.parametrize("fill", ["close_next", "open_next"])
def test_matches_reference_price_target_with_band_and_long_only(fill):
    prices, f = scenario(seed=3)
    pf = prices["close"].reindex(f.index) * np.exp(f.to_numpy())   # a price forecast with the same moves
    s = settings(fill=fill, dead_band=0.005, signal_mode="long_only")
    res = run_backtest(pf, prices, asset="BTC-USD", target="price", horizon=5, settings=s)
    ref = reference_ledger(prices, pf, target="price", h=5, fill=fill, c=C, band=0.005, mode="long_only")
    for col in COLS:
        np.testing.assert_allclose(res.ledger[col].to_numpy(), ref[col].to_numpy(), rtol=0, atol=1e-12)


def _tiny():
    prices = price_frame([100, 100, 110, 99, 108.9], opens=[100, 100, 105, 100, 100])
    f = forecast_series(prices, [0.01, -0.01, 0.01], first_target=2)   # decided at rows 1, 2, 3
    return prices, f


def test_hand_worked_close_fill():
    prices, f = _tiny()
    led = run_backtest(f, prices, asset="BTC-USD", target="log_return", horizon=1,
                       settings=settings()).ledger
    # span rows 2..4; exposure P_t = s_{t-2}: 0, +1, -1; exits flat at the close of row 4
    np.testing.assert_array_equal(led["position"], [0.0, 1.0, -1.0])
    np.testing.assert_array_equal(led["trade"], [1.0, -2.0, 1.0])
    g = [0.0, 99 / 110 - 1, -(108.9 / 99 - 1)]
    np.testing.assert_allclose(led["gross_return"], g, atol=1e-15)
    cost = [C * 1 * (1 + g[0]), C * 2 * (1 + g[1]), C * 1 * (1 + g[2])]   # flip costs 2 sides
    np.testing.assert_allclose(led["cost"], cost, atol=1e-15)
    np.testing.assert_allclose(led["net_return"], np.array(g) - np.array(cost), atol=1e-15)


def test_hand_worked_open_fill():
    prices, f = _tiny()
    led = run_backtest(f, prices, asset="BTC-USD", target="log_return", horizon=1,
                       settings=settings(fill="open_next")).ledger
    # E_t = s_{t-1}: +1 from the open of row 2, -1 from row 3, +1 from row 4, exit at the close of row 4
    np.testing.assert_array_equal(led["position"], [1.0, -1.0, 1.0])
    g2 = 110 / 105 - 1
    g3 = (1 + 1 * (100 / 110 - 1)) * (1 - 1 * (99 / 100 - 1)) - 1
    g4 = (1 - 1 * (100 / 99 - 1)) * (1 + 1 * (108.9 / 100 - 1)) - 1
    np.testing.assert_allclose(led["gross_return"], [g2, g3, g4], atol=1e-15)
    np.testing.assert_array_equal(led["traded"], [1.0, 2.0, 3.0])   # row 4: flip at open + exit at close
    np.testing.assert_array_equal(led["trade"], [1.0, -2.0, 1.0])
    np.testing.assert_allclose(led["cost"], C * led["traded"] * (1 + led["gross_return"]), atol=1e-15)
    assert list(led["open"]) == [105.0, 100.0, 100.0]


@pytest.mark.parametrize("fill", ["close_next", "open_next"])
@pytest.mark.parametrize("h", [1, 5, 10])
def test_ledger_invariants(fill, h):
    prices = random_prices(200, seed=h)
    rng = np.random.default_rng(h)
    f = pd.Series(rng.normal(0, 0.01, 150), index=prices.index[40:190])
    led = run_backtest(f, prices, asset="BTC-USD", target="log_return", horizon=h,
                       settings=settings(fill=fill)).ledger
    assert list(led.columns) == list(LEDGER_COLUMNS)
    np.testing.assert_allclose(led["net_return"], led["gross_return"] - led["cost"], atol=1e-15)
    np.testing.assert_allclose(led["equity_net"], np.cumprod(1 + led["net_return"]), rtol=1e-13)
    np.testing.assert_allclose(led["equity_gross"], np.cumprod(1 + led["gross_return"]), rtol=1e-13)
    assert (led["position"].abs() <= 1 + 1e-15).all()
    assert led["trade"].sum() == pytest.approx(0.0, abs=1e-12)      # flat at both ends
    assert led["traded"].iloc[0] > 0 or led["position"].iloc[0] == 0
    assert led["traded"].iloc[-1] > 0 or (led["position"].iloc[-1] == 0)


def test_zero_cost_net_equals_gross():
    prices, f = scenario()
    res = run_backtest(f, prices, asset="BTC-USD", target="log_return", horizon=1,
                       settings=settings(cost_per_side=0.0))
    pd.testing.assert_series_equal(res.ledger["net_return"], res.ledger["gross_return"], check_names=False)
    assert res.summary.loc["total_return", "strategy_net"] == res.summary.loc["total_return", "strategy_gross"]


def test_net_gap_is_compounded_costs():
    prices, f = scenario()
    led = run_backtest(f, prices, asset="BTC-USD", target="log_return", horizon=5,
                       settings=settings()).ledger
    expected = np.prod((1 + led["gross_return"]) * (1 - C * led["traded"]))
    assert led["equity_net"].iloc[-1] == pytest.approx(expected, rel=1e-13)
    assert led["equity_net"].iloc[-1] < led["equity_gross"].iloc[-1]


def _negative_close_path():
    closes = [10, 10, 11, 12, 11, 10, 9, -2, 3, 5, 6, 7, 8, 9, 10, 11]   # row 7 non-positive (CL=F style)
    return price_frame(closes)


@pytest.mark.parametrize("fill", ["close_next", "open_next"])
def test_undefined_return_forces_strategy_flat(fill):
    prices = _negative_close_path()
    f = forecast_series(prices, [0.01] * 13, first_target=2)        # always long
    res = run_backtest(f, prices, asset="CL=F", target="log_return", horizon=1, settings=settings(fill=fill))
    led = res.ledger
    bad = prices.index[8]                                            # previous close (row 7) is -2
    assert led.loc[bad, "flag_undefined_return"]
    assert led.loc[bad, "position"] == 0.0 and led.loc[bad, "gross_return"] == 0.0
    # exit at the non-positive close of row 7 (observed then), re-entry at the next fill point
    assert led.loc[prices.index[7], "traded"] >= 1.0
    assert led.loc[bad, "traded"] >= 1.0 or led.loc[prices.index[9], "traded"] >= 1.0
    assert res.description.n_undefined_return_days == 1
    ref = reference_ledger(prices, f, target="log_return", h=1, fill=fill, c=C)
    for col in COLS:
        np.testing.assert_allclose(led[col].to_numpy(), ref[col].to_numpy(), atol=1e-12, err_msg=col)
    # nothing before row 7 depends on the bad day
    before = led.loc[:prices.index[6]]
    ok = run_backtest(f, price_frame([10, 10, 11, 12, 11, 10, 9, 8, 3, 5, 6, 7, 8, 9, 10, 11]),
                      asset="CL=F", target="log_return", horizon=1, settings=settings(fill=fill)).ledger
    pd.testing.assert_frame_equal(before[COLS], ok.loc[:prices.index[6], COLS])


def test_open_fallback_fills_at_close():
    prices = price_frame([100, 101, 102, 103, 104, 105], opens=[100, 100, 101, np.nan, 103, 104])
    f = forecast_series(prices, [0.01, -0.01, 0.01, 0.01], first_target=2)
    res = run_backtest(f, prices, asset="BTC-USD", target="log_return", horizon=1,
                       settings=settings(fill="open_next"))
    led = res.ledger
    assert led.loc[prices.index[3], "flag_open_fallback"]
    assert res.description.n_open_fallback_days == 1
    ref = reference_ledger(prices, f, target="log_return", h=1, fill="open_next", c=C)
    for col in COLS:
        np.testing.assert_allclose(led[col].to_numpy(), ref[col].to_numpy(), atol=1e-12, err_msg=col)


def test_input_errors():
    prices, f = scenario()
    with pytest.raises(BacktestError, match="open_raw"):
        run_backtest(f, prices.drop(columns="open_raw"), asset="BTC-USD", target="log_return", horizon=1,
                     settings=settings(fill="open_next"))
    with pytest.raises(BacktestError, match="not in the price frame"):
        run_backtest(f, prices.iloc[:-5], asset="BTC-USD", target="log_return", horizon=1, settings=settings())
    with pytest.raises(BacktestError, match="before the first price row"):
        run_backtest(f, prices, asset="BTC-USD", target="log_return", horizon=10, settings=settings())
    with pytest.raises(BacktestError, match="minimum is 60"):
        run_backtest(f, prices, asset="BTC-USD", target="log_return", horizon=1)   # default min_days
    holed = prices.copy()
    holed.iloc[10, holed.columns.get_loc("close")] = np.nan
    with pytest.raises(BacktestError, match="missing close"):
        run_backtest(f, holed, asset="BTC-USD", target="log_return", horizon=1, settings=settings())
    with pytest.raises(BacktestError, match="horizon"):
        run_backtest(f, prices, asset="BTC-USD", target="log_return", horizon=0, settings=settings())


def test_missing_forecasts_counted_and_flagged():
    prices, f = scenario()
    res = run_backtest(f, prices, asset="BTC-USD", target="log_return", horizon=1, settings=settings())
    assert res.description.n_missing_forecast_days == 3          # the 3-row gap
    assert int(res.ledger["flag_missing_forecast"].sum()) == 3


def test_deterministic():
    prices, f = scenario()
    a = run_backtest(f, prices, asset="BTC-USD", target="log_return", horizon=5, settings=settings())
    b = run_backtest(f, prices, asset="BTC-USD", target="log_return", horizon=5, settings=settings())
    pd.testing.assert_frame_equal(a.ledger, b.ledger)
    pd.testing.assert_frame_equal(a.summary, b.summary)


@pytest.mark.parametrize("evaluation", ["walk_forward", "final_holdout"])
def test_backtest_wraps_walk_forward_result(evaluation):
    prices, f = scenario()
    wf = make_wf_result(prices, f, target="log_return", horizon=1, model="garch", evaluation=evaluation)
    res = backtest(wf, prices, settings=settings())
    low = run_backtest(f, prices, asset="BTC-USD", target="log_return", horizon=1, settings=settings())
    pd.testing.assert_frame_equal(res.ledger, low.ledger)
    d = res.description
    assert (d.model, d.validation_scheme, d.evaluation) == ("garch", "expanding", evaluation)
    assert d.fold_spec["scheme"] == "expanding"


# ---------------------------------------------------------------------------------------------
# US2: annualization from the asset calendar (SC-004, FR-012)
# ---------------------------------------------------------------------------------------------

def _same_stream(calendar):
    prices = random_prices(120, seed=11, calendar=calendar)
    f = pd.Series(np.random.default_rng(2).normal(0, 0.01, 100), index=prices.index[10:110])
    return prices, f


def test_btc_vs_fx_differ_by_configured_factors():
    pb, fb = _same_stream("7d")
    pe, fe = _same_stream("weekday")
    btc = run_backtest(fb, pb, asset="BTC-USD", target="log_return", horizon=1, settings=settings())
    eur = run_backtest(fe, pe, asset="EURUSD=X", target="log_return", horizon=1, settings=settings())
    np.testing.assert_array_equal(btc.ledger["net_return"].to_numpy(), eur.ledger["net_return"].to_numpy())
    ratio = math.sqrt(365 / 252)
    for col in ("strategy_net", "strategy_gross", "buy_hold_net"):
        assert btc.summary.loc["annual_vol", col] / eur.summary.loc["annual_vol", col] == pytest.approx(ratio)
        assert btc.summary.loc["sharpe", col] / eur.summary.loc["sharpe", col] == pytest.approx(ratio)
    assert (btc.description.annualization_factor, btc.description.calendar) == (365, "7d")
    assert (eur.description.annualization_factor, eur.description.calendar) == (252, "weekday")


def test_factor_comes_from_yaml(tmp_config_dir):
    pb, fb = _same_stream("7d")
    a = run_backtest(fb, pb, asset="BTC-USD", target="log_return", horizon=1, settings=settings())
    tmp_config_dir.set("backtest.yaml", "annualization.7d", 360)
    b = run_backtest(fb, pb, asset="BTC-USD", target="log_return", horizon=1, settings=settings())
    assert b.description.annualization_factor == 360
    assert a.summary.loc["annual_vol", "strategy_net"] / b.summary.loc["annual_vol", "strategy_net"] == \
        pytest.approx(math.sqrt(365 / 360))


def test_unmapped_calendar_fails_clearly(tmp_config_dir):
    tmp_config_dir.set("backtest.yaml", "annualization", {"7d": 365})
    pe, fe = _same_stream("weekday")
    with pytest.raises(ConfigError, match=r"weekday.*EURUSD=X"):
        run_backtest(fe, pe, asset="EURUSD=X", target="log_return", horizon=1)


# ---------------------------------------------------------------------------------------------
# US3: buy-and-hold benchmark and the report (FR-013, FR-015, SC-005)
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("fill", ["close_next", "open_next"])
def test_buy_and_hold_two_charges_same_days(fill):
    prices, f = scenario()
    res = run_backtest(f, prices, asset="BTC-USD", target="log_return", horizon=1, settings=settings(fill=fill))
    led = res.ledger
    assert int((led["bh_cost"] > 0).sum()) == 2
    assert led["bh_cost"].iloc[0] > 0 and led["bh_cost"].iloc[-1] > 0
    assert list(res.summary.columns) == ["strategy_net", "strategy_gross", "buy_hold_net", "buy_hold_gross"]
    assert res.summary.loc["n_days", "buy_hold_net"] == res.summary.loc["n_days", "strategy_net"] == len(led)
    close = prices["close"]
    first = led.index[0]
    if fill == "close_next":
        expected = close[led.index[-1]] / close[first] - 1      # bought at the first span close
    else:
        expected = close[led.index[-1]] / prices["open_raw"][first] - 1
    assert res.summary.loc["total_return", "buy_hold_gross"] == pytest.approx(expected, rel=1e-12)
    net = (1 + expected) * (1 - C) ** 2 - 1                      # one entry, one exit
    assert res.summary.loc["total_return", "buy_hold_net"] == pytest.approx(net, rel=1e-12)


@pytest.mark.parametrize("fill", ["close_next", "open_next"])
def test_buy_and_hold_exempt_from_forced_flat(fill):
    prices = _negative_close_path()
    f = forecast_series(prices, [0.01] * 13, first_target=2)
    res = run_backtest(f, prices, asset="CL=F", target="log_return", horizon=1, settings=settings(fill=fill))
    led = res.ledger
    bad = prices.index[8]
    assert led.loc[bad, "bh_position"] == 1.0
    assert led.loc[bad, "bh_gross_return"] == 0.0 and led.loc[bad, "bh_cost"] == 0.0
    assert int((led["bh_cost"] > 0).sum()) == 2                 # still exactly entry + exit
    assert led.loc[bad, "position"] == 0.0                      # while the strategy is flat


def test_report_fields_complete():
    prices, f = scenario()
    wf = make_wf_result(prices, f, target="log_return", horizon=1, model="kalman")
    res = backtest(wf, prices, settings=settings())
    d = res.description.to_dict()
    for key in ("asset", "model", "target", "horizon", "start", "end", "n_days", "validation_scheme",
                "evaluation", "fold_spec", "signal_mode", "dead_band", "fill", "missing_forecast",
                "cost_per_side", "risk_free_rate", "annualization_factor", "calendar",
                "n_missing_forecast_days", "n_undefined_return_days", "n_open_fallback_days", "notes"):
        assert key in d
        if key not in ("notes",):
            assert d[key] not in (None, "", "unknown"), key
    assert d["start"] == res.ledger.index[0].date().isoformat()
    assert d["end"] == f.index[-1].date().isoformat()            # last forecast target date


def test_report_open_note_and_str():
    prices, f = scenario()
    wf = make_wf_result(prices, f, target="log_return", horizon=1, model="garch", evaluation="final_holdout")
    d = backtest(wf, prices, settings=settings(fill="open_next")).description
    assert d.evaluation == "final_holdout"
    assert OPEN_NOTE in d.notes and "not spike-corrected" in OPEN_NOTE
    text = str(d)
    for part in ("BTC-USD", "garch", "expanding", "final_holdout", "open_next", "cost=0.001", "365"):
        assert part in text
    closed = backtest(wf, prices, settings=settings()).description
    assert closed.notes == ()


# ---------------------------------------------------------------------------------------------
# SC-007: every guideline asset runs and uses its own factor
# ---------------------------------------------------------------------------------------------

def test_every_asset_runs():
    from src.config import load_config
    s = settings()
    for asset in load_config().assets:
        if asset.ticker == "CL=F":
            raw = load_fixture("cl_negative")
            prices = price_frame(raw["close"].to_numpy(), raw["open"].to_numpy(), calendar=asset.calendar)
        else:
            prices = random_prices(90, seed=len(asset.ticker), calendar=asset.calendar)
        f = pd.Series(np.random.default_rng(0).normal(0, 0.01, len(prices) - 10), index=prices.index[5:-5])
        res = run_backtest(f, prices, asset=asset.ticker, target="log_return", horizon=5, settings=s)
        assert res.description.annualization_factor == s.annualization[asset.calendar]
        assert np.isfinite(res.ledger["net_return"]).all()


# ----------------------------------------------------------------------------- spec 010: class signals

from src.strategy.engine import run_class_backtest  # noqa: E402
from src.strategy.signals import class_directions  # noqa: E402
from tests.strategy.conftest import random_proba  # noqa: E402

SHARED = [c for c in LEDGER_COLUMNS if c not in ("forecast", "implied_move")]


@pytest.mark.parametrize("h", [1, 5, 10])
@pytest.mark.parametrize("fill", ["close_next", "open_next"])
@pytest.mark.parametrize("mode", ["long_short", "long_only"])
def test_class_backtest_equals_direction_forecast_backtest(h, fill, mode):
    """SC-004: the class path is the 007 engine fed the same long/flat/short decisions."""
    prices = random_prices(200, seed=h)
    p = random_proba(prices.index[30:190], seed=h)
    s = settings(fill=fill, signal_mode=mode, min_confidence=0.45)
    cls = run_class_backtest(p, prices, asset="BTC-USD", horizon=h, settings=s)
    ref = run_backtest(class_directions(p, s).astype("float64"), prices, asset="BTC-USD",
                       target="log_return", horizon=h, settings=s.with_overrides(dead_band=0.0))
    pd.testing.assert_frame_equal(cls.ledger[SHARED], ref.ledger[SHARED])
    pd.testing.assert_frame_equal(cls.summary, ref.summary)


def test_class_backtest_ignores_dead_band():
    prices = random_prices(150, seed=3)
    p = random_proba(prices.index[10:140], seed=3)
    a = run_class_backtest(p, prices, asset="BTC-USD", horizon=1, settings=settings(dead_band=0.0))
    b = run_class_backtest(p, prices, asset="BTC-USD", horizon=1, settings=settings(dead_band=0.04))
    pd.testing.assert_frame_equal(a.ledger, b.ledger)


def test_class_backtest_description_and_ledger():
    prices = random_prices(150, seed=4)
    p = random_proba(prices.index[10:140], seed=4)
    res = run_class_backtest(p, prices, asset="BTC-USD", horizon=5,
                             settings=settings(min_confidence=0.5),
                             meta={"model": "lstm_dir", "band_k": 0.25, "validation_scheme": "expanding",
                                   "evaluation": "walk_forward"})
    d = res.description
    assert (d.signal_source, d.dead_band_used, d.target, d.min_confidence, d.band_k) == \
        ("class", False, "direction", 0.5, 0.25)
    text = str(d)
    assert "band=not used (class signal)" in text and "min_conf=0.5" in text and "flat band k=0.25" in text
    assert list(res.ledger.columns) == [*LEDGER_COLUMNS, "p_down", "p_flat", "p_up"]
    assert res.ledger["implied_move"].isna().all()
    sig = res.ledger["forecast"].dropna()
    assert set(sig.unique()) <= {-1.0, 0.0, 1.0}
    on = res.ledger["p_up"].notna()
    assert on.sum() == len(p) - 1 or on.sum() > 0


@pytest.mark.parametrize("bad", ["missing", "range", "sum"])
def test_class_backtest_rejects_bad_probabilities(bad):
    prices = random_prices(120, seed=5)
    p = random_proba(prices.index[10:110], seed=5)
    if bad == "missing":
        p = p.drop(columns="p_flat")
    elif bad == "range":
        p.iloc[3] = [1.2, -0.1, -0.1]
    else:
        p.iloc[3] = [0.5, 0.5, 0.5]
    with pytest.raises(BacktestError, match="probabilit"):
        run_class_backtest(p, prices, asset="BTC-USD", horizon=1, settings=settings())


def test_forecast_backtest_reports_forecast_source():
    prices = random_prices(120, seed=6)
    f = pd.Series(0.01, index=prices.index[5:110])
    d = run_backtest(f, prices, asset="BTC-USD", target="log_return", horizon=1, settings=settings()).description
    assert (d.signal_source, d.dead_band_used, d.band_k) == ("forecast", True, None)
    assert "not used" not in str(d)
