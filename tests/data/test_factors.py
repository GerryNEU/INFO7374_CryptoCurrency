"""Factor alignment (US3; FR-013..FR-016; research.md R4) incl. leakage tests."""

import numpy as np
import pandas as pd
import pytest

from src.data.factors import attach_factor, factor_series, log_volume, reference_dates, rolling_vol
from tests.conftest import load_fixture

T = pd.Timestamp


@pytest.fixture(scope="module")
def btc_index():
    return load_fixture("btc_7d").index


@pytest.fixture(scope="module")
def spx():
    return factor_series(load_fixture("spx_weekday_holiday"), "log_return")


def test_log_return_is_computed_on_the_factor_calendar():
    raw = load_fixture("spx_weekday_holiday")
    fs = factor_series(raw, "log_return")
    # Monday's return spans the weekend: ln(Mon / Fri), not two synthetic zero returns
    assert fs.loc["2023-03-06"] == pytest.approx(np.log(raw.loc["2023-03-06", "close"] / raw.loc["2023-03-03", "close"]))
    assert T("2023-03-04") not in fs.index
    assert fs.notna().all()
    lvl = factor_series(raw, "level")
    pd.testing.assert_series_equal(lvl, raw["close"], check_names=False)
    with pytest.raises(ValueError):
        factor_series(raw, "diff")


def test_btc_weekend_rows_get_fridays_value(btc_index, spx):
    values, filled, unav = attach_factor(btc_index, spx, lag=1, ffill_max_days=4, calendar="7d")
    fri = spx.loc["2023-03-03"]
    for d in ["2023-03-04", "2023-03-05", "2023-03-06"]:      # Sat, Sun, Mon
        assert values.loc[d] == pytest.approx(fri)
    assert not filled.loc["2023-03-04"]                       # ref = Fri, which has an observation
    assert filled.loc["2023-03-05"] and filled.loc["2023-03-06"]
    assert values.loc["2023-03-03"] == pytest.approx(spx.loc["2023-03-02"])   # Fri row <- Thu
    assert not filled.loc["2023-03-03"]
    assert not unav.any()


def test_us_holiday_is_forward_filled(btc_index, spx):
    values, filled, _ = attach_factor(btc_index, spx, lag=1, ffill_max_days=4, calendar="7d")
    # 2023-02-20 is a holiday: the Tuesday row (ref = Monday) carries Friday 2023-02-17
    assert values.loc["2023-02-21"] == pytest.approx(spx.loc["2023-02-17"])
    assert filled.loc["2023-02-21"]


def test_gap_longer_than_limit_is_unavailable(btc_index):
    fs = factor_series(load_fixture("factor_long_gap"), "log_return")
    values, filled, unav = attach_factor(btc_index, fs, lag=1, ffill_max_days=4, calendar="7d")
    gap_rows = unav[unav].index
    assert gap_rows.min() == T("2023-03-09") and gap_rows.max() == T("2023-03-20")
    assert values.loc["2023-03-09":"2023-03-20"].isna().all()
    assert filled.loc["2023-03-08"] and values.loc["2023-03-08"] == pytest.approx(fs.loc["2023-03-03"])
    assert not filled.loc["2023-03-09":"2023-03-20"].any()


def test_late_starting_factor_is_unavailable_not_dropped(btc_index):
    fs = factor_series(load_fixture("eth_late_start"), "log_return")
    values, filled, unav = attach_factor(btc_index, fs, lag=1, ffill_max_days=4, calendar="7d")
    assert len(values) == len(btc_index)
    assert unav.loc[:"2023-02-16"].all()
    assert not unav.loc["2023-02-17":].any()
    assert values.loc["2023-02-17"] == pytest.approx(fs.loc["2023-02-16"])


@pytest.mark.parametrize("lag,row,source", [(0, "2023-03-03", "2023-03-03"), (1, "2023-03-03", "2023-03-02"),
                                            (2, "2023-03-03", "2023-03-01"), (2, "2023-03-06", "2023-03-03")])
def test_lag_is_configurable(btc_index, spx, lag, row, source):
    values, _, _ = attach_factor(btc_index, spx, lag=lag, ffill_max_days=4, calendar="7d")
    assert values.loc[row] == pytest.approx(spx.loc[source])


def test_reference_dates_for_first_rows():
    btc = pd.date_range("2023-01-01", periods=5, freq="D")
    assert reference_dates(btc, 2, "7d")[:2].tolist() == [T("2022-12-30"), T("2022-12-31")]
    fx = pd.bdate_range("2023-01-02", periods=5)                 # starts on a Monday
    assert reference_dates(fx, 1, "weekday")[0] == T("2022-12-30")
    assert reference_dates(fx, 0, "weekday").equals(fx)


def test_weekday_target_first_row_uses_previous_friday(spx):
    fx = load_fixture("eurusd_weekday").index
    values, filled, unav = attach_factor(fx, spx, lag=1, ffill_max_days=4, calendar="weekday")
    assert values.iloc[0] == pytest.approx(spx.loc["2022-12-30"])
    assert not unav.iloc[0]


def test_leakage_future_factor_observations_do_not_change_row(btc_index, spx):
    """Changing factor observations dated after ref(t) never changes row t."""
    values, _, _ = attach_factor(btc_index, spx, lag=1, ffill_max_days=4, calendar="7d")
    refs = reference_dates(btc_index, 1, "7d")
    for pos in range(0, len(btc_index), 7):
        tampered = spx.copy()
        tampered[tampered.index > refs[pos]] = 999.0
        v2, _, _ = attach_factor(btc_index, tampered, lag=1, ffill_max_days=4, calendar="7d")
        a, b = values.iloc[pos], v2.iloc[pos]
        assert (np.isnan(a) and np.isnan(b)) or a == b, btc_index[pos]


def test_leakage_rolling_vol_is_trailing():
    rng = np.random.default_rng(0)
    lr = pd.Series(rng.normal(0, 0.02, 200), index=pd.date_range("2023-01-01", periods=200, freq="D"))
    vol = rolling_vol(lr, (20, 60))
    assert list(vol.columns) == ["vol_20", "vol_60"]
    assert vol["vol_20"].iloc[:19].isna().all() and vol["vol_20"].iloc[19:].notna().all()
    for t in (30, 100, 150):
        tampered = lr.copy()
        tampered.iloc[t + 1:] = 5.0
        pd.testing.assert_frame_equal(rolling_vol(tampered, (20, 60)).iloc[: t + 1], vol.iloc[: t + 1])
    assert vol["vol_20"].iloc[40] == pytest.approx(lr.iloc[21:41].std())


def test_sc003_each_value_is_in_exactly_one_state(btc_index):
    for name in ["spx_weekday_holiday", "factor_long_gap", "eth_late_start"]:
        fs = factor_series(load_fixture(name), "log_return")
        values, filled, unav = attach_factor(btc_index, fs, lag=1, ffill_max_days=4, calendar="7d")
        present = values.notna() & ~filled & ~unav
        is_filled = values.notna() & filled & ~unav
        is_unav = values.isna() & unav & ~filled
        assert (present.astype(int) + is_filled.astype(int) + is_unav.astype(int) == 1).all(), name


def test_log_volume():
    v = pd.Series([0.0, 9.0, np.e - 1])
    np.testing.assert_allclose(log_volume(v), [0.0, np.log(10), 1.0])
