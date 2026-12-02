import math

import numpy as np
import pytest

from src.validation.metrics import compute_metrics, directional_accuracy, mae, mape, rmse

TOL = 1e-9


def test_rmse_mae_hand_values():
    y = [1.0, 2.0, 4.0]
    p = [2.0, 2.0, 1.0]           # errors 1, 0, -3
    assert rmse(y, p) == pytest.approx(math.sqrt(10 / 3), abs=TOL)
    assert mae(y, p) == pytest.approx(4 / 3, abs=TOL)


def test_rmse_mae_ignore_missing_actuals():
    y = [1.0, np.nan, 4.0]
    p = [2.0, 100.0, 1.0]
    assert rmse(y, p) == pytest.approx(math.sqrt(10 / 2), abs=TOL)
    assert mae(y, p) == pytest.approx(2.0, abs=TOL)


def test_empty_is_nan():
    assert math.isnan(rmse([np.nan], [1.0]))
    assert math.isnan(mae([], []))


def test_mape_percent_and_nonpositive_excluded():
    # CL=F-style negative price and a zero price are excluded and counted
    y = [100.0, 50.0, -37.6, 0.0, np.nan]
    p = [110.0, 40.0, 10.0, 5.0, 1.0]
    value, excluded = mape(y, p)
    assert value == pytest.approx(100 * (0.1 + 0.2) / 2, abs=TOL)
    assert excluded == 2


def test_directional_accuracy_log_return_rule():
    y = [0.01, -0.02, 0.03, 0.0, 0.01, np.nan]
    p = [0.02, 0.01, 0.01, 0.05, 0.0, 0.01]
    # usable rows: 0 (hit), 1 (miss), 2 (hit); row 3 actual zero, row 4 forecast zero -> excluded;
    # row 5 has no actual -> not scored, so not counted
    acc, excluded = directional_accuracy(y, p)
    assert acc == pytest.approx(2 / 3, abs=TOL)
    assert excluded == 2


def test_directional_accuracy_price_rule():
    ref = [100.0, 100.0, 100.0, 100.0]
    y = [101.0, 99.0, 102.0, 100.0]
    p = [102.0, 101.0, 100.0, 101.0]
    # changes: actual +1 -1 +2 0 ; forecast +2 +1 0 +1 -> rows 2 and 3 excluded
    acc, excluded = directional_accuracy(y, p, ref)
    assert acc == pytest.approx(0.5, abs=TOL)
    assert excluded == 2


def test_directional_accuracy_missing_ref_excluded():
    acc, excluded = directional_accuracy([101.0, 99.0], [102.0, 98.0], [np.nan, 100.0])
    assert acc == 1.0 and excluded == 1


def test_directional_accuracy_all_excluded_is_nan_not_zero():
    acc, excluded = directional_accuracy([101.0, 99.0], [100.0, 100.0], [100.0, 100.0])
    assert math.isnan(acc) and excluded == 2


def test_compute_metrics_price_keys():
    y = np.array([101.0, 99.0, 102.0])
    p = np.array([102.0, 98.0, 101.0])
    ref = np.array([100.0, 100.0, 100.0])
    out = compute_metrics(y, p, target="price", ref=ref)
    assert list(out) == ["n_scored", "rmse", "mae", "mape", "n_mape_excluded", "dir_acc", "n_dir_excluded"]
    assert out["n_scored"] == 3
    assert out["rmse"] == pytest.approx(1.0, abs=TOL)
    assert out["mape"] == pytest.approx(100 * (1 / 101 + 1 / 99 + 1 / 102) / 3, abs=TOL)
    assert out["dir_acc"] == pytest.approx(1.0, abs=TOL)
    assert out["n_dir_excluded"] == 0 and out["n_mape_excluded"] == 0


def test_compute_metrics_log_return_has_no_mape():
    out = compute_metrics([0.01, -0.01], [0.02, 0.01], target="log_return")
    assert "mape" not in out and "n_mape_excluded" not in out
    assert out["dir_acc"] == 0.5


def test_compute_metrics_price_needs_ref():
    with pytest.raises(ValueError, match="ref"):
        compute_metrics([1.0], [1.0], target="price")


def test_compute_metrics_bad_target():
    with pytest.raises(ValueError, match="target"):
        compute_metrics([1.0], [1.0], target="volume")


def test_inputs_not_mutated():
    y = np.array([1.0, np.nan, 3.0])
    p = np.array([1.5, 2.0, 2.0])
    ref = np.array([1.0, 1.0, 1.0])
    y0, p0, r0 = y.copy(), p.copy(), ref.copy()
    compute_metrics(y, p, target="price", ref=ref)
    np.testing.assert_array_equal(y, y0)
    np.testing.assert_array_equal(p, p0)
    np.testing.assert_array_equal(ref, r0)


# ---------------------------------------------------------------- spec 011: variance scoring
from src.validation.metrics import qlike, variance_mae  # noqa: E402


def test_variance_mae_and_qlike_hand_values():
    y = [0.0004, 0.0001, 0.0009]          # squared returns
    p = [0.0002, 0.0002, 0.0003]          # variance forecasts
    assert variance_mae(y, p) == pytest.approx((0.0002 + 0.0001 + 0.0006) / 3, abs=1e-15)
    expected = np.mean([math.log(0.0002) + 2.0, math.log(0.0002) + 0.5, math.log(0.0003) + 3.0])
    assert qlike(y, p) == pytest.approx(expected, abs=TOL)
    assert qlike(y, p) < 0                # QLIKE can be negative


def test_qlike_is_minimised_by_the_true_variance():
    rng = np.random.default_rng(0)
    var = rng.uniform(1e-4, 9e-4, 20000)
    y = var * rng.standard_normal(var.size) ** 2
    assert qlike(y, var) < qlike(y, 1.5 * var)
    assert qlike(y, var) < qlike(y, 0.7 * var)


def test_variance_scores_skip_missing_actuals():
    assert qlike([0.0004, np.nan], [0.0002, -1.0]) == pytest.approx(math.log(0.0002) + 2.0)
    assert math.isnan(variance_mae([np.nan], [0.1]))


@pytest.mark.parametrize("p", [[0.0, 0.1], [np.nan, 0.1], [-0.1, 0.1]])
def test_variance_forecast_must_be_positive(p):
    with pytest.raises(ValueError, match="finite and > 0"):
        qlike([0.01, 0.02], p)


def test_realized_variance_must_be_non_negative():
    with pytest.raises(ValueError, match=">= 0"):
        variance_mae([-0.01], [0.01])
