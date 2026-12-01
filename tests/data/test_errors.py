import pytest

from src.data import errors

DATA_ERRORS = ["UnknownAssetError", "InvalidDateRangeError", "HoldoutViolationError",
               "DataUnavailableError", "NotFittedError"]


@pytest.mark.parametrize("name", DATA_ERRORS)
def test_data_errors_share_a_base(name):
    cls = getattr(errors, name)
    assert issubclass(cls, errors.DataLayerError)
    assert str(cls("boom: BTC-USD 2020-01-01..2020-02-01")) == "boom: BTC-USD 2020-01-01..2020-02-01"


def test_config_error_is_value_error():
    assert issubclass(errors.ConfigError, ValueError)
    assert not issubclass(errors.ConfigError, errors.DataLayerError)
    assert str(errors.ConfigError("data.yaml: holdout.mode")) == "data.yaml: holdout.mode"
