import pytest

from src.data.errors import DataLayerError, HoldoutViolationError
from src.validation.errors import (FoldConfigError, HoldoutModeError, HoldoutReuseWarning,
                                   WalkForwardError)


@pytest.mark.parametrize("cls,base", [
    (FoldConfigError, ValueError),
    (WalkForwardError, RuntimeError),
    (HoldoutModeError, HoldoutViolationError),
    (HoldoutModeError, DataLayerError),
    (HoldoutReuseWarning, UserWarning),
])
def test_hierarchy(cls, base):
    assert issubclass(cls, base)


@pytest.mark.parametrize("cls", [FoldConfigError, WalkForwardError, HoldoutModeError, HoldoutReuseWarning])
def test_message_kept(cls):
    assert str(cls("boom: detail")) == "boom: detail"
