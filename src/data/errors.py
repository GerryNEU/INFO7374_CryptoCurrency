"""Errors raised by the data layer and shared with the models (contracts/data_api.md)."""


class DataLayerError(Exception):
    """Base class for every data-layer error except ConfigError."""


class UnknownAssetError(DataLayerError):
    """The ticker or alias is not in configs/assets.yaml."""


class InvalidDateRangeError(DataLayerError):
    """start > end, or a date could not be parsed."""


class HoldoutViolationError(DataLayerError):
    """In dev mode, the whole requested range is on or after the holdout cutoff."""


class DataUnavailableError(DataLayerError):
    """The provider returned no data (or failed) for the requested ticker and range."""


class NotFittedError(DataLayerError):
    """A transform or model was used before fit()."""


class ConfigError(ValueError):
    """A configuration file is missing or invalid; the message names the file and key."""
