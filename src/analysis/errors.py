"""Errors raised by the analysis layer (spec 009, contracts/analysis_api.md "Errors")."""

from __future__ import annotations

from src.data.errors import HoldoutViolationError

__all__ = ["AnalysisModeError", "ManifestError", "ManifestMismatchError", "ReportError"]


class AnalysisModeError(HoldoutViolationError):
    """An EDA / comparison / freeze entry point ran while ``holdout.mode`` is not ``dev``."""


class ManifestError(RuntimeError):
    """No active frozen manifest, or a manifest file that cannot be read."""


class ManifestMismatchError(ManifestError):
    """The current settings differ from the active frozen manifest."""

    def __init__(self, differences: list[str]):
        self.differences = list(differences)
        listing = ", ".join(self.differences)
        super().__init__(f"current settings differ from the frozen manifest in: {listing}. "
                         f"Restore them, or freeze a new manifest (development mode) before the "
                         f"holdout run.")


class ReportError(RuntimeError):
    """The report template references a table or figure that does not exist."""

    def __init__(self, missing: list[str]):
        self.missing = list(missing)
        super().__init__("the report cannot be rendered; missing: " + ", ".join(self.missing))
