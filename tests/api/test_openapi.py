"""The committed OpenAPI schema matches the app (spec 013 research R5): regenerate with
``python -m src.api.openapi && npm --prefix web run gen:api``."""

from src.api import openapi


def test_committed_schema_is_current():
    assert openapi.TARGET.is_file(), "run python -m src.api.openapi"
    assert openapi.TARGET.read_text() == openapi.render(), (
        "web/src/api/openapi.json is stale: run python -m src.api.openapi && npm --prefix web run gen:api")
