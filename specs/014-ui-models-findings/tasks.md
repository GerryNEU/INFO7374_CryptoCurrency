# Tasks: Models and Findings pages, real-data screenshots, report and README

- [X] T001 Write `tests/app/test_findings.py` (verdicts from tables, cells equal formatted CSV values, provenance, missing-table handling, no loader call) and implement `src/app/findings.py`
- [X] T002 Add `views.models_view()` with a test in `tests/app/test_views.py`
- [X] T003 Add `GET /api/models` and `GET /api/findings` in `src/api/routes/meta.py`; tests in `tests/api/test_findings_api.py`; regenerate OpenAPI and fixtures
- [X] T004 [US1] Install KaTeX; implement `web/src/pages/ModelsPage.tsx` with equations, notes and settings
- [X] T005 [US2] Implement `web/src/pages/FindingsPage.tsx` with verdict cards, equity overlay, tabbed tables and provenance
- [X] T006 Add Models and Findings to the nav and routes; page tests and a11y cases in `web/src/test/a11y.test.tsx`; e2e visit
- [X] T007 [US3] Take real-data screenshots into `docs/ui/real/`
- [X] T008 [US3] Add the User interface section to `docs/report/final_report.template.md`, re-render `docs/final_report.md`, update `README.md` and `CLAUDE.md`
- [X] T009 Run all gates (pytest, web typecheck/lint/test/build/e2e)
