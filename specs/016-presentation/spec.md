# Feature Specification: Presentation site for the team and the professor

**Feature Branch**: `016-presentation` (stacked on `015-forecast-significance`)

**Created**: 2026-12-04

**Input**: User request: a presentation, modelled on the structure of the local `UI_example/` reference
(another team's material, not copied or committed), so team members understand the system
architecture and the professor sees the project.

## User Scenarios & Testing *(mandatory)*

- **US1 (P1)**: The professor follows Route A (overview + chapters 1–5: data, models, validation,
  trading, product) in English or Chinese and sees the question, the method and the evidence.
- **US2 (P1)**: A team member follows Route B (system design): code map, the three contracts, a run
  end to end, the API, the job lifecycle, the holdout protocol, configs, tests, how to add a model.

## Requirements *(mandatory)*

- **FR-001**: Static HTML under `docs/presentation/`, bilingual on every page (one toggle, remembered).
- **FR-002**: Every number is a `data-r` key filled from `shared/results.js`, generated from
  `reports/tables` by `python -m src.analysis.presentation`; a test checks the file is current.
- **FR-003**: Local links and images resolve (tested); figures come from `reports/figures` and
  `docs/ui/real`, nothing is duplicated.
- **FR-004**: Uses the project's own visual language (broadsheet), no third-party branding.

## Success Criteria *(mandatory)*

- **SC-001**: `tests/analysis/test_presentation.py` passes (numbers current, keys exist, links
  resolve, every block bilingual).
