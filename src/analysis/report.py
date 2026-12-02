"""Render the final report from its template and the saved tables (spec 009 FR-020, FR-021; R10).

Markers in the template:
- ``<!-- table:<name> -->`` is replaced by ``<tables>/<name>.md`` (label line included);
- ``<!-- holdout:meta -->`` is replaced by the active manifest fingerprint, its completed holdout
  runs and forced flag, the total completed runs across all manifests, and a warning when the
  manifest was frozen after the holdout had been seen.
Image links (``![..](path)``) are resolved relative to the output file and must exist. Every
missing item is reported at once in a single ``ReportError``.

CLI: ``python -m src.analysis.report [--profile report]``.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

from src.analysis.errors import ManifestError, ReportError
from src.analysis.manifest import active_manifest, count_completed_runs
from src.analysis.settings import AnalysisSettings, load_analysis_settings

__all__ = ["render_report", "TABLE_MARKER", "META_MARKER", "IMAGE_LINK", "main"]

TABLE_MARKER = re.compile(r"<!--\s*table:([a-z0-9_]+)\s*-->")
META_MARKER = "<!-- holdout:meta -->"
IMAGE_LINK = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")


def _holdout_meta(settings: AnalysisSettings, missing: list[str]) -> str:
    from src.analysis.holdout import holdout_runs   # avoid an import cycle at module load

    try:
        m = active_manifest(settings.outputs.manifests)
    except ManifestError:
        missing.append("holdout:manifest (no active frozen manifest)")
        return META_MARKER
    hdir = settings.outputs.holdout
    mine = [r for r in holdout_runs(hdir) if r.fingerprint == m.fingerprint and r.status == "completed"]
    if not mine:
        missing.append(f"holdout:run (no completed holdout run for manifest {m.short})")
        return META_MARKER
    forced = any(r.forced for r in mine)
    total = count_completed_runs(hdir)
    last = mine[-1]
    lines = [
        f"- **Frozen manifest:** `{m.short}` (full fingerprint `{m.fingerprint}`), created "
        f"{m.created_at}, code version `{m.code_version}`.",
        f"- **Holdout runs for this manifest:** {len(mine)} completed"
        f"{' (includes a forced re-run)' if forced else ', not forced'}; results shown are from "
        f"`{last.run_id}`, holdout {last.holdout_start} to {last.holdout_end}.",
        f"- **Completed holdout runs across all manifests:** {total}.",
    ]
    if m.prior_holdout_runs > 0:
        lines.append(f"- ⚠️ **This manifest was frozen after the holdout had been seen** "
                     f"({m.prior_holdout_runs} earlier completed holdout run(s)); treat the holdout "
                     f"results as optimistic.")
    return "\n".join(lines)


def render_report(settings: AnalysisSettings | None = None) -> Path:
    """Write ``outputs.report_out`` from ``outputs.report_template``; return the output path."""
    settings = settings or load_analysis_settings()
    out = settings.outputs.report_out
    template_path = settings.outputs.report_template
    if not template_path.is_file():
        raise ReportError([f"template:{template_path}"])
    text = template_path.read_text(encoding="utf-8")
    missing: list[str] = []

    def table(match: re.Match) -> str:
        name = match.group(1)
        path = settings.outputs.tables / f"{name}.md"
        if not path.is_file():
            missing.append(f"table:{name}")
            return match.group(0)
        return path.read_text(encoding="utf-8").strip()

    text = TABLE_MARKER.sub(table, text)
    if META_MARKER in text:
        text = text.replace(META_MARKER, _holdout_meta(settings, missing))
    for match in IMAGE_LINK.finditer(text):
        link = match.group(1)
        if re.match(r"^[a-z]+://", link):
            continue
        target = Path(link) if Path(link).is_absolute() else Path(os.path.normpath(out.parent / link))
        if not target.is_file():
            missing.append(f"figure:{link}")
    if missing:
        raise ReportError(missing)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.analysis.report",
                                     description="Render the final report from saved tables and figures.")
    parser.add_argument("--profile", default="report", help="analysis.yaml profile (default: report)")
    args = parser.parse_args(argv)
    try:
        path = render_report(load_analysis_settings(args.profile))
    except ReportError as exc:
        print("report not rendered; missing:", file=sys.stderr)
        for item in exc.missing:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
