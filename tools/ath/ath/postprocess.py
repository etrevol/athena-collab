"""What happens to a run the moment Athena++ exits: check, figures, README."""

from __future__ import annotations

from . import health, report


def finish(tree, run, figs: bool | None = None) -> dict:
    rec = run.spec().get("figures", True)
    if figs is None:
        figs = bool(rec.get("list")) if isinstance(rec, dict) else bool(rec)
    h = health.check(tree, run)
    if figs:
        from . import jobs
        from .vis import draw, run_set
        entries, style = run_set(tree, run)
        name = rec.get("preset", "figures") if isinstance(rec, dict) else "figures"
        skipped = []
        try:
            with jobs.Job(tree, "figures", f"{name} set", run, total=len(entries)) as job:
                draw(tree, run, entries, style, job=job, skipped=skipped)
        except jobs.Stopped:
            run.set_status(figures_error="stopped before the set was complete")
        except Exception as exc:                               # noqa: BLE001
            run.set_status(figures_error=f"{type(exc).__name__}: {exc}")
        if skipped:
            run.set_status(figures_skipped=skipped)
    (run.dir / "README.md").write_text(report.run_readme(tree, run, h))
    return h
