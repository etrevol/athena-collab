"""What happens to a run the moment Athena++ exits: check, figures, README."""

from __future__ import annotations

from . import health, report


def finish(tree, run, figs: bool | None = None) -> dict:
    if figs is None:
        figs = run.spec().get("figures", True)
    h = health.check(tree, run)
    if figs:
        try:
            from .vis import standard
            standard(tree, run)
        except Exception as exc:                               # noqa: BLE001
            run.set_status(figures_error=f"{type(exc).__name__}: {exc}")
    (run.dir / "README.md").write_text(report.run_readme(tree, run, h))
    return h
