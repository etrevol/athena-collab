"""README.md of a run and REPORT.md of a sweep: generated, never edited by hand.

Prose is Ukrainian, like every report in this project; names, numbers and figure labels
stay as the code writes them. A hand-written note goes in NOTE.md beside it.
"""

from __future__ import annotations

import datetime
import json

from .health import worst

MARK = {"ok": "ok", "warn": "warn", "FAIL": "**FAIL**", "info": "info", "no data": "немає даних"}


def fmt(v) -> str:
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _duration(st: dict) -> str:
    try:
        a = datetime.datetime.fromisoformat(st["started"])
        b = datetime.datetime.fromisoformat(st["ended"])
    except (KeyError, TypeError, ValueError):
        return "-"
    s = int((b - a).total_seconds())
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def changed(spec: dict, problem) -> dict:
    """Parameters that differ from the problem's defaults, plus raw input keys."""
    out = {}
    defaults = problem.defaults() if problem else {}
    for k, v in spec.get("params", {}).items():
        if k in defaults and defaults[k] != v:
            out[k] = v
    out.update(spec.get("raw", {}))
    return out


def run_readme(tree, run, health: dict) -> str:
    spec, st = run.spec(), run.status()
    try:
        pr = run.problem(tree)
    except Exception:                                         # noqa: BLE001
        pr = None
    diff = changed(spec, pr)
    b = spec.get("build", {})
    git = b.get("git", {})
    L = [f"# {run.id}", ""]
    L.append(f"**Задача:** `{spec['problem']}`"
             + (f" (варіант `{spec['variant']}`)" if spec.get("variant") else "")
             + (f" — {pr.title}" if pr else ""))
    L.append(f"**Статус:** {st.get('status')} — {st.get('reason') or ''}  ")
    L.append(f"**Вердикт:** {MARK.get(health['verdict'], health['verdict'])}  ")
    if spec.get("sweep"):
        L.append(f"**Кампанія:** `{spec['sweep']}`, прогін `{spec.get('name')}`  ")
    L.append("")
    L.append("## Що змінено відносно типового")
    L.append("")
    if diff:
        L += [f"- `{k} = {fmt(v)}`" for k, v in diff.items()]
    else:
        L.append("Нічого: усі параметри типові.")
    L += ["", "## Здоров'я", "", "| | перевірка | значення | деталі |", "|---|---|---|---|"]
    for c in health["checks"]:
        L.append(f"| {MARK.get(c['status'], c['status'])} | {c['name']} | {fmt(c['value'])} | {c['detail']} |")
    if health.get("metrics"):
        L += ["", "## Числа", "", "| величина | значення |", "|---|---|"]
        L += [f"| {k} | {fmt(v)} |" for k, v in health["metrics"].items()]
    if pr is not None and hasattr(pr.model, "summary"):
        L += ["", "## Модель", "", "```", *pr.model.summary(spec["params"], pr.derive(spec["params"])), "```"]
    pg = run.progress()
    L += ["", "## Прогін", "",
          f"- збірка: `{' '.join(b.get('configure', []))}`, коміт `{git.get('commit', '')[:10]}`"
          + (" з незакомітченими змінами" if git.get("dirty") else ""),
          f"- тривалість {_duration(st)}, циклів {pg.get('cycle', '-')}, "
          f"модельний час {fmt(pg.get('time'))} з {fmt(spec.get('tlim'))}",
          f"- вхід: [`athinput`](athinput), лог: [`log.txt`](log.txt)"]
    figs = sorted((run.dir / "figs").glob("*.png"))
    if figs:
        L += ["", "## Фігури", ""]
        main = run.dir / "figs" / "summary.png"
        if main.is_file():
            L += ["![summary](figs/summary.png)", ""]
        L += [f"- [{f.name}](figs/{f.name})" for f in figs if f.name != "summary.png"]
    note = run.dir / "NOTE.md"
    if note.is_file():
        L += ["", "## Нотатка", "", note.read_text().strip()]
    return "\n".join(L) + "\n"


def sweep_report(tree, sweep_dir, entries: list[dict]) -> str:
    plan = json.loads((sweep_dir / "sweep.json").read_text())
    varying = plan.get("varying", [])
    L = [f"# {sweep_dir.name}", "",
         f"**Задача:** `{plan['problem']}`  ", f"**План:** [`plan.toml`](plan.toml)  ",
         f"**Прогонів:** {len(entries)}", ""]
    counts = {}
    for e in entries:
        counts[e["status"]] = counts.get(e["status"], 0) + 1
    L.append("**Стан:** " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    L.append("")
    metric_keys = []
    for e in entries:
        for k in e.get("metrics", {}):
            if k not in metric_keys:
                metric_keys.append(k)
    head = ["прогін", *varying, "статус", "вердикт", "тривалість", *metric_keys]
    L += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for e in entries:
        cells = [f"[`{e['name']}`](runs/{e['name']}/README.md)",
                 *[fmt(e["params"].get(k)) for k in varying],
                 e["status"], MARK.get(e.get("verdict", ""), e.get("verdict", "")),
                 e.get("duration", "-"),
                 *[fmt(e.get("metrics", {}).get(k)) for k in metric_keys]]
        L.append("| " + " | ".join(cells) + " |")
    bad = [e for e in entries if e.get("verdict") in ("FAIL", "warn") or e["status"] not in ("completed",)]
    if bad:
        L += ["", "## Що перевірити", ""]
        for e in bad:
            L.append(f"- `{e['name']}`: {e['status']}"
                     + (f" — {e['reason']}" if e.get("reason") else "")
                     + (f"; вердикт {e['verdict']}" if e.get("verdict") else ""))
    L += ["", "Галерея: [GALLERY.md](GALLERY.md)", ""]
    return "\n".join(L)


def gallery(entries: list[dict]) -> str:
    L = ["# Галерея", ""]
    for e in entries:
        L += [f"## {e['name']}", "", f"{e['status']}, вердикт {e.get('verdict', '-')}", ""]
        if e.get("summary_png"):
            L += [f"![{e['name']}]({e['summary_png']})", ""]
    return "\n".join(L)


def overall(entries) -> str:
    return worst([{"status": e.get("verdict", "no data")} for e in entries])
