"""Studies: one folder per question, in materials/studies/<YYYY-MM>-<slug>/.

    README.md    the question, the answer, what each file is (Ukrainian, by hand)
    study.toml   title, kind, status, dates, problem, question, answer, runs
    plans/       campaign plans run for this study
    analysis/    scripts that turn runs into figures and numbers
    figs/        report/ (outgoing texts: <what>.<lang>.<ext>)   data/   src/   notes/
    case.toml    validation studies only: the paper, its setup, its numbers

materials/README.md is an index regenerated from the study.toml files.
"""

from __future__ import annotations

import datetime
import json
import math
import pathlib
import re

from .paths import load_toml

KINDS = ("investigation", "validation", "campaign", "verification", "report", "upstream")

README_TEMPLATE = """# {title}

**Питання.** {question}

**Відповідь.** (поки немає)

| файл / тека | що це |
|---|---|
| `study.toml` | метадані: вид, стан, прогони |
| `plans/` | плани кампаній цього дослідження (`ath sweep plans/<name>.toml`) |
| `analysis/` | скрипти, що роблять фігури й числа з прогонів |
| `figs/` | фігури |
| `report/` | тексти назовні: `<що>.<мова>.<розширення>` |
"""

CASE_TEMPLATE = """# Validation against a paper. `ath study validate {sid}` runs the plan below, measures each
# quantity and compares it with the paper's value; nothing here is free text.

problem = "{problem}"
variant = ""                      # a variant of the problem, if the setup needs one
claim   = ""                      # one sentence: what the paper states that we reproduce

[paper]
cite = ""                         # Author Year, Journal volume, page
doi  = ""
file = ""                         # materials/papers/<file>.pdf

[base]                            # parameters for every run of the validation
orbits = 10

[[run]]                           # the runs: name + parameters, as in a plan.toml
name = "reference"

# One entry per number compared. measure is one of:
#   hst:<column>:final | hst:<column>:mean | hst:<column>:change   (relative change)
#   efold:<column>                  e-folding time of a decaying column, in orbits
#   growth:<m>                      growth of |A_m| in its linear window, e-folds per orbit
#   metric:<name>                   a number from the run's health metrics
# paper_value is converted with `scale` (our units = paper_value * scale).
[[quantity]]
name        = ""
run         = "reference"
measure     = ""
paper_value = 0.0
scale       = 1.0
tolerance   = 0.1                 # relative
source      = ""                  # table / figure / equation in the paper
"""


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def all_studies(tree) -> list[dict]:
    out = []
    root = tree.studies_dir
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        meta = load_toml(d / "study.toml") if (d / "study.toml").is_file() else {}
        out.append({"id": d.name, "dir": d, **meta})
    return out


def resolve(tree, ref: str) -> pathlib.Path:
    hits = [s["dir"] for s in all_studies(tree) if ref == s["id"] or ref in s["id"]]
    if len(hits) != 1:
        raise LookupError(f"no single study matches '{ref}'" + (f" ({len(hits)} do)" if hits else ""))
    return hits[0]


def write_toml(path: pathlib.Path, meta: dict) -> None:
    def val(v):
        if isinstance(v, list):
            return "[" + ", ".join(json.dumps(x) for x in v) + "]"
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return repr(v)
        return json.dumps(str(v), ensure_ascii=False)
    path.write_text("".join(f"{k} = {val(v)}\n" for k, v in meta.items() if k not in ("id", "dir")))


def index(tree) -> pathlib.Path:
    rows = all_studies(tree)
    L = ["# materials", "",
         "Studies, papers and plans; outside git. `ath study ls` rewrites this table.", "",
         "| дослідження | вид | стан | задача | питання |", "|---|---|---|---|---|"]
    for s in rows:
        L.append(f"| [`{s['id']}`](studies/{s['id']}/README.md) | {s.get('kind', '-')} | "
                 f"{s.get('status', '-')} | {s.get('problem', '-')} | {s.get('question', s.get('title', ''))} |")
    L += ["", "- `plans/`: plans not tied to a study", "- `papers/`: PDFs, `<author>-<year>-<short-title>.pdf`",
          "- `legacy/`: superseded material, kept for provenance", ""]
    path = tree.materials / "README.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))
    return path


def new(tree, slug: str, kind: str, title: str, problem: str = "acc_disk_visc",
        question: str = "") -> pathlib.Path:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    sid = f"{datetime.date.today():%Y-%m}-{_slug(slug)}"
    sdir = tree.studies_dir / sid
    if sdir.exists():
        raise FileExistsError(f"{sid} exists")
    for sub in ("plans", "analysis", "figs", "report"):
        (sdir / sub).mkdir(parents=True)
    meta = {"title": title or slug, "kind": kind, "status": "open",
            "created": f"{datetime.date.today()}", "problem": problem,
            "question": question or "(сформулювати одним реченням)", "answer": "", "runs": []}
    write_toml(sdir / "study.toml", meta)
    (sdir / "README.md").write_text(README_TEMPLATE.format(title=meta["title"], question=meta["question"]))
    if kind == "validation":
        (sdir / "reference").mkdir()
        (sdir / "case.toml").write_text(CASE_TEMPLATE.format(sid=sid, problem=problem))
    index(tree)
    return sdir


def attach(tree, ref: str, target) -> pathlib.Path:
    sdir = resolve(tree, ref)
    meta = load_toml(sdir / "study.toml")
    rel = tree.rel(target)
    runs = list(meta.get("runs", []))
    if rel not in runs:
        runs.append(rel)
    meta["runs"] = runs
    write_toml(sdir / "study.toml", meta)
    index(tree)
    return sdir


# -- validation against a paper ---------------------------------------------------------------

def measure(run, spec: str):
    """A number from a finished run, by the measure language of case.toml."""
    import numpy as np

    from . import hst as hst_mod
    from .analysis import RunData
    kind, _, rest = spec.partition(":")
    if kind == "hst":
        col, _, how = rest.partition(":")
        h = hst_mod.read(hst_mod.find(run.data))
        y = h[col]
        return {"final": float(y[-1]), "mean": float(np.mean(y)),
                "change": float(y[-1] / y[0] - 1.0)}[how or "final"]
    if kind == "efold":
        rd = RunData(run)
        h = rd.hst
        t, y = h["time"] / rd.unit, h[rest] / h[rest][0]
        keep = y > 0.3
        k = np.polyfit(t[keep], np.log(y[keep]), 1)[0]
        return -1.0 / k if k < 0 else math.inf
    if kind == "growth":
        g = RunData(run).growth(int(rest))
        if g["efolds"] < 2:
            raise ValueError(f"only {g['efolds']:.1f} e-foldings in the linear window")
        return g["rate"]
    if kind == "metric":
        h = json.loads((run.dir / "health.json").read_text())
        return float(h["metrics"][rest])
    raise ValueError(f"unknown measure '{spec}'")


def validate(tree, ref: str, out) -> int:
    from . import runs as runs_mod
    from . import sweep
    sdir = resolve(tree, ref)
    case = load_toml(sdir / "case.toml")
    meta = load_toml(sdir / "study.toml")
    sweep_rel = meta.get("validation_sweep")
    if not sweep_rel:
        plan = {"problem": case["problem"], "tag": f"validate-{sdir.name}", "study": sdir.name,
                "note": case.get("claim", ""), "base": {**case.get("base", {}),
                                                         **({"variant": case["variant"]} if case.get("variant") else {})},
                "run": case.get("run", [])}
        plan_path = sdir / "plans" / "validation.toml"
        plan_path.parent.mkdir(exist_ok=True)
        plan_path.write_text(_plan_toml(plan))
        sd = sweep.create(tree, plan_path, log=out.say)
        sweep.launch_scheduler(tree, sd)
        meta["validation_sweep"] = tree.rel(sd)
        write_toml(sdir / "study.toml", meta)
        out.say(f"started {sd.name}; run `ath study validate {sdir.name}` again when it has finished")
        return 0
    sd = tree.root / sweep_rel
    pairs = {m["name"]: r for m, r in sweep.run_objects(sd)}
    pending = [n for n, r in pairs.items() if r.status().get("status") in runs_mod.ACTIVE]
    if pending:
        out.say(f"still running: {', '.join(pending)}")
        return 0
    rows = []
    for q in case.get("quantity", []):
        run = pairs.get(q["run"])
        paper = float(q["paper_value"]) * float(q.get("scale", 1.0))
        try:
            got = measure(run, q["measure"])
            rel = got / paper - 1.0 if paper else math.inf
            status = "ok" if abs(rel) <= float(q.get("tolerance", 0.1)) else "FAIL"
            rows.append([status, q["name"], f"{got:.4g}", f"{paper:.4g}", f"{100 * rel:+.1f}%", q.get("source", "")])
        except Exception as exc:                               # noqa: BLE001
            rows.append(["no data", q["name"], "-", f"{paper:.4g}", "-", str(exc)])
    out.table(rows, ["", "quantity", "ours", "paper", "difference", "source"])
    L = [f"# Валідація: {meta.get('title', sdir.name)}", "", f"**Стаття:** {case.get('paper', {}).get('cite', '')}  ",
         f"**Твердження:** {case.get('claim', '')}  ", f"**Прогони:** `{sweep_rel}`", "",
         "| | величина | наше | стаття | різниця | джерело |", "|---|---|---|---|---|---|"]
    L += ["| " + " | ".join(r) + " |" for r in rows]
    (sdir / "report").mkdir(exist_ok=True)
    (sdir / "report" / "validation.uk.md").write_text("\n".join(L) + "\n")
    out.say(f"written {tree.rel(sdir / 'report' / 'validation.uk.md')}")
    return 1 if any(r[0] == "FAIL" for r in rows) else 0


def _plan_toml(plan: dict) -> str:
    def val(v):
        return json.dumps(v) if isinstance(v, str) else (repr(v) if not isinstance(v, bool) else str(v).lower())
    L = [f"{k} = {val(plan[k])}" for k in ("problem", "tag", "study", "note") if plan.get(k)]
    L += ["", "[base]"] + [f"{k} = {val(v)}" for k, v in plan.get("base", {}).items()]
    for r in plan.get("run", []):
        L += ["", "[[run]]"] + [f"{k} = {val(v)}" for k, v in r.items()]
    return "\n".join(L) + "\n"


# -- command line -----------------------------------------------------------------------------

def cli(tree, a, out):
    args = a.args
    if a.action == "new":
        if not args:
            raise ValueError("ath study new <slug> [--kind K] [--title T]")
        sdir = new(tree, args[0], a.kind, a.title or args[0].replace("-", " "),
                   question=" ".join(args[1:]))
        out.say(f"created {tree.rel(sdir)}")
        out.put("study", str(sdir))
        return out.done()
    if a.action == "ls":
        rows = [[s["id"], s.get("kind", "-"), s.get("status", "-"), s.get("title", "")] for s in all_studies(tree)]
        out.table(rows, ["study", "kind", "status", "title"])
        out.put("studies", rows)
        path = index(tree)
        out.say(f"\nindex {tree.rel(path)}")
        return out.done()
    if a.action == "show":
        sdir = resolve(tree, args[0])
        meta = load_toml(sdir / "study.toml")
        for k, v in meta.items():
            out.say(f"{k:10} {v}")
        out.say(f"{'dir':10} {tree.rel(sdir)}")
        out.put("study", meta)
        return out.done()
    if a.action == "attach":
        if len(args) < 2:
            raise ValueError("ath study attach <study> <run or sweep>")
        from .cli import _target
        kind, t = _target(tree, args[1])
        path = t if kind == "sweep" else t.dir
        sdir = attach(tree, args[0], path)
        out.say(f"{tree.rel(path)} attached to {sdir.name}")
        return out.done()
    if a.action == "validate":
        return validate(tree, args[0], out)
    raise ValueError(a.action)
