#!/usr/bin/env python3
"""One-off: bring materials/ to the study layout of ath.

    python3 tools/migrations/materials_2026_09.py [MATERIALS_DIR]            # show the plan
    python3 tools/migrations/materials_2026_09.py [MATERIALS_DIR] --apply    # do it

Idempotent: a move whose source is gone and whose target exists is skipped. Nothing is
deleted except a file byte-identical to one that is kept. Every study keeps its inner
layout where its README, scripts or shipped archive refer to it; only the outgoing texts,
the scripts at the top and loose data move, and the README is rewritten to match.
"""

from __future__ import annotations

import filecmp
import pathlib
import shutil
import sys

S = "studies"
MOVES = [
    # base-code evidence set sent to the supervisor (kept as shipped, zip included)
    ("archive-2026-09", f"{S}/2026-09-base-code-archive"),
    (f"{S}/2026-09-base-code-archive/LETTER.uk.txt", f"{S}/2026-09-base-code-archive/report/letter.uk.txt"),
    ("matrices/archive-2026-09.sh", f"{S}/2026-09-base-code-archive/plans/archive-2026-09.sh"),
    # MeshBlock round-off: investigation and the upstream issue / PR
    ("meshblock-roundoff", f"{S}/2026-09-meshblock-roundoff"),
    (f"{S}/2026-09-meshblock-roundoff/MESHBLOCK-ROUNDOFF.md", f"{S}/2026-09-meshblock-roundoff/report/meshblock-roundoff.uk.md"),
    (f"{S}/2026-09-meshblock-roundoff/ISSUE.txt", f"{S}/2026-09-meshblock-roundoff/report/issue.en.txt"),
    (f"{S}/2026-09-meshblock-roundoff/PR.txt", f"{S}/2026-09-meshblock-roundoff/report/pr.en.txt"),
    (f"{S}/2026-09-meshblock-roundoff/EMAIL.txt", f"{S}/2026-09-meshblock-roundoff/report/email.en.txt"),
    (f"{S}/2026-09-meshblock-roundoff/phi_asymmetry.py", f"{S}/2026-09-meshblock-roundoff/analysis/phi_asymmetry.py"),
    (f"{S}/2026-09-meshblock-roundoff/blockdx.cpp", f"{S}/2026-09-meshblock-roundoff/analysis/blockdx.cpp"),
    (f"{S}/2026-09-meshblock-roundoff/blockdx_output.txt", f"{S}/2026-09-meshblock-roundoff/data/blockdx_output.txt"),
    (f"{S}/2026-09-meshblock-roundoff/blockdx_scan.txt", f"{S}/2026-09-meshblock-roundoff/data/blockdx_scan.txt"),
    (f"{S}/2026-09-meshblock-roundoff/results_acc_disk_visc.txt", f"{S}/2026-09-meshblock-roundoff/data/results_acc_disk_visc.txt"),
    (f"{S}/2026-09-meshblock-roundoff/results_first_cycles.txt", f"{S}/2026-09-meshblock-roundoff/data/results_first_cycles.txt"),
    (f"{S}/2026-09-meshblock-roundoff/patches", f"{S}/2026-09-meshblock-roundoff/src/patches"),
    ("reports/MESHBLOCK-ROUNDOFF.md", f"{S}/2026-09-meshblock-roundoff/report/meshblock-roundoff.uk.md"),
    # well-balanced scheme: the supervisor's question and the reply
    ("well-balanced", f"{S}/2026-09-well-balanced"),
    (f"{S}/2026-09-well-balanced/WELL-BALANCED.md", f"{S}/2026-09-well-balanced/report/well-balanced.uk.md"),
    (f"{S}/2026-09-well-balanced/REPLY.en.txt", f"{S}/2026-09-well-balanced/report/reply.en.txt"),
    (f"{S}/2026-09-well-balanced/wb_figs.py", f"{S}/2026-09-well-balanced/analysis/wb_figs.py"),
    (f"{S}/2026-09-well-balanced/wb_compare.py", f"{S}/2026-09-well-balanced/analysis/wb_compare.py"),
    (f"{S}/2026-09-well-balanced/pgen", f"{S}/2026-09-well-balanced/src"),
    (f"{S}/2026-09-well-balanced/wb_residual.block0.bin", f"{S}/2026-09-well-balanced/data/wb_residual.block0.bin"),
    # the stability investigation behind the production generator (ZVIT)
    ("reports/ZVIT.md", f"{S}/2026-07-stability-investigation/report/zvit.uk.md"),
    ("problems_review/vl2-atmosphere-fix.md", f"{S}/2026-07-stability-investigation/notes/vl2-atmosphere-fix.uk.md"),
    ("problems_review/meshblock-internals.md", f"{S}/2026-07-stability-investigation/notes/meshblock-internals.en.md"),
    ("problems_review/meshblock-internals-ua.md", f"{S}/2026-07-stability-investigation/notes/meshblock-internals.uk.md"),
    # superseded material
    ("full_formular", "legacy/full_formular"),
]

# README text that must follow the files (study -> [(old, new)])
README_EDITS = {
    f"{S}/2026-09-base-code-archive": [("`LETTER.*.txt`", "`report/letter.*.txt`")],
    f"{S}/2026-09-meshblock-roundoff": [
        ("`MESHBLOCK-ROUNDOFF.md`", "`report/meshblock-roundoff.uk.md`"),
        ("`phi_asymmetry.py`", "`analysis/phi_asymmetry.py`"),
        ("`blockdx.cpp`", "`analysis/blockdx.cpp`"),
        ("`blockdx_output.txt`", "`data/blockdx_output.txt`"),
        ("`blockdx_scan.txt`", "`data/blockdx_scan.txt`"),
        ("`results_acc_disk_visc.txt`", "`data/results_acc_disk_visc.txt`"),
        ("`results_first_cycles.txt`", "`data/results_first_cycles.txt`"),
        ("`ISSUE.txt`, `PR.txt`, `EMAIL.txt`", "`report/issue.en.txt`, `report/pr.en.txt`, `report/email.en.txt`"),
        ("`patches/`", "`src/patches/`"),
        ("python3 phi_asymmetry.py", "python3 analysis/phi_asymmetry.py"),
        (" blockdx.cpp && ", " analysis/blockdx.cpp && "),
    ],
    f"{S}/2026-09-well-balanced": [
        ("`WELL-BALANCED.md`", "`report/well-balanced.uk.md`"),
        ("`REPLY.en.txt`", "`report/reply.en.txt`"),
        ("`wb_figs.py`", "`analysis/wb_figs.py`"),
        ("`wb_compare.py`", "`analysis/wb_compare.py`"),
        ("`pgen/acc_disk_visc_wb.cpp`", "`src/acc_disk_visc_wb.cpp`"),
        ("`pgen/wb.patch`", "`src/wb.patch`"),
        ("`wb_residual.block0.bin`", "`data/wb_residual.block0.bin`"),
        ("python3 wb_figs.py", "python3 analysis/wb_figs.py"),
        ("python3 wb_compare.py --sweep ../../results/", "python3 analysis/wb_compare.py --sweep ../../../results/"),
        ("--ref   ../../results/", "--ref   ../../../results/"),
    ],
}

STUDIES = {
    "2026-07-stability-investigation": dict(
        title="Діагностика й усунення нестабільностей тора в Athena++", kind="investigation",
        status="done", created="2026-05-05", problem="acc_disk_visc",
        question="Чому тор втрачає масу й руйнується, і що в постановці треба змінити",
        answer="Чотири причини (межа на поверхні тора, ремонт floor-ів, неузгоджена гравітація, "
               "в'язкий фронт у воронці), кожну усунено; див. report/zvit.uk.md"),
    "2026-09-base-code-archive": dict(
        title="Базова модель і набір доказів для керівника", kind="report", status="sent",
        created="2026-09-13", problem="acc_disk_visc",
        question="Зібрати відтворюваний набір прогонів, що показує поведінку базового коду",
        answer="Шість прогонів із фігурами й листом; див. README.md і report/letter.uk.txt",
        runs=["results/sweeps/sweep-20260913-213030-archive"]),
    "2026-09-meshblock-roundoff": dict(
        title="Асиметрія від розбиття на MeshBlock-и (upstream)", kind="upstream", status="done",
        created="2026-09-19", problem="acc_disk_visc",
        question="Звідки береться азимутальна асиметрія, коли сітку ріжуть на кілька блоків по phi",
        answer="Ширини блоків по phi рахуються з округленням; виправлення на гілці fix/uniform-dx; "
               "див. report/meshblock-roundoff.uk.md"),
    "2026-09-well-balanced": dict(
        title="Well-balanced схема для радіальної рівноваги", kind="investigation", status="done",
        created="2026-09-23", problem="acc_disk_visc",
        question="Чи потоки Athena++ справді не витримують радіальну рівновагу, і чи прибирає "
                 "well-balanced схема хвилі в 1D",
        answer="Так і так; див. report/well-balanced.uk.md і report/reply.en.txt",
        runs=["results/sweeps/sweep-20260923-175500-wb", "results/sweeps/sweep-20260913-213030-archive"]),
}

NEW_README = {
    "2026-07-stability-investigation": """# Діагностика й усунення нестабільностей тора

Розслідування, після якого з'явився продукційний `acc_disk_visc.cpp`: чому тор втрачав масу
й руйнувався, і що змінено (коміти `c75449b1` → `2786eeda`).

| файл | що це |
|---|---|
| `report/zvit.uk.md` | повний звіт: симптоми, метод, чотири причини, зміни, валідація |
| `notes/vl2-atmosphere-fix.uk.md` | розбір VL2 і виправлення атмосфери |
| `notes/meshblock-internals.*.md` | як влаштовані MeshBlock-и (англ. і укр.) |
""",
}


def plan(root: pathlib.Path):
    steps = []
    for src, dst in MOVES:
        s, d = root / src, root / dst
        if s.exists() and not d.exists():
            steps.append(("move", s, d))
        elif s.exists() and d.exists() and s.is_file() and filecmp.cmp(s, d, shallow=False):
            steps.append(("drop identical copy", s, d))
        elif s.exists() and d.exists():
            steps.append(("CONFLICT", s, d))
    return steps


def toml_value(v):
    if isinstance(v, list):
        return "[" + ", ".join(f'"{x}"' for x in v) + "]"
    return f'"{v}"'


def main(argv):
    apply = "--apply" in argv
    args = [a for a in argv if not a.startswith("--")]
    root = pathlib.Path(args[0] if args else "materials").resolve()
    steps = plan(root)
    for kind, s, d in steps:
        print(f"{kind:20} {s.relative_to(root)}  ->  {d.relative_to(root)}")
    if any(k == "CONFLICT" for k, _, _ in steps):
        print("conflicts: resolve by hand before --apply")
        return 1
    if not apply:
        print(f"\n{len(steps)} steps; nothing done (add --apply)")
        return 0
    for src, dst in MOVES:                       # in order: a later move may use an earlier one
        s, d = root / src, root / dst
        if s.exists() and not d.exists():
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(s), str(d))
        elif s.exists() and d.exists() and s.is_file() and filecmp.cmp(s, d, shallow=False):
            s.unlink()
    for study, edits in README_EDITS.items():
        readme = root / study / "README.md"
        if readme.is_file():
            text = readme.read_text()
            for old, new in edits:
                text = text.replace(old, new)
            readme.write_text(text)
    for study, meta in STUDIES.items():
        sdir = root / S / study
        sdir.mkdir(parents=True, exist_ok=True)
        toml = sdir / "study.toml"
        if not toml.exists():
            toml.write_text("".join(f"{k} = {toml_value(v)}\n" for k, v in meta.items()))
        if study in NEW_README and not (sdir / "README.md").exists():
            (sdir / "README.md").write_text(NEW_README[study])
    for empty in ("matrices", "reports", "problems_review"):
        p = root / empty
        if p.is_dir() and not any(p.iterdir()):
            p.rmdir()
    for d in ("plans", "papers"):
        (root / d).mkdir(exist_ok=True)
    print("done; run `ath study ls` to rebuild materials/README.md")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
