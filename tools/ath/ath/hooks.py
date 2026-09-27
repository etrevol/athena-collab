"""Git hooks. pre-commit: a staged change to a problem's generator runs its quick
verification, and a FAIL stops the commit (`git commit --no-verify` overrides, knowingly).
"""

from __future__ import annotations

import pathlib
import subprocess
import sys


def run(tree, name: str, args: list[str]) -> int:
    if name != "pre-commit":
        return 0
    staged = subprocess.run(["git", "-C", str(tree.root), "diff", "--cached", "--name-only"],
                            capture_output=True, text=True).stdout.split()
    touched = {pathlib.Path(f).stem for f in staged if f.startswith("src/pgen/") and f.endswith(".cpp")}
    if not touched:
        return 0
    from .problem import Problem
    targets = []
    for name_ in tree.problem_names():
        pr = Problem(tree, name_)
        files = {pr.pgen_name, *[v["file"] for v in pr.variants.values()]}
        if files & touched:
            targets.append(name_)
    if not targets:
        return 0
    code = 0
    for problem in targets:
        print(f"ath: {problem}'s generator changed; running its quick verification", file=sys.stderr)
        r = subprocess.run([str(tree.root / "ath"), "verify", problem], cwd=tree.root)
        if r.returncode:
            code = 1
    if code:
        print("ath: quick verification FAILED; the commit is stopped. Read the REPORT.md above; "
              "`git commit --no-verify` commits anyway.", file=sys.stderr)
    return code
