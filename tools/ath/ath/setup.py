"""One-time machine setup: ath on PATH, the host disk, the git hooks."""

from __future__ import annotations

import os
import pathlib
import stat

from .paths import USER_CONFIG, load_toml

DISPATCHER = """#!/usr/bin/env bash
# ath, from whichever Athena++ tree the current directory is in; the main checkout otherwise.
d="$PWD"
while [ "$d" != "/" ]; do
  if [ -x "$d/ath" ] && [ -d "$d/tools/ath" ]; then exec "$d/ath" "$@"; fi
  d="$(dirname "$d")"
done
exec "{fallback}/ath" "$@"
"""

HOOK = """#!/usr/bin/env bash
# installed by `ath setup`; shared by every worktree of this repository
root="$(git rev-parse --show-toplevel 2>/dev/null)" || exit 0
[ -x "$root/ath" ] && [ -d "$root/tools/ath" ] || exit 0
exec "$root/ath" _hook {name} "$@"
"""

POST_CHECKOUT = """#!/usr/bin/env bash
# installed by `ath setup`: link the agent instructions into a new or switched worktree
root="$(git rev-parse --show-toplevel 2>/dev/null)" || exit 0
agents="$HOME/athena-agents/install"
[ -x "$agents" ] && "$agents" --worktree "$root" --quiet
exit 0
"""


def write_user_config(values: dict) -> None:
    cfg = load_toml(USER_CONFIG) if USER_CONFIG.is_file() else {}
    cfg.update({k: v for k, v in values.items() if v})
    USER_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for k, v in cfg.items():
        if isinstance(v, str):
            lines.append(f'{k} = "{v}"')
        elif isinstance(v, bool):
            lines.append(f"{k} = {'true' if v else 'false'}")
        else:
            lines.append(f"{k} = {v}")
    USER_CONFIG.write_text("\n".join(lines) + "\n")


def install_dispatcher() -> str:
    target = pathlib.Path.home() / ".local" / "bin" / "ath"
    target.parent.mkdir(parents=True, exist_ok=True)
    main = pathlib.Path("/home/etrevol/athena-collab")
    fallback = main if (main / "ath").exists() else pathlib.Path(__file__).resolve().parents[3]
    target.write_text(DISPATCHER.replace("{fallback}", str(fallback)))
    target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return f"ath on PATH: {target} (runs the ath of the tree you are in)"


def install_hooks(tree) -> list[str]:
    import subprocess
    common = subprocess.run(["git", "-C", str(tree.root), "rev-parse", "--git-common-dir"],
                            capture_output=True, text=True).stdout.strip()
    hooks = (tree.root / common / "hooks") if not os.path.isabs(common) else pathlib.Path(common) / "hooks"
    hooks.mkdir(parents=True, exist_ok=True)
    out = []
    for name, text in (("pre-commit", HOOK.replace("{name}", "pre-commit")),
                       ("post-checkout", POST_CHECKOUT)):
        path = hooks / name
        if path.exists() and "ath setup" not in path.read_text():
            out.append(f"left {path} alone: it is not ath's")
            continue
        path.write_text(text)
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        out.append(f"hook {name}: {path}")
    return out
