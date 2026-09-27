"""Configure and build Athena++ out of tree, one directory per configure line.

Athena++'s Makefile does not track header dependencies, so building two configurations
in one tree mixes their objects. Here each configure line owns a copy of the sources
under .ath/build/<line-hash>/, rebuilt incrementally when a .cpp changes and cleaned when
any header does. Every binary is stored under the hash of its configure line and its
sources, with a build.json that says what it is.
"""

from __future__ import annotations

import datetime
import fcntl
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import time

from .paths import Tree


class BuildError(RuntimeError):
    pass


def _hash_files(paths) -> str:
    h = hashlib.sha1()
    for p in sorted(paths):
        h.update(str(p).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def _sources(root: pathlib.Path):
    src = root / "src"
    return [p for p in src.rglob("*") if p.suffix in (".cpp", ".hpp")
            and p.name != "defs.hpp"]


def git_state(root: pathlib.Path) -> dict:
    def git(*args):
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return r.stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "src", "problems"))}


def store_path(tree: Tree, pgen: str, configure: list[str]) -> tuple[pathlib.Path, str]:
    root = tree.root
    extra = [root / "configure.py", root / "Makefile.in"]
    src_hash = _hash_files(_sources(root) + extra)
    key = hashlib.sha1((" ".join(configure) + src_hash).encode()).hexdigest()[:12]
    return tree.state / "bin" / f"{pgen}-{key}", src_hash


def build(tree: Tree, pgen: str, configure: list[str], log=print, jobs: int | None = None) -> dict:
    """Return the build record of a binary for this configure line and these sources."""
    out_dir, src_hash = store_path(tree, pgen, configure)
    record_path = out_dir / "build.json"
    if (out_dir / "athena").is_file() and record_path.is_file():
        return json.loads(record_path.read_text())

    line_key = hashlib.sha1(" ".join(configure).encode()).hexdigest()[:10]
    bdir = tree.state / "build" / line_key
    bdir.mkdir(parents=True, exist_ok=True)
    with open(bdir / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (out_dir / "athena").is_file() and record_path.is_file():   # built while we waited
            return json.loads(record_path.read_text())
        t0 = time.time()
        log(f"building {' '.join(configure)}  ({tree.rel(bdir)})")
        root = tree.root
        # defs.hpp is written by configure.py inside the build copy; never copy the tree's
        subprocess.run(["rsync", "-a", "--delete", "--exclude=/defs.hpp",
                        f"{root / 'src'}/", f"{bdir / 'src'}/"], check=True)
        for name in ("configure.py", "Makefile.in"):
            shutil.copy2(root / name, bdir / name)

        headers = _hash_files([p for p in _sources(bdir) if p.suffix == ".hpp"])
        state_file = bdir / "state.json"
        state = json.loads(state_file.read_text()) if state_file.is_file() else {}
        logf = bdir / "build.log"
        with open(logf, "w") as fh:
            def run(cmd):
                fh.write("$ " + " ".join(cmd) + "\n")
                fh.flush()
                r = subprocess.run(cmd, cwd=bdir, stdout=fh, stderr=subprocess.STDOUT)
                if r.returncode:
                    raise BuildError(f"{' '.join(cmd)} failed; see {logf}")
            if state.get("configure") != configure or not (bdir / "Makefile").is_file():
                run(["python3", "configure.py", *configure])
                run(["make", "clean"])
            elif state.get("headers") != headers:
                run(["make", "clean"])
            state_file.write_text(json.dumps({"configure": configure, "headers": headers}))
            n = jobs or tree.config.get("make_jobs") or max((os.cpu_count() or 2) - 1, 1)
            make = ["make", f"-j{n}"]
            if shutil.which("ccache"):
                cxx = _makefile_var(bdir / "Makefile", "CXX") or "g++"
                if not cxx.startswith("ccache"):
                    make.append(f"CXX=ccache {cxx}")
            run(make)
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bdir / "bin" / "athena", out_dir / "athena")
        pgen_file = root / "src" / "pgen" / f"{pgen}.cpp"
        record = {
            "binary": str(out_dir / "athena"),
            "configure": configure,
            "pgen": pgen,
            "pgen_sha1": hashlib.sha1(pgen_file.read_bytes()).hexdigest(),
            "src_hash": src_hash,
            "git": git_state(root),
            "built": datetime.datetime.now().isoformat(timespec="seconds"),
            "seconds": round(time.time() - t0, 1),
        }
        record_path.write_text(json.dumps(record, indent=2) + "\n")
        log(f"built in {record['seconds']:.0f} s -> {tree.rel(out_dir / 'athena')}")
        return record


def _makefile_var(path: pathlib.Path, name: str) -> str | None:
    for line in path.read_text().splitlines():
        if line.startswith(name) and ":=" in line:
            return line.split(":=", 1)[1].strip()
    return None


def list_builds(tree: Tree) -> list[dict]:
    out = []
    for rec in sorted((tree.state / "bin").glob("*/build.json")):
        try:
            out.append(json.loads(rec.read_text()))
        except json.JSONDecodeError:
            continue
    return out
