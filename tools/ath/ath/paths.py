"""Where things live: the Athena++ tree, its results, and the local configuration."""

from __future__ import annotations

import os
import pathlib

try:
    import tomllib
except ImportError:                      # Python 3.10
    import tomli as tomllib

USER_CONFIG = pathlib.Path(os.environ.get("XDG_CONFIG_HOME",
                                          pathlib.Path.home() / ".config")) / "ath" / "config.toml"

DEFAULTS = {
    "slots": 4,               # memory bandwidth limits beyond ~6; more load than 4 has shut the laptop down
    "jobs": 4,                # parallel helpers: make, figure and movie workers
    "host_disk": "",          # mount of the Windows drive that holds ext4.vhdx
    "min_free_gb": 5.0,       # refuse to launch below this on the host disk
    "notify": "none",         # "windows" for a toast on completion or failure
    "formulary": "",          # path to the formulary checkout
    "athenapp": "",           # command that runs athenapp, e.g. "uv run --quiet --project ~/athenapp athenapp"
    "stall_seconds": 240,     # model time frozen this long while cycles run: hard collapse
    "soft_collapse_factor": 100.0,   # dt below dt0 / factor, sustained: soft collapse
    "soft_collapse_seconds": 300,
}


class NotInTree(RuntimeError):
    pass


def find_root(start: pathlib.Path | None = None) -> pathlib.Path:
    """The Athena++ tree that holds tools/ath, walking up from start."""
    here = pathlib.Path(start or os.getcwd()).resolve()
    for d in [here, *here.parents]:
        if (d / "configure.py").is_file() and (d / "tools" / "ath").is_dir():
            return d
    raise NotInTree(f"no Athena++ tree with tools/ath above {here}")


def load_toml(path: pathlib.Path) -> dict:
    with open(path, "rb") as fh:
        return tomllib.load(fh)


class Tree:
    """One checkout (main or worktree) and everything ath keeps in it."""

    def __init__(self, root: pathlib.Path | None = None):
        if root is None and os.environ.get("ATH_ROOT"):
            root = os.environ["ATH_ROOT"]
        self.root = pathlib.Path(root).resolve() if root else find_root()
        self.state = self.root / ".ath"
        self.config = dict(DEFAULTS)
        for path in (USER_CONFIG, self.state / "config.toml"):
            if path.is_file():
                self.config.update(load_toml(path))
        for key in ("formulary",):
            if self.config[key]:
                self.config[key] = str(pathlib.Path(self.config[key]).expanduser())

    @property
    def results(self) -> pathlib.Path:
        return self.root / "results"

    @property
    def runs_dir(self) -> pathlib.Path:
        return self.results / "runs"

    @property
    def sweeps_dir(self) -> pathlib.Path:
        return self.results / "sweeps"

    @property
    def verify_dir(self) -> pathlib.Path:
        return self.results / "verify"

    @property
    def materials(self) -> pathlib.Path:
        return self.root / "materials"

    @property
    def studies_dir(self) -> pathlib.Path:
        return self.materials / "studies"

    @property
    def problems_dir(self) -> pathlib.Path:
        return self.root / "problems"

    def problem_names(self) -> list[str]:
        return sorted(p.name for p in self.problems_dir.iterdir()
                      if (p / "problem.toml").is_file())

    def rel(self, path) -> str:
        """Path relative to the tree root when it is inside it."""
        p = pathlib.Path(path).resolve()
        try:
            return str(p.relative_to(self.root))
        except ValueError:
            return str(p)
