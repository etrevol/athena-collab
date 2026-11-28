"""Free disk from finished runs without losing what they showed.

Kept always: history, inputs, logs, run records, figures, README/NOTE, and the newest
restart dump. Snapshots are thinned to an even sample; figures redrawn after pruning are
drawn from that sample, so draw first, prune afterwards.
"""

from __future__ import annotations

import numpy as np

from . import frames
from .disk import human  # noqa: F401  (re-exported for the CLI)


def plan(run_list, keep: int = 3) -> list[dict]:
    out = []
    for run in run_list:
        if run.status().get("status") in ("running", "queued"):
            continue
        delete = []
        for out_id in (1, 2):
            idx = frames.index(run.data, out_id)
            if len(idx) <= keep:
                continue
            chosen = set(np.linspace(0, len(idx) - 1, keep).round().astype(int).tolist())
            for k, (_, files) in enumerate(idx):
                if k not in chosen:
                    delete += files
        rst = sorted(run.data.glob("*.rst"), key=lambda p: p.stat().st_mtime)
        delete += rst[:-1]
        out.append({"run": run.id, "delete": [str(p) for p in delete],
                    "bytes": sum(p.stat().st_size for p in delete)})
    return out


def apply(items: list[dict]) -> None:
    import pathlib
    for item in items:
        for p in item["delete"]:
            pathlib.Path(p).unlink(missing_ok=True)
