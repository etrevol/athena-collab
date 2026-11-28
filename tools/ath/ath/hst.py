"""History (.hst) files, read the way they actually arrive on disk.

Athena++ appends to .hst on restart, so time can step backwards once at a join; a
machine that dies mid-write leaves a short last row or a tail of NUL bytes.
"""

from __future__ import annotations

import pathlib
import re

import numpy as np


def read(path) -> dict[str, np.ndarray] | None:
    path = pathlib.Path(path)
    names, rows = None, []
    with open(path, "rb") as fh:
        for raw in fh:
            line = raw.replace(b"\x00", b"").decode("ascii", "ignore")
            if line.startswith("#"):
                if "[1]=" in line:
                    names = re.findall(r"\[\d+\]=(\S+)", line)
                continue
            parts = line.split()
            if not parts:
                continue
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                continue
    if not names or not rows:
        return None
    rows = [r for r in rows if len(r) == len(names)]
    if not rows:
        return None
    data = np.array(rows)
    # Restart joins: keep the last row written for each time, in time order.
    t = data[:, 0]
    last = {}
    for i, ti in enumerate(t):
        last[round(ti, 13)] = i
    idx = [last[k] for k in sorted(last)]
    data = data[idx]
    return {n: data[:, i] for i, n in enumerate(names)}


def find(data_dir) -> pathlib.Path | None:
    files = sorted(pathlib.Path(data_dir).glob("*.hst"))
    return files[0] if files else None
