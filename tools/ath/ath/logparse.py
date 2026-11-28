"""Athena++'s standard output: cycle summaries, termination lines, fatal errors.

With <time>/dt_diagnostics = 0 every summary carries dt_hyperbolic and dt_parabolic, so
which constraint holds the timestep is visible without any history column.
"""

from __future__ import annotations

import re

_CYCLE = re.compile(r"^cycle=(\d+)\s+time=(\S+)\s+dt=(\S+)"
                    r"(?:\s+dt_hyperbolic=(\S+)\s+\(ratio=\S+\))?"
                    r"(?:\s+dt_parabolic=(\S+)\s+\(ratio=\S+\))?")
_TERMINATION = re.compile(r"Terminating on (time limit|cycle limit|wall-time limit|signal)")


def parse_cycle(line: str):
    """(cycle, time, dt, dt_hyperbolic, dt_parabolic) or None."""
    m = _CYCLE.match(line.strip())
    if not m:
        return None
    vals = [int(m.group(1))] + [float(x) if x else None for x in m.groups()[1:]]
    return tuple(vals)


def termination(text: str) -> str | None:
    found = _TERMINATION.findall(text)
    return found[-1] if found else None


def fatal(text: str) -> str | None:
    """The first fatal error message, or a crash signature."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "FATAL ERROR" in line:
            tail = [x.strip() for x in lines[i + 1:i + 4] if x.strip()]
            return " ".join([line.strip("# ").strip(), *tail])[:400]
    for sig in ("Segmentation fault", "Aborted", "Floating point exception", "Killed"):
        if sig in text:
            return sig
    return None


_FINAL = re.compile(r"^time=(\S+)\s+cycle=(\d+)\s*$", re.M)


def final_state(text: str):
    """(time, cycle) printed after the termination line, or None."""
    found = _FINAL.findall(text)
    return (float(found[-1][0]), int(found[-1][1])) if found else None


def series(text: str) -> list[tuple]:
    return [c for line in text.splitlines() if (c := parse_cycle(line))]


class Tail:
    """Incremental reader of a growing log file."""

    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.partial = ""

    def read(self) -> list[str]:
        try:
            with open(self.path, "rb") as fh:
                fh.seek(self.offset)
                chunk = fh.read()
                self.offset = fh.tell()
        except FileNotFoundError:
            return []
        text = self.partial + chunk.decode("utf-8", "replace")
        lines = text.split("\n")
        self.partial = lines.pop()
        return lines
