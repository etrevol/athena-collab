"""The athinput format: <block> headers, key = value, # comments.

Kept line by line so a rewritten file reads like the one it came from. Setting a key
that is not in the file is an error: Athena++ stores and silently ignores what no code
reads, so a key added by a typo would produce a run that answers another question.
"""

from __future__ import annotations

import re

_BLOCK = re.compile(r"^\s*<([^>]+)>\s*(#.*)?$")
_ENTRY = re.compile(r"^(\s*)([A-Za-z0-9_\-]+)(\s*=\s*)(.*?)(\s*)(#.*)?$")


class UnknownKey(KeyError):
    pass


class AthInput:
    def __init__(self, lines: list[str]):
        self.lines = lines

    @classmethod
    def parse(cls, text: str) -> "AthInput":
        return cls(text.splitlines())

    @classmethod
    def read(cls, path) -> "AthInput":
        with open(path) as fh:
            return cls.parse(fh.read())

    def render(self) -> str:
        return "\n".join(self.lines) + "\n"

    def write(self, path) -> None:
        with open(path, "w") as fh:
            fh.write(self.render())

    def _walk(self):
        """(index, block, key, value) for every entry."""
        block = None
        for i, line in enumerate(self.lines):
            m = _BLOCK.match(line)
            if m:
                block = m.group(1).strip()
                continue
            if block is None or line.lstrip().startswith("#"):
                continue
            m = _ENTRY.match(line)
            if m:
                yield i, block, m.group(2), m.group(4).strip()

    def blocks(self) -> list[str]:
        return [m.group(1).strip() for line in self.lines if (m := _BLOCK.match(line))]

    def entries(self) -> list[tuple[str, str, str]]:
        return [(b, k, v) for _, b, k, v in self._walk()]

    def as_dict(self) -> dict[str, dict[str, str]]:
        out: dict[str, dict[str, str]] = {}
        for b, k, v in self.entries():
            out.setdefault(b, {})[k] = v
        return out

    def get(self, block: str, key: str, default=None):
        for _, b, k, v in self._walk():
            if b == block and k == key:
                return v
        return default

    def set(self, block: str, key: str, value) -> None:
        for i, b, k, _ in self._walk():
            if b == block and k == key:
                m = _ENTRY.match(self.lines[i])
                indent, name, eq, old, _, comment = m.groups()
                new = _format(value)
                if comment:
                    width = max(len(old), len(new)) + 1
                    self.lines[i] = f"{indent}{name}{eq}{new:<{width}}{comment}"
                else:
                    self.lines[i] = f"{indent}{name}{eq}{new}"
                return
        raise UnknownKey(f"<{block}>/{key} is not in the input file")

    def tidy(self) -> None:
        """Align the comments of each run of consecutive entries, as the stock inputs do."""
        groups, current = [], []
        for i, line in enumerate(self.lines):
            m = _ENTRY.match(line)
            if m and m.group(6) and not line.lstrip().startswith("#"):
                current.append(i)
            else:
                if current:
                    groups.append(current)
                current = []
        if current:
            groups.append(current)
        for idx in groups:
            parts = [_ENTRY.match(self.lines[i]).groups() for i in idx]
            width = max(len(f"{ind}{name}{eq}{val}") for ind, name, eq, val, _, _ in parts)
            for i, (ind, name, eq, val, _, comment) in zip(idx, parts):
                head = f"{ind}{name}{eq}{val}"
                self.lines[i] = f"{head:<{width}}  {comment}"

    def drop_block(self, block: str) -> None:
        """Remove a block and everything up to the next one."""
        out, skipping = [], False
        for line in self.lines:
            m = _BLOCK.match(line)
            if m:
                skipping = m.group(1).strip() == block
            if not skipping:
                out.append(line)
        while len(out) > 1 and out[-1] == "" and out[-2] == "":
            out.pop()
        self.lines = out


def _format(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def parse_value(text: str):
    """An override value as typed on the command line: int, float, bool or string."""
    low = text.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text
