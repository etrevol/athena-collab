"""What a problem generator actually reads and writes, taken from its C++ source.

This is the answer to "which parameters does the code use": the documentation can drift,
the source cannot. Only literal names are recognised; a name built at run time is not.
"""

from __future__ import annotations

import pathlib
import re
from dataclasses import dataclass, field

_READ = re.compile(
    r"\bpin->(GetOrAdd|Get)(Real|Integer|Boolean|String)\(\s*\"([^\"]+)\"\s*,\s*\"([^\"]+)\""
    r"\s*(?:,\s*([^;]*?))?\)\s*;?")
_HST = re.compile(r"EnrollUserHistoryOutput\(\s*[^,]+,\s*[^,]+,\s*\"([^\"]+)\"")
_UOV = re.compile(r"SetUserOutputVariableName\(\s*[^,]+,\s*\"([^\"]+)\"")


@dataclass
class Read:
    block: str
    name: str
    kind: str          # Real, Integer, Boolean, String
    default: str | None  # C++ expression, or None when the parameter is required
    line: int

    @property
    def required(self) -> bool:
        return self.default is None


@dataclass
class PgenInfo:
    path: pathlib.Path
    reads: list[Read] = field(default_factory=list)
    history: list[str] = field(default_factory=list)
    uov: list[str] = field(default_factory=list)

    def reads_key(self, block: str, name: str) -> bool:
        return any(r.block == block and r.name == name for r in self.reads)

    def by_block(self, block: str) -> list[Read]:
        seen, out = set(), []
        for r in self.reads:
            if r.block == block and r.name not in seen:
                seen.add(r.name)
                out.append(r)
        return out


def _strip_comments(text: str) -> str:
    """Blank out comments but keep line numbers."""
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def scan(path) -> PgenInfo:
    path = pathlib.Path(path)
    src = _strip_comments(path.read_text())
    info = PgenInfo(path)
    for m in _READ.finditer(src):
        line = src.count("\n", 0, m.start()) + 1
        default = m.group(5).strip() if m.group(1) == "GetOrAdd" and m.group(5) else None
        info.reads.append(Read(m.group(3), m.group(4), m.group(2), default, line))
    info.history = _HST.findall(src)
    info.uov = _UOV.findall(src)
    return info
