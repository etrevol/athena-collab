"""A problem: problems/<name>/problem.toml, its model, its template, its generator.

Overrides are either parameters the problem declares (`alpha=0.01`, `orbits=50`) or raw
input keys in `block/key=value` form. Anything else is an error, and so is a raw key the
rendered input does not contain: nothing reaches Athena++ that no code will read.
"""

from __future__ import annotations

import difflib
import importlib.util
import pathlib
import sys
from dataclasses import dataclass

from . import athinput, pgen
from .paths import Tree, load_toml

KINDS = ("physical", "numerical", "run", "build")


class ProblemError(ValueError):
    pass


@dataclass
class Param:
    name: str
    default: object
    unit: str
    kind: str
    doc: str
    block: str | None = None      # set for variant parameters written straight into the input
    symbol: str = ""              # mathtext for figures, e.g. \alpha

    def coerce(self, value):
        if isinstance(value, str) and not isinstance(self.default, str):
            value = athinput.parse_value(value)
        if isinstance(self.default, bool):
            if not isinstance(value, bool):
                raise ProblemError(f"{self.name} takes true or false, not {value!r}")
            return value
        if isinstance(self.default, int):
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ProblemError(f"{self.name} takes an integer, not {value!r}")
            return value
        if isinstance(self.default, float):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ProblemError(f"{self.name} takes a number, not {value!r}")
            return float(value)
        return str(value)


def _load_module(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class Problem:
    def __init__(self, tree: Tree, name: str, variant: str | None = None):
        self.tree = tree
        self.name = name
        self.dir = tree.problems_dir / name
        if not (self.dir / "problem.toml").is_file():
            known = ", ".join(tree.problem_names()) or "none"
            raise ProblemError(f"no problem '{name}' (known: {known})")
        self.spec = load_toml(self.dir / "problem.toml")
        meta = self.spec["problem"]
        self.title = meta.get("title", name)
        self.pgen_name = meta["pgen"]
        self.configure_args = list(meta.get("configure", []))
        self.coordinates = meta.get("coordinates", "cartesian")
        self.figures = list(meta.get("figures", ["history"]))
        self.template_path = self.dir / meta.get("template", "athinput.template")
        self.model = _load_module(self.dir / "model.py", f"ath_problem_{name}_model")
        theory = self.dir / "theory.py"
        self.theory = _load_module(theory, f"ath_problem_{name}_theory") if theory.is_file() else None
        self.params: dict[str, Param] = {}
        for pname, entry in self.spec.get("params", {}).items():
            if entry.get("kind") not in KINDS:
                raise ProblemError(f"{name}: parameter {pname} has kind {entry.get('kind')!r}")
            self.params[pname] = Param(pname, entry["default"], entry.get("unit", ""),
                                       entry["kind"], entry.get("doc", ""), symbol=entry.get("symbol", ""))
        self.variants = load_toml(self.dir / "variants.toml") if (self.dir / "variants.toml").is_file() else {}
        self.variant = variant
        if variant:
            if variant not in self.variants:
                known = ", ".join(self.variants) or "none"
                raise ProblemError(f"{name} has no variant '{variant}' (known: {known})")
            self.pgen_name = self.variants[variant]["file"]
            for pname, entry in self.variants[variant].get("params", {}).items():
                self.params[pname] = Param(pname, entry["default"], entry.get("unit", ""),
                                           "physical", entry.get("doc", ""),
                                           block=entry.get("block", "problem"), symbol=entry.get("symbol", ""))

    @property
    def label(self) -> str:
        return f"{self.name}:{self.variant}" if self.variant else self.name

    @property
    def pgen_path(self) -> pathlib.Path:
        return self.tree.root / "src" / "pgen" / f"{self.pgen_name}.cpp"

    def pgen_info(self) -> pgen.PgenInfo:
        return pgen.scan(self.pgen_path)

    # -- parameters ------------------------------------------------------------------

    def defaults(self) -> dict:
        return {k: p.default for k, p in self.params.items()}

    def resolve(self, overrides: dict) -> tuple[dict, dict]:
        """Split overrides into declared parameters and raw input keys, typed."""
        params, raw = self.defaults(), {}
        for key, value in overrides.items():
            if "/" in key:
                block, _, name = key.partition("/")
                raw[(block, name)] = value
            elif key in self.params:
                params[key] = self.params[key].coerce(value)
            else:
                close = difflib.get_close_matches(key, list(self.params), n=3)
                hint = f" - did you mean {', '.join(close)}?" if close else ""
                raise ProblemError(
                    f"{self.label} has no parameter '{key}'{hint} "
                    f"(raw input keys are written block/key=value)")
        return params, raw

    def derive(self, params: dict) -> dict:
        return self.model.derive(params)

    def checks(self, params: dict, derived: dict) -> list[tuple[str, str, str]]:
        return self.model.checks(params, derived)

    def cost(self, params: dict, derived: dict) -> dict:
        return self.model.cost(params, derived) if hasattr(self.model, "cost") else {}

    def time_unit(self, params: dict, derived: dict) -> float:
        return self.model.time_unit(params, derived) if hasattr(self.model, "time_unit") else 1.0

    # -- the input file ---------------------------------------------------------------

    def render(self, params: dict, derived: dict, raw: dict | None = None) -> athinput.AthInput:
        values = dict(self.model.inputs(params, derived))
        drop = values.pop("_drop", [])
        text = self.template_path.read_text()
        formatted = {k: athinput._format(v) for k, v in values.items()}
        try:
            text = text.format_map(formatted)
        except KeyError as exc:
            raise ProblemError(f"template placeholder {exc} has no value in model.inputs") from None
        inp = athinput.AthInput.parse(text)
        for block in drop:
            inp.drop_block(block)
        for pname, par in self.params.items():
            if par.block:
                _append(inp, par.block, pname, params[pname], par.doc)
        for (block, name), value in (raw or {}).items():
            try:
                inp.set(block, name, value)
            except athinput.UnknownKey:
                raise ProblemError(
                    f"<{block}>/{name} is not in the rendered input; Athena++ would store "
                    f"it and ignore it") from None
        inp.tidy()
        return inp

    def validate(self, inp: athinput.AthInput) -> list[tuple[str, str, str]]:
        """What the generator will actually do with this input."""
        info = self.pgen_info()
        entries = inp.as_dict()
        out = []
        for name, value in entries.get("problem", {}).items():
            if not info.reads_key("problem", name):
                out.append(("FAIL", f"<problem>/{name}",
                            f"{self.pgen_path.name} never reads it: stored and ignored"))
        for r in info.reads:
            present = r.name in entries.get(r.block, {})
            if not present and r.required:
                out.append(("FAIL", f"<{r.block}>/{r.name}",
                            f"required by {self.pgen_path.name}:{r.line} and missing"))
            elif not present:
                out.append(("warn", f"<{r.block}>/{r.name}",
                            f"not in the input: {self.pgen_path.name}:{r.line} silently uses "
                            f"{r.default}"))
        return out

    # -- build ----------------------------------------------------------------------------

    def configure_line(self, params: dict) -> list[str]:
        args = [f"--prob={self.pgen_name}", *self.configure_args]
        if params.get("flux"):
            args.append(f"--flux={params['flux']}")
        if params.get("nghost") and int(params["nghost"]) != 2:
            args.append(f"--nghost={params['nghost']}")
        if int(params.get("mpi") or 0) > 0:
            args.append("-mpi")
        return args


def _append(inp: athinput.AthInput, block: str, key: str, value, doc: str = "") -> None:
    """Add a variant's parameter at the end of its block."""
    lines, current, insert = inp.lines, None, None
    for i, line in enumerate(lines):
        m = athinput._BLOCK.match(line)
        if m:
            if current == block:
                insert = i
                break
            current = m.group(1).strip()
    if insert is None:
        if current != block:
            lines.append(f"<{block}>")
        insert = len(lines)
    while insert > 0 and lines[insert - 1] == "":
        insert -= 1
    line = f"{key} = {athinput._format(value)}"
    lines.insert(insert, f"{line}  # {doc}" if doc else line)


def default_inputs(tree: Tree) -> list[tuple[str, str, str]]:
    """(problem, state, detail) of each inputs/hydro/athinput.<problem> against what the plugin
    renders at its defaults: current, stale (the keys differ) or missing. Layout is not compared."""
    out = []
    for name in tree.problem_names():
        target = tree.root / "inputs" / "hydro" / f"athinput.{name}"
        if not target.is_file():
            out.append((name, "missing", f"ath input {name} --default writes it"))
            continue
        try:
            pr = Problem(tree, name)
            p = pr.defaults()
            want = pr.render(p, pr.derive(p), {}).as_dict()
        except Exception as exc:                               # noqa: BLE001
            out.append((name, "error", f"{type(exc).__name__}: {exc}"))
            continue
        have = athinput.AthInput.read(target).as_dict()
        diff = [f"<{b}>/{k}" for b in sorted(set(want) | set(have))
                for k in sorted(set(want.get(b, {})) | set(have.get(b, {})))
                if want.get(b, {}).get(k) != have.get(b, {}).get(k)]
        out.append((name, "stale" if diff else "current",
                    (f"{len(diff)} keys differ ({', '.join(diff[:4])}{', ...' if len(diff) > 4 else ''}); "
                     f"ath input {name} --default") if diff else str(target.relative_to(tree.root))))
    return out
