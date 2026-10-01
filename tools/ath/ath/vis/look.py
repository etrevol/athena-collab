"""How a figure reads: its style (type, sizes, format) and every piece of text on it.

A style is a set of keys over one of the built-in ones:

    screen  sans serif; the run and the time on top, the parameters beside the figure
    paper   Times-like serif with matching mathematics, ticks inside, no grid, panels (a), (b),
            the time alone on top, PDF
    talk    large type for slides

Saved styles and figure presets live in ~/.config/ath/vis.toml (`ath vis --save-style`,
`ath vis --save-preset`, or by hand):

    default_style  = "screen"
    default_preset = "standard"          # what every run draws when it ends

    [styles.mine]
    base     = "paper"
    title    = "{field}   {time}"
    info     = "alpha, C_prime"
    info_pos = "upper right"
    labels   = { rho = "$\\Sigma$" }

    [presets.quick]
    style   = "screen"
    figures = ["history", "diagnostics", { kind = "map", fields = ["rho"], frames = "0,mid,-1" }]

Text is matplotlib mathtext. Symbols follow the run's coordinates (v_phi in cylindrical,
v_theta in spherical); units come from the problem's [units] table and are written
quantity / unit.
"""

from __future__ import annotations

import contextlib
import copy
import math
import pathlib
import re

BUILTIN = {
    "screen": {
        "font": "sans", "font_size": 9.0, "title": "{run}   {time}", "title_align": "left",
        "panel_title": "{name}", "info": "short", "info_pos": "right", "format": "png", "dpi": 150,
        "grid": True, "units": True, "labels": {}, "cmap": "classic", "size": 1.0,
    },
    "paper": {
        "font": "serif", "font_size": 9.0, "title": "{time}", "title_align": "center",
        "panel_title": "({letter})", "info": "none", "info_pos": "title", "format": "pdf", "dpi": 300,
        "grid": False, "units": True, "labels": {}, "cmap": "classic", "size": 0.85,
    },
    "talk": {
        "font": "sans", "font_size": 13.0, "title": "{time}", "title_align": "center",
        "panel_title": "{name}", "info": "short", "info_pos": "below", "format": "png", "dpi": 150,
        "grid": True, "units": True, "labels": {}, "cmap": "classic", "size": 1.2,
    },
}
INFO = ("none", "short", "physics", "full")          # or a comma-separated list of parameters
INFO_POSITIONS = ("right", "below", "title", "upper right", "upper left", "lower right", "lower left", "none")
KEYS = set(BUILTIN["screen"]) | {"base"}
PLACEHOLDERS = ("{run}", "{time}", "{t}", "{field}", "{name}", "{letter}", "{kind}", "{cycle}",
                "{problem}", "{variant}", "{<parameter>}")


# -- the user's file ----------------------------------------------------------------------------

def config_path() -> pathlib.Path:
    from ..paths import USER_CONFIG
    return USER_CONFIG.parent / "vis.toml"


def user() -> dict:
    p = config_path()
    if not p.is_file():
        return {}
    from ..paths import load_toml
    return load_toml(p)


def _saved() -> dict:
    return user().get("styles") or {}


def style_names() -> list[str]:
    return [*BUILTIN, *(k for k in _saved() if k not in BUILTIN)]


def resolve(name: str | None, _seen=()) -> dict:
    """A style's full set of keys; an unknown name is an error, not a silent default."""
    name = name or user().get("default_style") or "screen"
    saved = _saved().get(name)
    if saved is None:
        if name in BUILTIN:
            return {**copy.deepcopy(BUILTIN[name]), "name": name}
        raise ValueError(f"no style '{name}' (known: {', '.join(style_names())})")
    if name in _seen:
        raise ValueError(f"style '{name}' is its own base")
    base = resolve(saved.get("base", "screen"), _seen=(*_seen, name))
    for k, v in saved.items():
        if k == "labels":
            base["labels"] = {**base.get("labels", {}), **v}
        elif k != "base":
            base[k] = v
    base["name"] = name
    return base


def check_style(values: dict) -> None:
    bad = set(values) - KEYS
    if bad:
        raise ValueError(f"unknown style keys: {', '.join(sorted(bad))} (known: {', '.join(sorted(KEYS))})")
    if "info_pos" in values and values["info_pos"] not in INFO_POSITIONS:
        raise ValueError(f"info_pos is one of {', '.join(INFO_POSITIONS)}")
    if "font" in values and values["font"] not in ("sans", "serif"):
        raise ValueError("font is sans or serif")
    if "title_align" in values and values["title_align"] not in ("left", "center"):
        raise ValueError("title_align is left or center")


def save_style(name: str, values: dict) -> pathlib.Path:
    """Write [styles.<name>] into vis.toml, keeping everything else in the file."""
    if name in BUILTIN:
        raise ValueError(f"'{name}' is built in; save under another name with base = \"{name}\"")
    check_style(values)
    data = user()
    data.setdefault("styles", {})[name] = values
    _write(data)
    resolve(name)
    return config_path()


def save_preset(name: str, figures: list, style: str | None = None) -> pathlib.Path:
    specs(figures)
    entry = {"figures": figures}
    if style:
        resolve(style)
        entry["style"] = style
    data = user()
    data.setdefault("presets", {})[name] = entry
    _write(data)
    return config_path()


def set_default(kind: str, name: str, problem=None) -> pathlib.Path:
    """default_style or default_preset."""
    if kind == "style":
        resolve(name)
    else:
        preset(name, problem)
    data = user()
    data[f"default_{kind}"] = name
    _write(data)
    return config_path()


def _write(data: dict) -> None:
    p = config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    head = "# ath vis: styles and figure presets. `ath presets` lists them; see `ath vis --help`.\n\n"
    p.write_text(head + _toml(data))


def _toml(data: dict) -> str:
    """Enough TOML for this file: top-level scalars, then [styles.x] and [presets.x]."""
    def val(v):
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float)):
            return repr(v)
        if isinstance(v, str):
            return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(val(x) for x in v) + "]"
        if isinstance(v, dict):
            return "{ " + ", ".join(f"{_key(k)} = {val(x)}" for k, x in v.items()) + " }"
        raise TypeError(f"cannot write {type(v).__name__} to vis.toml")
    lines = [f"{_key(k)} = {val(v)}" for k, v in data.items() if not isinstance(v, dict)]
    for table in ("styles", "presets"):
        for name, body in (data.get(table) or {}).items():
            lines += ["", f"[{table}.{_key(name)}]"]
            lines += [f"{_key(k)} = {val(v)}" for k, v in body.items()]
    return "\n".join(lines) + "\n"


def _key(k: str) -> str:
    return k if re.fullmatch(r"[A-Za-z0-9_-]+", k) else '"' + k + '"'


# -- presets ----------------------------------------------------------------------------------

# what a figure entry of a preset may say, beyond its kind
SPEC_KEYS = {"kind", "name", "fields", "frames", "norm", "scale", "cmap", "r", "phi", "cut", "unwrap",
             "vectors", "contour", "along", "at", "info", "info_pos", "title", "panel_title", "xlabel",
             "ylabel", "clabel", "labels", "ylim", "vmin", "vmax", "mode", "level", "view", "res", "spin",
             "bg", "movie", "every", "fps", "style"}
KINDS = ("history", "diagnostics", "profiles", "profile", "map", "deviation", "cube", "modes", "forces",
         "spacetime", "summary")


def presets(problem=None) -> dict:
    """name -> {style, figures}. 'standard' is the problem's own list unless vis.toml redefines it;
    'none' draws nothing."""
    out = {}
    if problem is not None:
        out["standard"] = {"style": None, "figures": list(problem.figures)}
    for name, p in (user().get("presets") or {}).items():
        out[name] = {"style": p.get("style"), "figures": list(p.get("figures", []))}
    out.setdefault("none", {"style": None, "figures": []})
    return out


def preset(name: str | None, problem=None) -> dict:
    name = name or user().get("default_preset") or "standard"
    known = presets(problem)
    if name not in known:
        kinds = [k.strip() for k in name.split(",") if k.strip()]
        if kinds and all(k in KINDS for k in kinds):          # a bare list of kinds
            return {"name": name, "style": None, "figures": kinds}
        raise ValueError(f"no preset '{name}' (known: {', '.join(known)}; or a list of {', '.join(KINDS)})")
    return {"name": name, **known[name]}


def specs(figures) -> list[dict]:
    """A preset's figures as {kind, ...options}; a bare name is a kind with its defaults."""
    out = []
    for f in figures:
        d = {"kind": f} if isinstance(f, str) else dict(f)
        if d.get("kind") not in KINDS:
            raise ValueError(f"figure kind {d.get('kind')!r} is not one of {', '.join(KINDS)}")
        bad = set(d) - SPEC_KEYS
        if bad:
            raise ValueError(f"{d['kind']}: unknown keys {', '.join(sorted(bad))}")
        out.append(d)
    return out


# -- matplotlib ------------------------------------------------------------------------------------

@contextlib.contextmanager
def context(look: dict | None):
    """rcParams of one style; held while a figure is built and while it is saved."""
    import matplotlib.pyplot as plt
    from .. import style as S
    look = look or BUILTIN["screen"]
    size = float(look.get("font_size", 9.0))
    rc = {
        "font.size": size, "axes.titlesize": size + 0.5, "axes.labelsize": size,
        "xtick.labelsize": size - 1, "ytick.labelsize": size - 1, "legend.fontsize": size - 1,
        "axes.grid": bool(look.get("grid", True)), "axes.formatter.use_mathtext": True,
    }
    if look.get("font") == "serif":
        rc.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                   "mathtext.fontset": "stix", "axes.spines.top": True, "axes.spines.right": True,
                   "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                   "xtick.minor.visible": True, "ytick.minor.visible": True,
                   "axes.edgecolor": S.INK, "xtick.color": S.INK, "ytick.color": S.INK,
                   "axes.labelcolor": S.INK, "axes.linewidth": 0.7, "lines.linewidth": 1.2})
    else:
        rc.update({"font.family": "sans-serif", "mathtext.fontset": "dejavusans"})
    with plt.rc_context(rc):
        yield


# -- labels -----------------------------------------------------------------------------------------

SYMBOLS = {
    "rho": r"\rho", "press": "p", "T": r"p/\rho", "entropy": r"p\,\rho^{-\gamma}", "cs": "c_s",
    "mach": r"\mathcal{M}", "speed": "|v|", "W": "W", "vmag": "|v|", "B": "|B|", "pmag": r"B^2/2",
    "beta": r"\beta", "l": r"\ell", "omega": r"\Omega",
    "f_grav": r"f_\mathrm{grav}", "f_centr": r"f_\mathrm{centr}", "f_press": r"f_\mathrm{press}",
    "f_sum": r"f_\mathrm{sum}", "nu_applied": r"\nu", "T_rphi": r"T_{r\phi}", "resid_r": r"\partial_t(\rho v_r)",
}
NAMES = {
    "rho": "density", "press": "pressure", "T": "temperature, p/rho", "entropy": "entropy", "cs": "sound speed",
    "mach": "Mach number", "speed": "speed", "W": "Lorentz factor", "vmag": "speed", "B": "magnetic field",
    "pmag": "magnetic pressure", "beta": "plasma beta", "l": "specific angular momentum",
    "omega": "angular velocity",
}
AXES = {"cartesian": ("x", "y", "z"), "cylindrical": ("r", r"\phi", "z"),
        "spherical": ("r", r"\theta", r"\phi"), "box": ("1", "2", "3")}
AXIS_NAMES = {"cartesian": ("x", "y", "z"), "cylindrical": ("radial", "azimuthal", "vertical"),
              "spherical": ("radial", "polar", "azimuthal"), "box": ("x1", "x2", "x3")}
COORDINATES = {"cartesian": ("x", "y", "z"), "cylindrical": ("r", r"\phi", "z"),
               "spherical": ("r", r"\theta", r"\phi"), "box": ("x_1", "x_2", "x_3")}
ANGLES = {r"\phi", r"\theta"}
POSITIVE = {"rho", "press", "T", "entropy", "cs", "mach", "speed", "W", "beta"}
# the [units] entry each field is measured in
DIMENSION = {"rho": "density", "press": "pressure", "vel1": "velocity", "vel2": "velocity",
             "vel3": "velocity", "cs": "velocity", "speed": "velocity", "T": "specific_energy",
             "mom1": "momentum", "mom2": "momentum", "mom3": "momentum", "l": "angular_momentum",
             "omega": "frequency"}
COLUMNS = {
    "time": ("t", "time"), "dt": (r"\Delta t", "time_code"), "mass": ("M", "mass_code"),
    "disk_mass": (r"M_\mathrm{torus}", "mass"), "mdot_in": (r"\dot M_\mathrm{in}", "mass_rate"),
    "mdot_out": (r"\dot M_\mathrm{out}", "mass_rate"), "m_in": (r"M_\mathrm{in}", "mass"),
    "m_out": (r"M_\mathrm{out}", "mass"), "n_dfloor": (r"N_{\rho,\mathrm{floor}}", None),
    "n_pfloor": (r"N_{p,\mathrm{floor}}", None), "rho_min": (r"\rho_\mathrm{min}", "density"),
    "p_min": (r"p_\mathrm{min}", "pressure"), "dt_hyd": (r"\Delta t_\mathrm{hyd}", "time_code"),
    "dt_visc": (r"\Delta t_\mathrm{visc}", "time_code"), "1-mom": (r"P_1", "momentum_code"),
    "2-mom": (r"P_2", "momentum_code"), "3-mom": (r"P_3", "momentum_code"), "1-KE": (r"E_{\mathrm{k},1}", None),
    "2-KE": (r"E_{\mathrm{k},2}", None), "3-KE": (r"E_{\mathrm{k},3}", None), "tot-E": ("E", None),
}
RELATIVE = ("disk_mass", "mass", "tot-E", "1-mom", "2-mom", "3-mom")


def _math(s: str) -> bool:
    """One mathtext expression and nothing else: usable as a symbol inside other formulas."""
    return s.startswith("$") and s.endswith("$") and s.count("$") == 2


class Labels:
    """Every piece of text on one figure, from the style, the run's coordinates, the problem's
    [units] and the overrides in opts."""

    def __init__(self, view, look: dict, opts=None):
        self.view, self.look = view, look
        self.overrides = dict(look.get("labels") or {})
        if opts is not None and getattr(opts, "labels", None):
            self.overrides.update(opts.labels)
        self.units = _units(view) if look.get("units", True) else {}
        if look.get("units", True) and "time" not in self.units and view.unit_label not in ("t", ""):
            self.units["time"] = r"\mathrm{" + view.unit_label.rstrip("s") + "}"
        self.geometry = view.mesh.geometry
        self._time_fmt = None
        self._problem = None

    # symbols and names
    def symbol(self, name: str) -> str:
        o = self.overrides.get(name)
        if o and _math(o):
            return o[1:-1]
        axes = AXES.get(self.geometry, AXES["box"])
        if name[:-1] in ("vel", "mom", "Bcc") and name[-1] in "123":
            sub = axes[int(name[-1]) - 1]
            return {"vel": "v_{%s}", "mom": r"\rho v_{%s}", "Bcc": "B_{%s}"}[name[:-1]] % sub
        return SYMBOLS.get(name, r"\mathrm{" + name.replace("_", r"\_") + "}")

    def name(self, name: str) -> str:
        if name[:-1] in ("vel", "mom", "Bcc") and name[-1] in "123":
            which = AXIS_NAMES.get(self.geometry, AXIS_NAMES["box"])[int(name[-1]) - 1]
            return f"{which} " + {"vel": "velocity", "mom": "momentum", "Bcc": "field"}[name[:-1]]
        return NAMES.get(name, name)

    def _unit(self, dim: str | None) -> str:
        return self.units.get(dim, "") if dim else ""

    @staticmethod
    def _with_unit(sym: str, unit: str) -> str:
        return f"${sym}$" + (f" / ${unit}$" if unit else "")

    def field(self, name: str, norm: str = "none") -> str:
        """Axis or colour-bar label: an override, else symbol / unit, or the deviation's form."""
        key = name if norm == "none" else f"{name}:{norm}"
        o = self.overrides.get(key)
        if o and (norm != "none" or not _math(o)):          # a bare $symbol$ only renames it
            return o
        s = self.symbol(name)
        positive = name in POSITIVE
        if norm == "azimuthal":
            ang = self.azimuth()
            return (rf"${s}/\langle {s}\rangle_{{{ang}}} - 1$" if positive
                    else rf"${s} - \langle {s}\rangle_{{{ang}}}$")
        if norm == "initial":
            return f"${s}/{s}(0) - 1$" if positive else f"${s} - {s}(0)$"
        return self._with_unit(s, self._unit(DIMENSION.get(name)))

    def azimuth(self) -> str:
        return {"cylindrical": r"\phi", "spherical": r"\phi"}.get(self.geometry, "y")

    def coordinate(self, axis: int, drawn: str | None = None) -> str:
        """Label of a coordinate axis; drawn = 'x', 'y', 'R' or 'z' for a plane drawn in real space."""
        s = drawn if drawn else COORDINATES.get(self.geometry, COORDINATES["box"])[axis]
        key = s.strip("\\")
        if key in self.overrides:
            return self.overrides[key]
        if s in ANGLES:
            return f"${s}$"
        return self._with_unit(s, self._unit("length"))

    def time_axis(self) -> str:
        if "time" in self.overrides:
            return self.overrides["time"]
        return self._with_unit("t", self._unit("time"))

    def column(self, name: str, relative: bool = False) -> str:
        if name in self.overrides:
            return self.overrides[name]
        sym = self.column_symbol(name)[1:-1]
        if relative:
            return f"${sym}/{sym}(0) - 1$"
        return self._with_unit(sym, self._unit(COLUMNS.get(name, ("", None))[1]))

    def column_symbol(self, name: str) -> str:
        o = self.overrides.get(name)
        if o and _math(o):
            return o
        return "$" + COLUMNS.get(name, (r"\mathrm{" + name.replace("_", r"\_") + "}", None))[0] + "$"

    # time: a fixed number of decimals and a fixed slot, so a movie's title stands still
    def _fmt(self):
        if self._time_fmt is None:
            v = self.view
            try:
                n = len(v.index())
                t_end = max(abs(v.time_of(n - 1)), 1e-300) / v.unit
                step = t_end / max(n - 1, 1)
            except Exception:                                 # noqa: BLE001
                t_end, step = 1.0, 0.1
            dec = 0 if step >= 1 else min(4, math.ceil(-math.log10(step) - 1e-9))
            self._time_fmt = (dec, len(f"{t_end:.{dec}f}"))
        return self._time_fmt

    def time_value(self, t_code: float) -> str:
        return f"{t_code / self.view.unit:.{self._fmt()[0]}f}"

    def widest_time(self) -> str:
        dec, width = self._fmt()
        return "0" * (width - dec - 1) + "." + "0" * dec if dec else "0" * width

    def time(self, t_code: float) -> str:
        unit = self._unit("time")
        return f"$t$ = {self.time_value(t_code)}" + (f" ${unit}$" if unit else "")

    # the title and the parameter block
    def values(self, frame=None, kind="", field="", letter="") -> dict:
        spec = self.view.spec or {}
        out = {k: _fmt(v) for k, v in spec.get("params", {}).items()}
        out.update({"run": self.view.run.id, "problem": spec.get("problem", ""),
                    "variant": spec.get("variant") or "", "kind": kind,
                    "field": f"${self.symbol(field)}$" if field else "", "name": self.name(field) if field else "",
                    "letter": letter, "cycle": frame.cycle if frame is not None else ""})
        return out

    def title_parts(self, template: str | None, frame=None, kind="", field="") -> tuple:
        """(before, time value, after) of the title; the value goes in a slot of fixed width."""
        tpl = self.look.get("title", "") if template is None else template
        info = self.info_lines() if self.look.get("info_pos") == "title" else []
        if not tpl and not info:
            return ("", "", "")
        vals = self.values(frame, kind, field)
        value, slot = "", None
        if frame is not None:
            unit = self._unit("time")
            value = self.time_value(frame.time)
            for ph, pre, post in (("{time}", "$t$ = ", f" ${unit}$" if unit else ""), ("{t}", "", "")):
                if ph in tpl:
                    a, _, b = tpl.partition(ph)
                    slot = (a + pre, post + b)
                    break
        if slot is None:
            slot, value = (re.sub(r"\s*\{t(ime)?\}\s*", " ", tpl), ""), ""
        before, after = (_format(s, vals) for s in slot)
        if info:
            after = (after + ",   " if (before + value + after).strip() else "") + ",  ".join(info)
        if not value:
            before, after = (before + after).strip(), ""
        return (before, value, after)

    def title(self, template: str | None = None, frame=None, kind="", field="") -> str:
        a, v, b = self.title_parts(template, frame, kind, field)
        return f"{a}{v}{b}".strip()

    def panel(self, field: str, index: int, kind: str = "") -> str:
        tpl = self.look.get("panel_title", "{name}")
        letter = "abcdefghijklmnopqrstuvwxyz"[index % 26]
        return _format(tpl, self.values(None, kind, field, letter)) if tpl else ""

    def info_lines(self) -> list[str]:
        what = self.look.get("info", "short")
        if what in ("none", "", None):
            return []
        p = (self.view.spec or {}).get("params", {})
        pr = self.problem()
        if pr is not None:
            symbols = {k: v.symbol for k, v in pr.params.items() if getattr(v, "symbol", "")}
            phys = [k for k, v in pr.params.items() if v.kind == "physical"]
            changed = [k for k in pr.params if pr.params[k].default != p.get(k)]
        else:
            symbols, phys, changed = {}, list(p)[:6], []
        if what == "short":
            keys = [k for k in phys if k in changed][:6] or phys[:4]
        elif what == "physics":
            keys = phys
        elif what == "full":
            keys = list(p)
        else:
            keys = [k.strip() for k in str(what).split(",") if k.strip()]
        out = [f"${symbols[k]}$ = {_fmt(p[k])}" if k in symbols else f"{k} = {_fmt(p[k])}"
               for k in keys if k in p]
        if what in ("short", "physics"):
            dims = [str(b[2]) for b in self.view.mesh.bounds if b[2] > 1]
            if dims:
                out.append(r"$N$ = " + r"$\times$".join(dims))
            if not p and self.view.mesh.coord != "cartesian":
                out.append(self.view.mesh.coord + (f", $a$ = {self.view.mesh.spin:g}" if self.view.mesh.spin else ""))
        return out

    def problem(self):
        if self._problem is None:
            try:
                self._problem = self.view.run.problem(_tree())
            except Exception:                                 # noqa: BLE001
                self._problem = False
        return self._problem or None


def _format(tpl: str, values: dict) -> str:
    """str.format that leaves an unknown {name} as it is."""
    return re.sub(r"\{(\w+)\}", lambda m: str(values.get(m.group(1), m.group(0))), tpl)


def _fmt(v) -> str:
    if isinstance(v, float):
        s = f"{v:.3g}"
        if "e" in s:
            m, e = s.split("e")
            return rf"$10^{{{int(e)}}}$" if m == "1" else rf"${m}\times10^{{{int(e)}}}$"
        return f"{v:.4g}"
    return str(v)


def _units(view) -> dict:
    try:
        return dict(view.run.problem(_tree()).spec.get("units", {}))
    except Exception:                                         # noqa: BLE001
        return {}


def _tree():
    from ..paths import Tree
    return Tree()


# -- placing text on the figure ----------------------------------------------------------------------

def _width(fig, text: str, **kw) -> float:
    """Width of a text in figure fractions."""
    if not text:
        return 0.0
    t = fig.text(0, 0, text, **kw)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.bbox.width
    t.remove()
    return w


def place_title(fig, lab: Labels, frame=None, kind="", field="", template=None, color=None) -> float:
    """Draw the title with the time in a slot as wide as the widest time of the run, so that
    nothing moves from frame to frame. Returns the height it takes, in figure fractions."""
    from .. import style as S
    before, value, after = lab.title_parts(template, frame, kind, field)
    if not (before or value or after):
        return 0.0
    size = float(lab.look.get("font_size", 9.0)) + 1.0
    kw = dict(fontsize=size, color=color or S.INK, va="baseline")      # one baseline for the three pieces
    slot = _width(fig, lab.widest_time(), **kw) if value else 0.0
    # a trailing space has no extent of its own: measure it against a bar
    wb = _width(fig, before + "|", **kw) - _width(fig, "|", **kw) if before else 0.0
    wa = _width(fig, after, **kw)
    total = wb + slot + wa
    x0 = 0.5 - total / 2 if lab.look.get("title_align") == "center" else 0.012
    y = 1 - 1.25 * size / 72 / fig.get_figheight()
    fig.text(x0, y, before, ha="left", **kw)
    if value:
        fig.text(x0 + wb + slot, y, value, ha="right", **kw)
        fig.text(x0 + wb + slot, y, after, ha="left", **kw)          # starts with its own space
    return 2.0 * size / 72 / fig.get_figheight()


def place_info(fig, axs, lab: Labels, color=None) -> tuple:
    """The parameter block where the style puts it; returns the rect left for the axes."""
    from .. import style as S
    pos = lab.look.get("info_pos", "right")
    lines = lab.info_lines()
    if not lines or pos in ("none", "title"):
        return (0, 0, 1, 1)
    size = float(lab.look.get("font_size", 9.0)) - 1
    ink = color or S.INK2
    box = dict(boxstyle="round,pad=0.5", fc=S.SURFACE if color is None else "none", ec=S.GRID, lw=0.6)
    if pos == "right":
        w = max(_width(fig, t, fontsize=size) for t in lines) + 0.03
        fig.text(1 - w + 0.008, 0.5, "\n".join(lines), ha="left", va="center", fontsize=size, color=ink,
                 linespacing=1.6, bbox=box)
        return (0, 0, 1 - w, 1)
    if pos == "below":
        fig.text(0.5, 0.012, "     ".join(lines), ha="center", va="bottom", fontsize=size, color=ink)
        return (0, 2.4 * size / 72 / fig.get_figheight(), 1, 1)
    ax = list(getattr(axs, "flat", axs))[0] if hasattr(axs, "__len__") or hasattr(axs, "flat") else axs
    vert, horiz = pos.split()
    ax.text(0.97 if horiz == "right" else 0.03, 0.96 if vert == "upper" else 0.04, "\n".join(lines),
            transform=ax.transAxes, ha=horiz, va="top" if vert == "upper" else "bottom",
            fontsize=size, color=ink, linespacing=1.5, bbox=box, zorder=10)
    return (0, 0, 1, 1)


def finish(fig, axs, lab: Labels, frame=None, kind="", field="", template=None, color=None) -> None:
    """Title, parameter block and layout, in that order."""
    top = place_title(fig, lab, frame, kind, field, template, color)
    rect = place_info(fig, axs, lab, color)
    fig.tight_layout(rect=(rect[0], rect[1], rect[2], 1 - top))
