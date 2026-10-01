"""3D data as a volume in a box, rendered by marching rays through it: athena-desktop's
cube view as a still or a movie.

    auto       emission and absorption; the bulk, near the commonest value, stays
               see-through, so what stands out from it shows
    threshold  what lies above a level, softly
    mip        the largest value along each ray
    surface    the first crossing of the level, lit by the gradient

A curvilinear run is drawn in real space: rays sample the data through the coordinate
transformation, so a spherical shell looks like one and Kerr-Schild coordinates carry
their spin. A 2D axisymmetric run, (r, theta) or (R, z), is revolved about the axis.
`unwrap` draws the coordinate box instead.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import map_coordinates

from . import data as D

BG_DARK = (0.086, 0.082, 0.118)
BG_LIGHT = (0.988, 0.988, 0.984)


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / max(e1 - e0, 1e-9), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def transfer(t: np.ndarray) -> dict:
    """The data's own opacity scale: the commonest value is the background; opacity starts
    where half the cells are nearer to it and is full where all but 1% are. The level of
    threshold and surface sits halfway from the background to the top 0.5% of the data."""
    v = t[np.isfinite(t)]
    if v.size == 0:
        return {"background": 0.0, "near": 0.0, "far": 1.0, "level": 0.5}
    h, _ = np.histogram(v, bins=256, range=(0, 1))
    bg = int(np.argmax(h))
    dist = np.abs(np.arange(256) - bg)
    by_d = np.bincount(dist, weights=h, minlength=256)
    cum = np.cumsum(by_d) / v.size
    near = int(np.searchsorted(cum, 0.5))
    far = max(near + 2, int(np.searchsorted(cum, 0.99)))
    top = int(np.searchsorted(np.cumsum(h[::-1]) / v.size, 0.005))
    top = 255 - top
    level = (bg + (top - bg) / 2) / 255 if top > bg + 2 else min(0.98, bg / 255 + 0.02)
    return {"background": bg / 255, "near": near / 255, "far": min(1.0, far / 255), "level": level}


class Volume:
    """A frame's field on [0, 1] (log or linear over the colour range), with the map from a
    point in the normalised box to fractional indices of the data."""

    def __init__(self, frame, values: np.ndarray, lo: float, hi: float, log: bool, unwrap: bool = False,
                 crop: tuple | None = None):
        mesh = frame.mesh
        n3, n2, n1 = values.shape
        geo = mesh.geometry
        self.revolve = None
        if n3 == 1 and n2 > 1 and geo == "spherical":
            self.revolve = "spherical"                       # (r, theta) about z
        elif n2 == 1 and n3 > 1 and geo == "cylindrical":
            self.revolve = "cylindrical"                     # (R, z) about z
        if min(n1, n2, n3) == 1 and not self.revolve:
            raise ValueError("a volume needs 3D data, or an axisymmetric 2D run in (r, theta) or (R, z)")
        f = (lambda v: np.log10(np.maximum(v, 1e-300))) if log else (lambda v: v)
        span = (f(hi) - f(lo)) or 1.0
        t = (f(values) - f(lo)) / span
        t[~np.isfinite(values) | (values <= 0 if log else False)] = np.nan
        self.t = np.clip(t, 0.0, 1.0).astype(np.float32)
        self.frame, self.mesh = frame, mesh
        self.centres = [np.asarray(frame.x[a], float) for a in range(3)]
        self.faces = [frame.faces(a) for a in range(3)]
        self.cartesian = geo in ("cartesian", "box") or unwrap
        self.labels = D.COORD_LABELS.get(geo, ("x1", "x2", "x3")) if self.cartesian else ("x", "y", "z")
        lo_w, hi_w = self._world_bounds()
        self.crop = crop
        if crop and not self.cartesian:                     # zoom: a box of half-size crop[1]
            lo_w, hi_w = np.maximum(lo_w, -crop[1]), np.minimum(hi_w, crop[1])
        self.centre = 0.5 * (lo_w + hi_w)
        side = hi_w - lo_w
        if self.cartesian and geo not in ("cartesian",):
            side = np.where(side > 0, side, 1.0)
            self.scale = side / 2.0                          # a coordinate box fills a cube
        else:
            self.scale = np.full(3, max(side.max(), 1e-300) / 2.0)
        self.half = side / (2.0 * self.scale)
        self.lo_w, self.hi_w = lo_w, hi_w
        self.grid = None
        if not self.cartesian:
            self.grid = self._resample(int(min(192, max(96, 2 * max(n1, n2, n3)))))

    def _world_bounds(self):
        if self.cartesian:
            lo = np.array([f[0] for f in self.faces], float)
            hi = np.array([f[-1] for f in self.faces], float)
            return lo, hi
        g = [np.linspace(f[0], f[-1], 25) for f in self.faces]
        if self.revolve == "spherical":
            g[2] = np.linspace(0, 2 * np.pi, 49)
        elif self.revolve == "cylindrical":
            g[1] = np.linspace(0, 2 * np.pi, 49)
        A, B, C = np.meshgrid(*g, indexing="ij")
        x, y, z = D.to_cartesian(self.mesh, A, B, C)
        pts = np.stack([x.ravel(), y.ravel(), z.ravel()])
        return pts.min(axis=1), pts.max(axis=1)

    def _index(self, axis, q):
        c, f = self.centres[axis], self.faces[axis]
        if len(c) == 1:
            out = np.zeros_like(q)
        else:
            out = np.interp(q, c, np.arange(len(c), dtype=float))
        out[(q < f[0]) | (q > f[-1])] = np.nan
        return out

    def _resample(self, n: int) -> np.ndarray:
        """The field on a regular grid over the box: the coordinate transformation is paid
        once per snapshot, not once per ray sample and view."""
        dims = [max(16, int(round(n * h / self.half.max()))) for h in self.half]
        axes = [np.linspace(-h, h, d) for h, d in zip(self.half, dims)]
        out = np.empty(dims[::-1], np.float32)                 # (z, y, x)
        for k, z in enumerate(axes[2]):
            X, Y = np.meshgrid(axes[0], axes[1])
            p = np.stack([X, Y, np.full_like(X, z)], axis=-1)
            out[k] = self._sample_native(p)
        return out

    def sample(self, p: np.ndarray) -> np.ndarray:
        """Values at points p (..., 3) of the normalised box; NaN outside the domain."""
        if self.grid is None:
            return self._sample_native(p)
        g = self.grid
        idx = [(p[..., a] + self.half[a]) / (2 * self.half[a]) * (g.shape[2 - a] - 1) for a in range(3)]
        out = np.any(np.abs(p) > self.half + 1e-9, axis=-1)
        coords = np.stack([idx[2], idx[1], idx[0]]).reshape(3, -1)
        v = map_coordinates(g, coords, order=1, mode="nearest").reshape(out.shape)
        v[out] = np.nan
        return v

    def _sample_native(self, p: np.ndarray) -> np.ndarray:
        P = p * self.scale + self.centre
        x, y, z = P[..., 0], P[..., 1], P[..., 2]
        if self.cartesian:
            q = (x, y, z)
        elif self.revolve == "spherical":
            r = np.sqrt(x * x + y * y + z * z)
            q = (r, np.arccos(np.clip(z / np.maximum(r, 1e-300), -1, 1)), np.zeros_like(r))
        elif self.revolve == "cylindrical":
            q = (np.hypot(x, y), np.zeros_like(x), z)
        else:
            q = D.from_cartesian(self.mesh, x, y, z)
        i1 = self._index(0, q[0])
        i2 = self._index(1, q[1]) if not self.revolve == "cylindrical" else np.zeros_like(i1)
        i3 = self._index(2, q[2]) if not self.revolve == "spherical" else np.zeros_like(i1)
        bad = np.isnan(i1) | np.isnan(i2) | np.isnan(i3)
        if self.crop and not self.cartesian:
            bad |= q[0] < self.crop[0]
        bad |= np.any(np.abs(p) > self.half + 1e-9, axis=-1)    # outside the box
        coords = np.stack([np.nan_to_num(i3), np.nan_to_num(i2), np.nan_to_num(i1)])
        v = map_coordinates(self.t, coords.reshape(3, -1), order=1, mode="nearest").reshape(i1.shape)
        v[bad] = np.nan
        return v


def camera(az: float, el: float):
    a, e = math.radians(az), math.radians(el)
    c = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    up = np.array([0.0, 0.0, 1.0]) if abs(el) < 89.9 else np.array([0.0, 1.0, 0.0])
    right = np.cross(up, c)
    right /= np.linalg.norm(right)
    return c, right, np.cross(c, right)


def render(vol: Volume, cmap, mode="auto", level=None, opacity=1.0, view=(35.0, 25.0),
           res=360, steps=None, background=BG_DARK):
    """(rgb image, radius of the view, transfer parameters)."""
    c, right, up = camera(*view)
    R = float(np.linalg.norm(vol.half)) * 1.04
    n = max(vol.t.shape)
    D_ = int(steps or min(384, max(128, 3 * n)))
    tf = transfer(vol.t)
    lev = tf["level"] if level is None else float(level)
    lut = np.asarray(cmap(np.linspace(0, 1, 256)))[:, :3].astype(np.float32)
    u = np.linspace(-R, R, res, dtype=np.float32)
    s = np.linspace(R, -R, D_, dtype=np.float32)                 # front to back
    # a random start within the first step turns the banding of the slices into fine noise
    jitter = np.random.default_rng(0).random((res, res), dtype=np.float32) * (2 * R / D_)
    img = np.empty((res, res, 3), np.float32)
    bgc = np.asarray(background, np.float32)
    ds = 2 * R / D_
    chunk = max(1, int(1.0e6 // (res * D_)))                     # ~1e6 samples at a time: memory stays small
    for r0 in range(0, res, chunk):
        v_rows = u[::-1][r0:r0 + chunk]                          # top row first
        sj = s[None, None, :] - jitter[r0:r0 + len(v_rows), :, None]
        p = (u[None, :, None, None] * right + v_rows[:, None, None, None] * up
             + sj[..., None] * c)                                # (h, W, D, 3)
        t = vol.sample(p)
        valid = np.isfinite(t)
        tt = np.nan_to_num(t)
        if mode == "mip":
            m = np.where(valid, tt, -1.0).max(axis=2)
            hit = m >= 0
            col = lut[np.clip((m * 255).astype(int), 0, 255)]
            img[r0:r0 + len(v_rows)] = np.where(hit[..., None], col, bgc)
            continue
        if mode == "surface":
            above = valid & (tt >= lev)
            any_hit = above.any(axis=2)
            k = np.argmax(above, axis=2)
            h_, w_ = np.nonzero(any_hit)
            out = np.broadcast_to(bgc, (len(v_rows), res, 3)).copy()
            if h_.size:
                kk = k[h_, w_]
                base = u[w_][:, None] * right + v_rows[h_][:, None] * up
                # the crossing lies within the last step: halve it a few times
                near = sj[h_, w_, np.maximum(kk - 1, 0)]
                far = sj[h_, w_, kk]
                for _ in range(6):
                    mid = 0.5 * (near + far)
                    inside = np.nan_to_num(vol.sample(base + mid[:, None] * c), nan=-1.0) >= lev
                    far = np.where(inside, mid, far)
                    near = np.where(inside, near, mid)
                pts = base + far[:, None] * c
                e = 0.75 * ds
                g = np.stack([vol.sample(pts + e * ax) - vol.sample(pts - e * ax) for ax in np.eye(3)], axis=1)
                g = np.nan_to_num(g)
                nrm = np.linalg.norm(g, axis=1)
                light = np.where(nrm > 0, 0.35 + 0.65 * np.abs((g @ c) / np.maximum(nrm, 1e-30)), 1.0)
                hit_t = np.nan_to_num(vol.sample(pts), nan=lev)
                col = lut[np.clip((hit_t * 255).astype(int), 0, 255)] * light[:, None]
                out[h_, w_] = col
            img[r0:r0 + len(v_rows)] = out
            continue
        if mode == "threshold":
            a0 = opacity * _smoothstep(lev, min(1.0, lev + 0.15), tt)
        else:
            a0 = opacity * _smoothstep(tf["near"], tf["far"], np.abs(tt - tf["background"]))
        a0 = np.where(valid, a0, 0.0)
        a = 1.0 - np.power(1.0 - np.clip(a0, 0.0, 0.999), 256.0 / D_)
        trans = np.cumprod(1.0 - a, axis=2)
        before = np.concatenate([np.ones_like(trans[..., :1]), trans[..., :-1]], axis=2)
        w = (before * a).astype(np.float32)
        col = np.einsum("hwd,hwdc->hwc", w, lut[np.clip((tt * 255).astype(int), 0, 255)])
        acc = 1.0 - trans[..., -1]
        img[r0:r0 + len(v_rows)] = col + (1.0 - acc)[..., None] * bgc
    return np.clip(img, 0, 1), R, {**tf, "level": lev, "steps": D_}


def box_edges(vol: Volume, view):
    """The 12 edges of the box on screen, each with whether it faces the viewer."""
    c, right, up = camera(*view)
    h = vol.half
    corners = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    out = []
    for i in range(8):
        for j in range(i + 1, 8):
            if np.sum(np.abs(corners[i] - corners[j]) > 1e-12) == 1:
                a, b = corners[i], corners[j]
                depth = float(((a + b) / 2) @ c)
                out.append(((a @ right, a @ up), (b @ right, b @ up), depth, int(np.argmax(np.abs(b - a))), a, b))
    return out
