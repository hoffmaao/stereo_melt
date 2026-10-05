r"""Elevation observations as a graph: epoch nodes, pixel nodes, observation edges.

A repeat-elevation stack is a bipartite graph. An **epoch** node is one
acquisition -- a REMA strip, a CryoSat-2 swath pass, an ICESat-2 RGT x cycle,
an IceBridge flight -- with its time, its source and an error model (:class:`NodeModel`):
what its datum may do (a tilted plane, an offset, a bias shared with every pass of
the same sensor) and how noisy one of its observations is. A **pixel** node
carries the surface, a per-pixel time series ``z_p(t) = sum_j c_pj phi_j(t)``
(a line by default; :class:`TimeBasis`). An **observation** is the edge joining
the epoch that measured a pixel to that pixel. Two epochs that share pixels are
neighbours -- the overlap network of an InSAR small-baseline stack -- listed by
:meth:`EpochGraph.edges`.

:func:`stereo_melt.graph.adjust` solves every epoch's datum parameters together
with the surface. A precise sensor (ICESat-2, IceBridge lidar) then corrects a
strip it overlaps; a biased one (CryoSat-2 swath) gets its bias from the whole
network instead of from one-way referencing to the strips; a strip without
grounded control is anchored by whatever altimetry crosses it. With strip nodes
only, a linear surface and the tilt fit's priors, the problem is
:func:`stereo_melt.coregister.tilt.fit_tilt_stack`'s, and it is solved to the
same answer (``tests/gate_epoch_graph.py``).

Observation model for observation ``i`` of epoch ``k`` at pixel ``p``::

    z_i - zref_p = sum_j c_pj phi_j(t_k)                       (surface)
                 + a_k + ax_k (x_p - xbar_k) + ay_k (y_p - ybar_k)   (epoch datum)
                 + beta_g(k)                                   (shared bias, if any)
                 + sum_m A_im f_m                              (correction fields, if any)
                 + noise, std obs_sigma_k / sqrt(w_i)

with ``zref_p`` the per-pixel temporal median (subtracted for conditioning, as in
the tilt fit), ``(xbar_k, ybar_k)`` the centroid of the epoch's observations,
``phi`` the time basis, ``w_i`` a relative weight (1 unless set) and ``f`` the
node values of the graph's :class:`GridField` s. Storage is compact: only finite
observations inside the observation domain, as flat arrays, so a stack of
thousands of epochs costs memory in proportion to its observations.

**Thickness observations** (radar sounding; :meth:`EpochGraph.add_thickness`)
join the same pixel nodes. Over floating ice a thickness ``H`` measured at time
``t_k`` sees the pixel's surface (freeboard) ``s_p`` through flotation::

    H_i / r = s_p(t_k) - (1 - c / r) d_p + b_k + noise,      r = rho_w / (rho_w - rho_i)

with ``d_p`` the firn air content and ``c`` the fraction of the firn air column
the thickness still contains: ``1/n`` for a sounder whose two-way time is
converted with the ice permittivity throughout (the firn reads short by
``d (n - 1)/n``). ``d_p`` is a prior map plus a correction field the adjustment
estimates, ``b_k`` the sounder's bias for that node (a flight), in surface
metres. Written in surface metres a thickness row is an elevation row of an
offset-only node plus a field term, so the solver treats both alike; the node
table's ``unit_scale`` (``r``) takes a thickness node's offset back to metres of
thickness.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xarray as xr

FORMAT = "stereo_melt.epoch_graph/2"


@dataclass(frozen=True)
class NodeModel:
    r"""Error model of one class of epoch.

    ``plane``: the datum may tilt (offset + x/y slopes, gated by the graph's
    ``min_width``) rather than only shift. ``ez``, ``ex``, ``ey``: prior std of
    the offset (m) and slopes (m/m). ``obs_sigma``: std of one observation (m);
    rows are weighted ``1/obs_sigma**2``. ``group``: name of a bias shared by
    every node of this class (a sensor's penetration bias, say), estimated with
    prior std ``group_sigma``; ``None`` = no shared bias.
    """
    plane: bool = True
    ez: float = 0.1
    ex: float = 2e-6
    ey: float = 2e-6 / 3.0
    obs_sigma: float = 1.0
    group: str | None = None
    group_sigma: float = 10.0


@dataclass(frozen=True)
class TimeBasis:
    r"""Per-pixel time basis, evaluable at any time (nodes added after the build included).

    ``kind="linear"``: ``[1, t - centre]`` in days from ``origin`` -- the tilt fit's
    line, ``centre`` the mean epoch time. ``kind="hat"``: piecewise-linear hats on
    ``knots`` (days from ``origin``), held constant beyond the end knots.
    """
    kind: str
    origin: str
    centre: float = 0.0
    knots: tuple = ()

    @property
    def names(self) -> list[str]:
        if self.kind == "linear":
            return ["intercept", "trend_per_day"]
        return [f"knot_{k}" for k in range(len(self.knots))]

    def days(self, times) -> np.ndarray:
        t = np.asarray(times).astype("datetime64[ns]")
        return (t - np.datetime64(self.origin, "ns")).astype("timedelta64[s]").astype(float) / 86400.0

    def __call__(self, times) -> np.ndarray:
        td = self.days(times)
        if self.kind == "linear":
            return np.column_stack([np.ones_like(td), td - self.centre])
        if self.kind != "hat":
            raise ValueError(f"unknown time basis kind {self.kind!r}")
        kn = np.asarray(self.knots, float)
        tc = np.clip(td, kn[0], kn[-1])
        j = np.clip(np.searchsorted(kn, tc, side="right") - 1, 0, kn.size - 2)
        f = (tc - kn[j]) / (kn[j + 1] - kn[j])
        B = np.zeros((td.size, kn.size))
        B[np.arange(td.size), j] = 1.0 - f
        B[np.arange(td.size), j + 1] = f
        return B


def linear_basis(times) -> TimeBasis:
    r"""``[1, t - tbar]`` in days, ``tbar`` the mean epoch time (the tilt fit's)."""
    t = np.asarray(times).astype("datetime64[ns]")
    days = TimeBasis("linear", str(t[0])).days(t)
    return TimeBasis("linear", str(t[0]), centre=float(days.mean()))


def hat_basis(times, knot_spacing_days: float, curvature_sigma: float,
              value_sigma: float = 100.0) -> tuple[TimeBasis, np.ndarray]:
    r"""Piecewise-linear (hat) time basis and its prior precision.

    Knots every ``knot_spacing_days`` spanning the epochs; coefficient ``j`` is the
    surface (relative to ``z_ref``) at knot ``j``. Prior: each value ``N(0, value_sigma)``
    plus ``N(0, curvature_sigma)`` on every second difference of consecutive knot values
    (metres), so the surface bends between knots only as far as the data demand. The
    value prior only makes the system definite: a tight one (10 m) shrinks the ends of a
    thinning pixel's series toward its median where data are sparse, which on PIG's
    shelf flattened the record's trend by 0.14 m/yr of freeboard.
    Returns ``(basis, precision (q, q))`` for ``EpochGraph.from_stack(basis=...)`` and
    ``adjust(pixel_precision=...)``.
    """
    t = np.asarray(times).astype("datetime64[ns]")
    origin = str(t.min())
    td = TimeBasis("hat", origin).days(t)
    n = max(2, int(np.ceil((td.max() - td.min()) / knot_spacing_days)) + 1)
    knots = np.linspace(td.min(), td.max(), n)
    D = np.diff(np.eye(n), 2, axis=0)
    prec = np.eye(n) / value_sigma ** 2 + D.T @ D / curvature_sigma ** 2
    return TimeBasis("hat", origin, knots=tuple(float(k) for k in knots)), prec


@dataclass(frozen=True)
class GridField:
    r"""A smooth correction field on a coarse regular grid, bilinear between nodes.

    Node ``(j, i)`` sits at ``(x0 + i * spacing, y0 + j * spacing)``; an observation sees
    the field through a coefficient times its bilinear value at the observation's pixel
    (points beyond the grid take the edge value). Prior: every node ``N(0, sigma)``, and
    with ``smooth_sigma`` every difference between grid neighbours ``N(0, smooth_sigma)``
    -- a Gaussian Markov random field, so nearby corrections are correlated.
    """
    name: str
    x0: float
    y0: float
    spacing: float
    nx: int
    ny: int
    sigma: float
    smooth_sigma: float | None = None

    @classmethod
    def covering(cls, name: str, x, y, spacing: float, sigma: float,
                 smooth_sigma: float | None = None) -> "GridField":
        r"""The grid of ``spacing`` whose nodes span the points ``x, y``."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        nx = max(2, int(np.ceil((x.max() - x.min()) / spacing)) + 1)
        ny = max(2, int(np.ceil((y.max() - y.min()) / spacing)) + 1)
        return cls(name, float(x.min()), float(y.min()), float(spacing), nx, ny, float(sigma),
                   None if smooth_sigma is None else float(smooth_sigma))

    @property
    def n(self) -> int:
        return self.nx * self.ny

    def weights(self, px, py) -> sp.csr_matrix:
        r"""Bilinear weights, ``(len(px), n)``."""
        fx = np.clip((np.asarray(px, float) - self.x0) / self.spacing, 0.0, self.nx - 1.0)
        fy = np.clip((np.asarray(py, float) - self.y0) / self.spacing, 0.0, self.ny - 1.0)
        i = np.minimum(fx.astype(np.int64), self.nx - 2)
        j = np.minimum(fy.astype(np.int64), self.ny - 2)
        a, b = fx - i, fy - j
        cols = np.stack([j * self.nx + i, j * self.nx + i + 1, (j + 1) * self.nx + i, (j + 1) * self.nx + i + 1],
                        axis=1).ravel()
        vals = np.stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b], axis=1).ravel()
        rows = np.repeat(np.arange(fx.size), 4)
        return sp.csr_matrix((vals, (rows, cols)), shape=(fx.size, self.n))

    def precision(self) -> sp.csr_matrix:
        r"""Prior precision of the node values, ``(n, n)``."""
        Q = sp.identity(self.n, format="csr") / self.sigma ** 2
        if self.smooth_sigma is not None:
            ix = np.arange(self.n).reshape(self.ny, self.nx)
            a = np.concatenate([ix[:, :-1].ravel(), ix[:-1, :].ravel()])
            b = np.concatenate([ix[:, 1:].ravel(), ix[1:, :].ravel()])
            r = np.arange(a.size)
            D = sp.csr_matrix((np.r_[np.ones(a.size), -np.ones(a.size)], (np.r_[r, r], np.r_[a, b])),
                              shape=(a.size, self.n))
            Q = Q + (D.T @ D) / self.smooth_sigma ** 2
        return Q.tocsr()

    def evaluate(self, coef, x, y) -> np.ndarray:
        r"""The field at points ``x, y`` (any matching shapes) from node values ``coef``."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        return (self.weights(x.ravel(), y.ravel()) @ np.asarray(coef, float)).reshape(x.shape)


class EpochGraph:
    r"""Epoch nodes, pixel nodes and their observation edges (see the module docstring).

    Build with :meth:`from_stack`, extend with :meth:`add_thickness`; :meth:`save` /
    :meth:`load` round-trip it as a directory of plain files (``graph.json``,
    ``nodes.parquet``, ``observations.npz``, ``pixels.npz``, ``field_design.npz``) that
    other codes can read without this package.
    """

    def __init__(self, *, nodes: pd.DataFrame, groups: pd.DataFrame, obs_pix, obs_node, obs_val,
                 obs_xn, obs_yn, pix_flat, z_ref, x, y, time_basis: TimeBasis, obs_w=None, obs_field=None,
                 fields=(), crs="EPSG:3031"):
        self.nodes = nodes
        self.groups = groups
        self.obs_pix = np.asarray(obs_pix, np.int64)
        self.obs_node = np.asarray(obs_node, np.int64)
        self.obs_val = np.asarray(obs_val, np.float64)
        self.obs_xn = np.asarray(obs_xn, np.float64)
        self.obs_yn = np.asarray(obs_yn, np.float64)
        self.obs_w = np.ones(self.obs_val.size) if obs_w is None else np.asarray(obs_w, np.float64)
        self.pix_flat = np.asarray(pix_flat, np.int64)
        self.z_ref = np.asarray(z_ref, np.float64)
        self.x = np.asarray(x, np.float64)
        self.y = np.asarray(y, np.float64)
        self.time_basis = time_basis
        self.fields = list(fields)
        n_field = sum(f.n for f in self.fields)
        self.obs_field = (sp.csr_matrix((self.obs_val.size, n_field)) if obs_field is None
                          else sp.csr_matrix(obs_field))
        if self.obs_field.shape != (self.obs_val.size, n_field):
            raise ValueError(f"field design {self.obs_field.shape} != ({self.obs_val.size}, {n_field})")
        self.crs = crs
        self.basis = self.time_basis(self.nodes["time"].values)

    # ------------------------------------------------------------------ sizes
    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_pixels(self) -> int:
        return self.pix_flat.size

    @property
    def n_obs(self) -> int:
        return self.obs_val.size

    @property
    def basis_names(self) -> list[str]:
        return self.time_basis.names

    def __repr__(self) -> str:
        by = self.nodes.groupby("source").size().to_dict() if len(self.nodes) else {}
        fl = f", fields {[f.name for f in self.fields]}" if self.fields else ""
        return (f"EpochGraph({self.n_nodes} epoch nodes {by}, {self.n_pixels} pixel nodes, "
                f"{self.n_obs} observations, basis {self.basis_names}{fl})")

    # ------------------------------------------------------------------ build
    @classmethod
    def from_stack(cls, stack: xr.DataArray, *, models, source=None, observation_mask=None,
                   min_width: float = 0.0, offset_only=None, ez=None, ex=None, ey=None, prior_mean=None,
                   basis: TimeBasis | None = None, verbose: bool = True) -> "EpochGraph":
        r"""Graph of a ``(time, y, x)`` stack whose epochs come from one or more sources.

        ``models``: a :class:`NodeModel` for every epoch, or ``{source: NodeModel}``
        keyed by ``source`` -- a per-epoch label array, else the stack's
        ``source`` / ``source_variant`` coordinate. ``observation_mask`` (``(y, x)``
        bool) limits which pixels' observations enter. ``min_width`` (m): a plane
        node whose observations span less (95th - 5th percentile distance from
        their centroid) fits an offset only, as does any epoch flagged in
        ``offset_only``. ``ez``, ``ex``, ``ey`` (per-epoch) override the models'
        prior widths (the tilt driver's per-strip offset prior by alignment
        control). ``prior_mean``: per-epoch ``(dz0, dx0, dy0)`` the priors are
        centred on (default zero) -- an independent measurement of each epoch's
        datum, such as its control-residual plane. ``basis``: a :class:`TimeBasis`,
        default :func:`linear_basis` of the stack's times.
        """
        T, ny, nx = (stack.sizes["time"], stack.sizes["y"], stack.sizes["x"])
        times = stack["time"].values
        if source is None:
            for c in ("source", "source_variant"):
                if c in stack.coords:
                    source = stack[c].values
                    break
        if isinstance(models, NodeModel):
            node_models = [models] * T
            labels = (np.asarray(source).astype(str) if source is not None else np.full(T, "epoch"))
        else:
            if source is None:
                raise ValueError("models is a dict but no per-epoch source labels were given or found")
            labels = np.asarray(source).astype(str)
            missing = sorted(set(labels) - set(models))
            if missing:
                raise ValueError(f"no NodeModel for source(s) {missing}")
            node_models = [models[s] for s in labels]
        dem_id = (stack["dem_id"].values.astype(str) if "dem_id" in stack.coords
                  else np.array([f"epoch_{k}" for k in range(T)]))

        def per_epoch(arr, attr):
            if arr is None:
                return np.array([getattr(m, attr) for m in node_models], float)
            return np.broadcast_to(np.asarray(arr, float), (T,)).copy()
        ez_arr, ex_arr, ey_arr = per_epoch(ez, "ez"), per_epoch(ex, "ex"), per_epoch(ey, "ey")
        mean = np.zeros((3, T)) if prior_mean is None else np.asarray(prior_mean, float).reshape(3, T)
        off_only = (np.zeros(T, bool) if offset_only is None
                    else np.broadcast_to(np.asarray(offset_only, bool), (T,)).copy())
        if observation_mask is None:
            obs_mask = np.ones((ny, nx), bool)
        else:
            raw = observation_mask.values if isinstance(observation_mask, xr.DataArray) else observation_mask
            obs_mask = np.asarray(raw, bool)
        x, y = stack["x"].values.astype(float), stack["y"].values.astype(float)
        vals = stack.values

        # per-pixel temporal median over every epoch (the tilt fit's reference), by row block
        z_ref_grid = np.full((ny, nx), np.nan)
        rows = max(1, int(2.5e8 // max(1, T * nx)))
        for r0 in range(0, ny, rows):
            blk = np.asarray(vals[:, r0:r0 + rows], float)
            with np.errstate(invalid="ignore"), _quiet():
                z_ref_grid[r0:r0 + rows] = np.nanmedian(blk, axis=0)
        z_ref_safe = np.where(np.isfinite(z_ref_grid), z_ref_grid, 0.0)

        pix_l, node_l, val_l, xn_l, yn_l = [], [], [], [], []
        n_obs = np.zeros(T, np.int64)
        xbar = np.zeros(T)
        ybar = np.zeros(T)
        fit_xy = np.zeros(T, bool)
        for k in range(T):
            zk = np.asarray(vals[k], float)
            ok = np.isfinite(zk) & obs_mask
            iy, ix = np.nonzero(ok)
            n_obs[k] = iy.size
            if iy.size == 0:
                continue
            xk, yk = x[ix], y[iy]
            xbar[k], ybar[k] = float(xk.mean()), float(yk.mean())
            xn, yn = xk - xbar[k], yk - ybar[k]
            dist = np.sqrt(xn ** 2 + yn ** 2)
            width = float(np.percentile(dist, 95) - np.percentile(dist, 5))
            fit_xy[k] = node_models[k].plane and width > min_width and not off_only[k]
            pix_l.append(iy * nx + ix)
            node_l.append(np.full(iy.size, k))
            val_l.append(zk[iy, ix] - z_ref_safe[iy, ix])
            xn_l.append(xn)
            yn_l.append(yn)
        if not val_l:
            raise ValueError("no finite observation inside the observation domain")
        flat = np.concatenate(pix_l)
        pix_flat, obs_pix = np.unique(flat, return_inverse=True)
        gnames = sorted({m.group for m in node_models if m.group is not None})
        gidx = {g: i for i, g in enumerate(gnames)}
        gsig = {m.group: m.group_sigma for m in node_models if m.group is not None}
        nodes = pd.DataFrame({
            "dem_id": dem_id, "source": labels, "time": pd.to_datetime(times), "n_obs": n_obs,
            "xbar": xbar, "ybar": ybar, "fit_xy": fit_xy, "ez": ez_arr, "ex": ex_arr, "ey": ey_arr,
            "dz0": mean[0], "dx0": mean[1], "dy0": mean[2],
            "obs_sigma": [m.obs_sigma for m in node_models],
            "group": [gidx[m.group] if m.group is not None else -1 for m in node_models],
            "unit_scale": 1.0,
        })
        groups = pd.DataFrame({"name": gnames, "sigma": [gsig[g] for g in gnames]})
        g = cls(nodes=nodes, groups=groups, obs_pix=obs_pix, obs_node=np.concatenate(node_l),
                obs_val=np.concatenate(val_l), obs_xn=np.concatenate(xn_l), obs_yn=np.concatenate(yn_l),
                pix_flat=pix_flat, z_ref=z_ref_grid.ravel()[pix_flat], x=x, y=y,
                time_basis=basis if basis is not None else linear_basis(times))
        if verbose:
            print(f"  [graph] {g}; {int(fit_xy.sum())} plane nodes, {len(gnames)} shared-bias group(s)",
                  flush=True)
        return g

    # ------------------------------------------------------------------ fields and thickness
    def field_slices(self) -> dict[str, slice]:
        r"""Columns of each field's node values in :attr:`obs_field` (and in the solver's field block)."""
        out, o = {}, 0
        for f in self.fields:
            out[f.name] = slice(o, o + f.n)
            o += f.n
        return out

    def field_precision(self) -> sp.csr_matrix:
        r"""Block-diagonal prior precision of every field's node values."""
        if not self.fields:
            return sp.csr_matrix((0, 0))
        return sp.block_diag([f.precision() for f in self.fields], format="csr")

    def add_field(self, field: GridField) -> slice:
        r"""Register a correction field (no observation sees it until rows reference it)."""
        if any(f.name == field.name for f in self.fields):
            raise ValueError(f"field {field.name!r} already in the graph")
        self.fields.append(field)
        self.obs_field = sp.hstack([self.obs_field, sp.csr_matrix((self.n_obs, field.n))], format="csr")
        return self.field_slices()[field.name]

    def pixel_index(self, x, y) -> np.ndarray:
        r"""Index into the graph's pixel nodes of each point's cell; -1 off the grid or off the pixel set."""
        nx = self.x.size
        col = np.rint((np.asarray(x, float) - self.x[0]) / (self.x[1] - self.x[0])).astype(np.int64)
        row = np.rint((np.asarray(y, float) - self.y[0]) / (self.y[1] - self.y[0])).astype(np.int64)
        on = (col >= 0) & (col < nx) & (row >= 0) & (row < self.y.size)
        flat = np.where(on, row * nx + col, -1)
        pos = np.searchsorted(self.pix_flat, flat)
        hit = on & (pos < self.n_pixels) & (self.pix_flat[np.minimum(pos, self.n_pixels - 1)] == flat)
        return np.where(hit, pos, -1)

    def add_thickness(self, points: pd.DataFrame, *, model: NodeModel, source: str, rho_ratio: float,
                      firn_in_thickness: float, node: str = "node", group: str | None = None,
                      firn_prior=None, firn_field: GridField | None = None, value: str = "thickness",
                      verbose: bool = True) -> pd.DataFrame:
        r"""Append thickness observations of floating ice as epoch nodes (see the module docstring).

        ``points``: ``x``, ``y`` (the graph's CRS), ``time``, ``value`` (m) and a ``node``
        column (one epoch node per label: a flight, a survey). ``group``: a column naming
        the shared bias each node belongs to (prior ``model.group_sigma``), else
        ``model.group``. Points are binned to the graph's pixels, one observation per node
        and pixel (the median); points on pixels without elevation observations are
        dropped -- nothing there separates the surface from the firn. ``rho_ratio`` is
        ``r``, ``firn_in_thickness`` is ``c``. ``firn_prior``: ``(y, x)`` map of ``d`` (m),
        default 0; rows where it is not finite are dropped. ``firn_field``: the correction
        field of ``d``, registered if new. ``model``'s ``ez``, ``group_sigma`` and
        ``obs_sigma`` are in surface metres (thickness metres / ``r``). Returns one row per
        new node.
        """
        r, c = float(rho_ratio), float(firn_in_thickness)
        kappa = 1.0 - c / r
        nx = self.x.size
        pix = self.pixel_index(points["x"].to_numpy(), points["y"].to_numpy())
        v = points[value].to_numpy(float)
        cols = [node, "time"] + ([group] if group else [])
        pts = points.loc[(pix >= 0) & np.isfinite(v), cols].copy()
        pts["value"] = v[(pix >= 0) & np.isfinite(v)]
        pts["pix"] = pix[(pix >= 0) & np.isfinite(v)]
        d0_all = (np.zeros(self.n_pixels) if firn_prior is None
                  else np.asarray(firn_prior, float).ravel()[self.pix_flat])
        pts = pts[np.isfinite(d0_all[pts["pix"].to_numpy()])]
        if pts.empty:
            raise ValueError("no thickness point falls on a pixel with elevation observations")
        cell = pts.groupby([node, "pix"], sort=False)["value"].median().reset_index()
        info = pts.groupby(node).agg(time=("time", "median"), n_points=("value", "size")).sort_values("time")
        if group:
            info["group_name"] = pts.groupby(node)[group].first()
        K0 = self.n_nodes
        k_new = cell[node].map({lab: K0 + i for i, lab in enumerate(info.index)}).to_numpy(np.int64)
        p_new = cell["pix"].to_numpy(np.int64)
        px, py = self.x[self.pix_flat[p_new] % nx], self.y[self.pix_flat[p_new] // nx]
        val = cell["value"].to_numpy(float) / r + kappa * d0_all[p_new] - self.z_ref[p_new]
        n_new = np.bincount(k_new - K0, minlength=len(info))
        xbar = np.bincount(k_new - K0, weights=px, minlength=len(info)) / np.maximum(n_new, 1)
        ybar = np.bincount(k_new - K0, weights=py, minlength=len(info)) / np.maximum(n_new, 1)

        gnames, gsig = list(self.groups["name"]), list(self.groups["sigma"])

        def gindex(name):
            if name is None:
                return -1
            if name not in gnames:
                gnames.append(name)
                gsig.append(model.group_sigma)
            return gnames.index(name)
        gcol = [gindex(info.loc[lab, "group_name"] if group else model.group) for lab in info.index]
        self.groups = pd.DataFrame({"name": gnames, "sigma": gsig})
        new = pd.DataFrame({
            "dem_id": info.index.astype(str), "source": source, "time": pd.to_datetime(info["time"].values),
            "n_obs": n_new, "xbar": xbar, "ybar": ybar, "fit_xy": False, "ez": model.ez, "ex": model.ex,
            "ey": model.ey, "dz0": 0.0, "dx0": 0.0, "dy0": 0.0, "obs_sigma": model.obs_sigma, "group": gcol,
            "unit_scale": r,
        })
        self.nodes = pd.concat([self.nodes, new], ignore_index=True)

        if firn_field is not None:
            sl = self.field_slices().get(firn_field.name)
            if sl is None:
                sl = self.add_field(firn_field)
            elif self.fields[list(self.field_slices()).index(firn_field.name)] != firn_field:
                raise ValueError(f"a different field named {firn_field.name!r} is already in the graph")
        width = self.obs_field.shape[1]
        if firn_field is None:
            rows = sp.csr_matrix((val.size, width))
        else:
            rows = sp.hstack([sp.csr_matrix((val.size, sl.start)), -kappa * firn_field.weights(px, py),
                              sp.csr_matrix((val.size, width - sl.stop))], format="csr")
        self.obs_field = sp.vstack([self.obs_field, rows], format="csr")
        self.obs_pix = np.concatenate([self.obs_pix, p_new])
        self.obs_node = np.concatenate([self.obs_node, k_new])
        self.obs_val = np.concatenate([self.obs_val, val])
        self.obs_xn = np.concatenate([self.obs_xn, px - xbar[k_new - K0]])
        self.obs_yn = np.concatenate([self.obs_yn, py - ybar[k_new - K0]])
        self.obs_w = np.concatenate([self.obs_w, np.ones(val.size)])
        self.basis = self.time_basis(self.nodes["time"].values)
        out = pd.DataFrame({"node": np.arange(K0, K0 + len(info)), "label": info.index.astype(str),
                            "time": info["time"].values, "n_points": info["n_points"].values, "n_cells": n_new,
                            "group": [gnames[i] if i >= 0 else None for i in gcol]})
        if verbose:
            print(f"  [graph] + {len(info)} {source} thickness nodes, {val.size} cell observations from "
                  f"{len(pts)} of {len(points)} points (kappa {kappa:.4f}); {self}", flush=True)
        return out

    # ------------------------------------------------------------------ edges
    def edges(self, min_shared: int = 1, nodes=None) -> pd.DataFrame:
        r"""Epoch-epoch edges: node pairs sharing at least ``min_shared`` pixels.

        Columns ``a, b`` (node indices, ``a < b``), ``n_shared``, ``mean_diff``
        (mean over the shared pixels of ``z_a - z_b``, m) and ``dt_days``.
        ``nodes`` restricts to a subset of node indices; the cost grows with the
        square of the number of epochs per pixel, so restrict on big graphs.
        """
        keep = np.ones(self.n_obs, bool) if nodes is None else np.isin(self.obs_node, np.asarray(nodes))
        nd, px, v = self.obs_node[keep], self.obs_pix[keep], self.obs_val[keep]
        shape = (self.n_nodes, self.n_pixels)
        B = sp.csr_matrix((np.ones(nd.size), (nd, px)), shape=shape)
        V = sp.csr_matrix((v, (nd, px)), shape=shape)
        N = (B @ B.T).tocoo()
        D = (V @ B.T - B @ V.T).tocsr()
        sel = (N.row < N.col) & (N.data >= min_shared)
        a, b, n = N.row[sel], N.col[sel], N.data[sel]
        diff = np.asarray(D[a, b]).ravel() / n
        t = self.nodes["time"].values.astype("datetime64[s]").astype(float) / 86400.0
        return pd.DataFrame({"a": a, "b": b, "n_shared": n.astype(np.int64), "mean_diff": diff,
                             "dt_days": t[b] - t[a]})

    # ------------------------------------------------------------------ io
    def save(self, path) -> Path:
        r"""Write the graph as a directory of plain files (see the class docstring)."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.nodes.to_parquet(path / "nodes.parquet", index=True)
        self.groups.to_parquet(path / "groups.parquet", index=True)
        np.savez_compressed(path / "observations.npz", pixel=self.obs_pix.astype(np.int32),
                            node=self.obs_node.astype(np.int32), value=self.obs_val.astype(np.float32),
                            x_centred=self.obs_xn.astype(np.float32), y_centred=self.obs_yn.astype(np.float32),
                            weight=self.obs_w.astype(np.float32))
        np.savez_compressed(path / "pixels.npz", flat_index=self.pix_flat, z_ref=self.z_ref, x=self.x, y=self.y,
                            basis=self.basis)
        sp.save_npz(path / "field_design.npz", self.obs_field.tocsr())
        meta = {
            "format": FORMAT, "crs": self.crs, "grid_shape": [int(self.y.size), int(self.x.size)],
            "n_nodes": self.n_nodes, "n_pixels": self.n_pixels, "n_obs": self.n_obs,
            "time_basis": {**asdict(self.time_basis), "knots": list(self.time_basis.knots)},
            "fields": [asdict(f) for f in self.fields],
            "model": "z_i - z_ref[pixel] = basis[node] . c[pixel] + a[node] + ax[node]*x_centred + "
                     "ay[node]*y_centred + beta[group[node]] + (field_design @ f)_i + "
                     "noise(obs_sigma[node] / sqrt(weight_i))",
            "units": {"value": "m (surface metres; thickness nodes: thickness / unit_scale)", "x_centred": "m",
                      "y_centred": "m", "basis time": "days from time_basis.origin"},
            "nodes": "nodes.parquet: one row per epoch (dem_id, source, time, prior means dz0/dx0/dy0 and "
                     "widths ez/ex/ey, obs_sigma, fit_xy, group, unit_scale)",
            "observations": "observations.npz: pixel (index into pixels), node (row of nodes), value "
                            "(z - z_ref), x_centred/y_centred (pixel minus node centroid), weight",
            "pixels": "pixels.npz: flat_index into the (y, x) grid, z_ref, grid x/y, basis (nodes x q)",
            "field_design": "field_design.npz: scipy.sparse CSR (observations x field nodes); fields in order",
        }
        (path / "graph.json").write_text(json.dumps(meta, indent=1))
        return path

    @classmethod
    def load(cls, path) -> "EpochGraph":
        path = Path(path)
        meta = json.loads((path / "graph.json").read_text())
        if meta.get("format") != FORMAT:
            raise ValueError(f"{path}: not a {FORMAT} graph ({meta.get('format')})")
        o = np.load(path / "observations.npz")
        p = np.load(path / "pixels.npz")
        tb = meta["time_basis"]
        return cls(nodes=pd.read_parquet(path / "nodes.parquet"), groups=pd.read_parquet(path / "groups.parquet"),
                   obs_pix=o["pixel"], obs_node=o["node"], obs_val=o["value"], obs_xn=o["x_centred"],
                   obs_yn=o["y_centred"], obs_w=o["weight"], pix_flat=p["flat_index"], z_ref=p["z_ref"],
                   x=p["x"], y=p["y"], time_basis=TimeBasis(tb["kind"], tb["origin"], tb["centre"], tuple(tb["knots"])),
                   obs_field=sp.load_npz(path / "field_design.npz"),
                   fields=[GridField(**f) for f in meta["fields"]], crs=meta["crs"])

    # ------------------------------------------------------------------ corrections
    def datum_field(self, node_params: pd.DataFrame, k: int) -> np.ndarray:
        r"""Epoch ``k``'s fitted datum (offset + plane + shared bias) on the full ``(y, x)`` grid."""
        r = node_params.iloc[k]
        X, Y = np.meshgrid(self.x, self.y)
        return (r["dz"] + r["group_bias"] + r["dx"] * (X - r["xbar"]) + r["dy"] * (Y - r["ybar"]))

    def corrected_stack(self, stack: xr.DataArray, node_params: pd.DataFrame) -> xr.DataArray:
        r"""``stack`` (the graph's first ``T`` nodes) with every epoch's fitted datum removed."""
        T = stack.sizes["time"]
        ids = self.nodes["dem_id"].to_numpy(str)[:T]
        if T > self.n_nodes or ("dem_id" in stack.coords and not np.array_equal(stack.dem_id.values.astype(str), ids)):
            raise ValueError("stack epochs are not the graph's first nodes")
        out = stack.copy(deep=True)
        data = out.values
        for k in range(T):
            data[k] = data[k] - self.datum_field(node_params, k).astype(data.dtype)
        out.values = data
        return out


class _quiet:
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *exc):
        self._w.__exit__(*exc)


def node_models_table(models: dict) -> pd.DataFrame:
    r"""The ``{source: NodeModel}`` map as a table (for logs and the saved graph's provenance)."""
    return pd.DataFrame([{"source": s, **asdict(m)} for s, m in models.items()])
