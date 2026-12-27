"""graph_melt's ``examples/pig/run_trunk.py`` for a shelf whose altimeters are not Pine Island's (graph_melt's interpreter, from its folder)::

    cd /wd2/projects/graph_melt && PYTHONPATH=src HELDOUT=outputs/<run>/heldout.npz $GPY -u \
        /wd2/projects/stereo_melt/examples/shelves/graph_melt_run.py --package data/<shelf>_full_<tag>.npz <run_trunk flags>

Two more sources can enter the solve or ``--hold-out``: ``glas`` (ICESat-1) and ``ctempo`` (CryoSat-2, CryoTEMPO points). ``HELDOUT``: every
held-out height with the solved surface at its place and time, so that the instruments can be scored one by one. The altimeters that are in the
solve go to ``altimeters_in_solve.npz`` beside it (cell, time, residual = model minus data, robust weight).

Rows that read the same cell at the same time (a strip's 250 m pixels in one 500 m cell) differ only in what they measured. Every solve sees them
as one row of their joint weight, which leaves the normal equations as they are and makes the matrices up to four times shorter; residuals,
robust weights and verdicts stay per pixel. ``MERGE=0`` turns it off. ``EARLY_RTOL=1e-3``: the layer solves that only feed the robust weights stop
earlier (1e-3, 1e-4, ... of the residual), the last one where ``--layer-rtol`` says.

``GROUND=<package>_ground.npz`` (ground_zone.py): the rule for the strip along grounded ice, where the ground still carries part of the shelf. The
surface there keeps telling how the thickness changes, but its level becomes an unknown, a smooth field that fades out within about two ice
thicknesses, with a trend of its own; the thickness comes in across the grounding line from the grounded side. The solved level goes to
``ground_zone.npz`` beside HELDOUT's file.

A solve stays on one processor socket (:func:`own_socket`): every iteration reads its factor from memory, and on the other socket's memory that takes about twice as long.
``SOCKETS=0`` leaves the choice to the system. The factor of a layer solve is in single precision (``--layer-single``).
"""
import os
import sys
from pathlib import Path


def own_socket():
    """This process and all it starts on the socket with the fewest of these solves; its memory then lies there too. Nothing to do on a machine with one socket, or if the caller has chosen the cores."""
    cores = [{i for r in p.read_text().split(",") for i in range(int(r.split("-")[0]), int(r.split("-")[-1]) + 1)} for p in sorted(Path("/sys/devices/system/node").glob("node[0-9]*/cpulist"))]
    if len(cores) < 2 or os.sched_getaffinity(0) != set().union(*cores):
        return
    used = [0] * len(cores)
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if int(p.name) != os.getpid() and b"graph_melt_run.py" in (p / "cmdline").read_bytes():
                on = os.sched_getaffinity(int(p.name))
                used = [n + (on <= c) for n, c in zip(used, cores)]
        except OSError:                                              # ended meanwhile, or somebody else's
            continue
    first = os.getpid() % len(cores)                                 # of several that start together
    os.sched_setaffinity(0, cores[min(range(len(cores)), key=lambda k: (used[k], (k - first) % len(cores)))])


if __name__ == "__main__" and os.environ.get("SOCKETS", "1") != "0":
    own_socket()                                                     # before NumPy starts its threads

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402

if "--bridging-form" in sys.argv and "layer" in sys.argv:
    sys.argv.append("--layer-single")
sys.path.insert(0, "/wd2/projects/graph_melt/examples/pig")
import run_trunk as rt  # noqa: E402
from graph_melt.problem import _pad  # noqa: E402

rt.LASERS = ("is2", "atm", "lvis", "glas", "ctempo")
if "--graph" in sys.argv:                                            # radar picks of the graph's own shelf (radar_irmcr2.py); run_trunk's default are Pine Island's
    own = Path(sys.argv[sys.argv.index("--graph") + 1]).resolve().parent.parent / "data" / "opr_picks.parquet"
    rt.PICKS = own if own.exists() else rt.PICKS
Problem = rt.MeltProblem
_solve, _solve_robust, _add_surface, _add_transport, _model_surface = Problem.solve, Problem.solve_robust, Problem.add_surface_observations, Problem.add_transport, rt.model_surface
EARLY = float(os.environ.get("EARLY_RTOL", 0))                       # layer solve: relative residual at which the first solve stops, ten times less at each next one; 0 = all alike
GROUND = os.environ.get("GROUND")
HELD, REACH = (float(os.environ.get(k, v)) for k, v in (("GROUND_HELD", 30.0), ("GROUND_REACH", 0.75)))       # the level next to the ground: sd (m of surface), Gaussian reach (ice thicknesses)
TREND = 0.1                                                          # its change (of that sd, per year)
INFLOW_LENGTH, INFLOW_ROUGH = 2000.0, 30.0                           # the thickness that comes in: m along the line over which its error is one and the same, roughness of the single parcel (m)
INFLOW_MEAN, INFLOW_TREND, INFLOW_YEAR = 0.2, 15.0, 30.0             # its error: a mean (times the map's sd: the strips' cells are weighted as if each were independent), a trend (m/yr), a value per year (m)


class GroundZone:
    """What the surface near grounded ice holds beside the floating thickness: ``g(distance) [l0(x) + (t - t_mid) l1(x)]``, ``l0`` and ``l1`` on nodes one thickness apart."""

    def __init__(self, pr, path):
        z, self.pr = np.load(path), pr
        flip = slice(None, None, -1 if z["y"][0] > z["y"][-1] else 1)
        self.at = {k: RegularGridInterpolator((z["y"][flip], z["x"]), z[k][flip].astype(float), "nearest" if k == "grounded" else "linear", False, None)
                   for k in ("grounded", "distance", "thickness", "thickness_sd", "rate")}
        self.t_ref, self.t_mid = float(z["t_ref"]), 0.5 * (pr.knots[0] + pr.knots[-1])
        d, H = self("distance", pr.space.coords), np.maximum(self("thickness", pr.space.coords), 100.0)
        g = np.exp(-0.5 * (d / (REACH * H)) ** 2)
        self.g = g = np.where(g < 0.02, 0.0, g)
        near = g > 0.3
        step = max(1, int(round(np.median(H[near]) / abs(pr.dx)))) if near.any() else 1
        P = sp.diags(g) @ pr.coarse_basis(step)[0]
        self.P = P[:, np.asarray(abs(P).sum(0)).ravel() > 1e-3].tocsr()
        n = self.P.shape[1]
        if n:
            pr._register_aux("ground", 2 * n)
            pr._add("prior_ground", None, None, None, np.zeros(2 * n), 1.0 / np.repeat([HELD, HELD * TREND], n), aux=[pr._aux_cols("ground", sp.identity(2 * n))])
        rt.log(f"grounding zone: the surface's level is an unknown in {int((g > 0.02).sum())} of {pr.ns} cells ({n} nodes {step} cells apart; {int(near.sum())} cells with an sd above {0.3 * HELD:g} m)")

    def __call__(self, key, xy):
        return self.at[key](np.asarray(xy)[:, ::-1])

    def rows(self, cell, t):
        M = self.P[np.asarray(cell)]
        return sp.hstack([M, sp.diags(np.broadcast_to(np.asarray(t, float) - self.t_mid, (M.shape[0],))) @ M]).tocsr()

    def level(self, sol, cell, t):
        return self.rows(cell, t) @ self.pr.aux_values(sol, "ground") if self.P.shape[1] else np.zeros(np.asarray(cell).size)

    def inflow(self):
        """Thickness rows where the flow crosses from grounded to floating ice, one per time the ice takes to cross a cell. The thickness above the line is
        known to 15-40 m, and what is wrong with it is wrong for the neighbours too: that error is an unknown of its own, the parcels differ by their roughness. It
        may change in time but only about its mean: the shelf thins by more than the ice that feeds it, which one melt map for all years can give only through the inflow
        (held steady, it bends the melt instead: Pine Island, 24 December 2026)."""
        pr, c, dx = self.pr, self.pr.space.coords, abs(self.pr.dx)
        u = np.c_[pr.vel[0].mean(0), pr.vel[1].mean(0)]
        speed = np.hypot(*u.T)
        j = np.flatnonzero((self("distance", c) < 1.5 * dx) & (speed > 10.0))
        value, sd, rate = (np.full(j.size, np.nan) for _ in range(3))
        for s in (0.5, 1.0, 1.5, 2.0):                               # the first grounded cell up the flow
            p = c[j] - (s * dx / speed[j])[:, None] * u[j]
            hit = np.isnan(value) & (self("grounded", p) > 0.5)
            value[hit], sd[hit], rate[hit] = self("thickness", p[hit]), self("thickness_sd", p[hit]), self("rate", p[hit])
        ok = np.isfinite(value) & (value > 50.0)
        j, value, sd, rate = j[ok], value[ok], sd[ok], rate[ok]
        if not j.size:
            return
        step = np.clip(dx / np.percentile(speed[j], 95), 0.05, 0.5)
        t = np.arange(pr.knots[0] + step / 2, pr.knots[-1], step)
        k, tt = np.repeat(np.arange(j.size), t.size), np.tile(t, j.size)
        N = pr.coarse_basis(max(1, int(round(INFLOW_LENGTH / dx))))[0][j]
        N = N[:, np.asarray(abs(N).sum(0)).ravel() > 0].tocsr()[k]
        year = np.floor(tt)
        E = sp.hstack([sp.diags(INFLOW_MEAN * sd[k]) @ N, sp.diags(INFLOW_TREND * (tt - t.mean())) @ N]
                      + [sp.diags(INFLOW_YEAR * ((year == y) - np.mean(np.floor(t) == y))) @ N for y in np.unique(year)]).tocsr()
        n = E.shape[1]
        pr._register_aux("inflow", n)
        pr._add("prior_inflow", None, None, None, np.zeros(n), 1.0, aux=[pr._aux_cols("inflow", sp.identity(n))])
        pr.add_radar_thickness(j[k], tt, value[k] + rate[k] * (tt - self.t_ref), INFLOW_ROUGH, 0.0, name="inflow")
        b, G = pr.blocks[-1], pr._aux_cols("inflow", -E)
        width = max(b["rows"].shape[1], G.shape[1])
        b["rows"] = (_pad(b["rows"], width) + _pad(G, width)).tocsr()
        rt.log(f"ice coming in: {j.size} cells below grounded ice, thickness {np.percentile(value, 5):.0f} to {np.percentile(value, 95):.0f} m (sd {np.median(sd):.0f}), a row every {step:.2f} years")


def zone(pr):
    if GROUND and not hasattr(pr, "ground"):
        pr.ground = GroundZone(pr, GROUND)
    return getattr(pr, "ground", None)


def add_transport(self, *a, **k):
    if zone(self) is not None:
        self.ground.inflow()
    return _add_transport(self, *a, **k)


def model_surface(pr, sol, cell, t):
    z = _model_surface(pr, sol, cell, t)
    return z if zone(pr) is None else z + pr.ground.level(sol, cell, t)


def add_surface(self, cell, t, *a, **k):
    ground = zone(self)
    _add_surface(self, cell, t, *a, **k)
    cell, t = np.asarray(cell, np.int64), np.asarray(t, float)
    if ground is not None and ground.P.shape[1]:
        G = self._aux_cols("ground", ground.rows(cell, t))
        width = max(self.blocks[-1]["rows"].shape[1], G.shape[1])
        self.blocks[-1]["rows"] = (_pad(self.blocks[-1]["rows"], width) + _pad(G, width)).tocsr()
    o = np.lexsort((t, cell))
    new = np.r_[True, (np.diff(cell[o]) != 0) | (np.diff(t[o]) != 0)]
    inv = np.empty(cell.size, np.int64)
    inv[o] = np.cumsum(new) - 1
    self.blocks[-1]["same"] = (inv, o[new])                          # row -> group, a row of each group
    self.blocks[-1]["at"] = (cell, t)


def merged(b):
    inv, first = b["same"]
    w2 = b["w"] ** 2 * b["robust"]
    W = np.bincount(inv, w2, first.size)
    mean = lambda v: np.bincount(inv, w2 * v, first.size) / np.where(W > 0, W, 1.0)  # noqa: E731
    out = {**b, "rows": b["rows"][first], "rhs": mean(b["rhs"]), "w": np.sqrt(W), "robust": np.ones(first.size)}
    if "layer" in b:
        out.update(layer=(b["layer"][0], b["layer"][1][first]), rhs0=mean(b["rhs0"]))
    return out


def solve_robust(self, names, n_iter=5, **k):
    self._pass, self._passes = 0, n_iter                             # solves so far, and how many of them only feed the robust weights
    try:
        return _solve_robust(self, names, n_iter=n_iter, **k)
    finally:
        self._pass = None


def solve(self, *a, **k):
    n = getattr(self, "_pass", None)
    if EARLY and getattr(self, "layer", None) is not None and n is not None and "rtol" in k:
        k["rtol"], self._pass = max(k["rtol"], EARLY * 0.1 ** n if n < self._passes else 0.0), n + 1
    if os.environ.get("MERGE") == "0":
        return _solve(self, *a, **k)
    self._moving_fill()
    full = self.blocks
    self.blocks = [merged(b) if "same" in b and b["melt_raw"] is None else b for b in full]
    try:
        out = _solve(self, *a, **k)
    finally:
        self.blocks = full
    ly = getattr(self, "layer", None)
    if ly is not None:                                               # as the layer's solve leaves its blocks: net of the layer at the solution
        s = ly._split(out["x"]).ravel()
        for b in full:
            if "layer" in b:
                b["rhs"] = b["rhs0"] - (b["layer"][0] @ s)[b["layer"][1]]
    return out


OWN_TIDE = ("ctempo",)                                               # sources that come with their product's tide and barometer (build_altimetry_stack.py)


def heldout(pr, sol, strips, ev, draws=None, max_dt=1.0):
    """In place of run_trunk's strip-against-ATM pairs. run_trunk has taken the solved tide layer, the correction to OUR tide and barometer, out of every held-out height;
    it is put back (``tide_layer_m``) where the product's own are in the heights."""
    if os.environ.get("HELDOUT"):
        z, layer = ev["z"], np.zeros(ev["z"].size)
        if "TL" in ev:
            layer = np.asarray(ev["TL"] @ pr.aux_values(sol, "tide")).ravel()
            source = pd.read_parquet(os.path.join(sys.argv[sys.argv.index("--graph") + 1], "nodes.parquet"), columns=["source"])["source"].to_numpy()
            z = z + layer * np.isin(source[ev["node"]], OWN_TIDE)
        np.savez(os.environ["HELDOUT"], node=ev["node"], cell=ev["cell"], t=ev["t"], z=z, model=rt.model_surface(pr, sol, ev["cell"], ev["t"]), tide_layer_m=layer)
        if zone(pr) is not None:
            every, mid = np.arange(pr.ns), pr.ground.t_mid
            level = pr.ground.level(sol, every, np.full(pr.ns, mid))
            np.savez(os.path.join(os.path.dirname(os.environ["HELDOUT"]), "ground_zone.npz"), x=pr.space.coords[:, 0], y=pr.space.coords[:, 1], level=level, t_mid=mid,
                     per_year=pr.ground.level(sol, every, np.full(pr.ns, mid + 1.0)) - level, sd=HELD * pr.ground.g)
        x, rows = sol["x"], [b for b in pr.blocks if b["name"] in rt.LASERS and "at" in b]
        if rows:
            cat = lambda f: np.concatenate([f(b) for b in rows])  # noqa: E731
            np.savez(os.path.join(os.path.dirname(os.environ["HELDOUT"]), "altimeters_in_solve.npz"), source=cat(lambda b: np.full(b["rhs"].size, b["name"])),
                     cell=cat(lambda b: b["at"][0]), t=cat(lambda b: b["at"][1]), resid_m=cat(lambda b: _pad(b["rows"], x.size) @ x - b["rhs"]), robust=cat(lambda b: b["robust"]))
    return pd.DataFrame()


Problem.solve, Problem.solve_robust, Problem.add_surface_observations = solve, solve_robust, add_surface
if GROUND:
    Problem.add_transport, rt.model_surface = add_transport, model_surface
rt.atm_pairs = heldout
if __name__ == "__main__":
    sys.exit(rt.main())
