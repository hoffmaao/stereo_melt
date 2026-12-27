"""Gate: the epoch graph and its joint adjustment (``stereo_melt.graph``).

T1  TILT EQUIVALENCE. Strips only, linear basis, the tilt fit's priors: ``adjust``
    reproduces ``fit_tilt_stack`` (``solver="spsolve"``, exact) -- per-epoch
    offsets/slopes, per-pixel intercept and trend -- plain and under Tukey IRLS,
    once the tilt fit's post-solve gauge move (offsets to zero mean) is applied
    to the graph's answer.
T2  ANCHORING. Strips confined to a part of the shelf no grounded-controlled
    strip reaches carry metres of datum error that only their priors constrain;
    the strips-only adjustment cannot see it. ICESat-2-like passes (offset only,
    0.1 m) crossing that region recover those offsets to < 0.15 m rms.
T3  SHARED BIAS. CryoSat-2-like passes with a common -1.8 m bias, 1.3 m per-pass
    scatter, 0.8 m cell noise and 2 % rift returns (-50 m): one group bias plus
    per-pass offsets, under IRLS, recover the bias to 0.1 m and each pass's total
    offset to < 0.25 m rms.
T4  EDGES. Pairwise shared-pixel counts and mean differences are exact.
T5  I/O. A saved and reloaded graph adjusts to the identical answer.
T6  MEASURED DATUMS. The overlap network fixes the far-shelf strips' offsets
    relative to each other but not their common shift or drift in time (the
    per-pixel intercept and trend absorb those); zero-centred priors set that
    part to zero. Priors centred on an independent 0.1 m measurement of each
    strip's datum (a control-residual plane) recover them to < 0.12 m rms,
    without any altimetry.
T7  THICKNESS + FIRN. Radar-like thickness picks (20 m noise, a bias per flight)
    on a shelf whose surface the strips pin down: the firn correction field's
    pattern along the tracks comes back to < 30 % of its rms and the flights'
    relative biases to < 3 m, while the strips' datums do not move. (A uniform
    firn shift and a bias common to every flight are one direction; the priors
    split it.)
T8  THICKNESS ANCHORS STRIPS. With the firn known to 0.3 m, the same picks fix
    far-shelf strips no altimetry reaches and whose offsets share a 2.5 m
    shift: to < 0.6 m rms, where strips alone stay > 1.5 m off.
T9  THICKNESS I/O + BASIS. A graph with thickness nodes and a field saves and
    reloads to the same adjustment; a hat basis evaluated at a time added later
    is a partition of unity.
T10 EXACTNESS, EVERY BLOCK. Plane nodes, a shared bias, thickness nodes with
    campaign biases, a correction field, unequal observation weights and a hat
    basis with its curvature prior: ``adjust`` equals the direct sparse solve of
    the same normal equations to 1e-6 m.
T11 THE KNOT PRIOR DOES NOT BEND TRENDS. A shelf thinning 2.5 m/yr over 14 years,
    strips sparse at both ends of the record (1 m offset priors), anchors only in
    the last five years: a drift common to every datum and the opposite drift in
    the surface fit the data equally, so the priors choose. A 10 m knot-value prior
    picks the flatter surface (datums off by metres, trending > 0.3 m/yr -- what the
    PIG altimetry graph did); the default 100 m recovers them to < 0.2 m rms.

Run::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    $PY tests/gate_epoch_graph.py
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from stereo_melt.coregister.tilt import fit_tilt_stack  # noqa: E402
from stereo_melt.graph import EpochGraph, GridField, NodeModel, adjust, hat_basis  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        FAILS.append(name)


def grid(ny=40, nx=56, dx=250.0):
    x = -1.6e6 + dx * np.arange(nx)
    y = -2.5e5 - dx * np.arange(ny)
    return x, y, np.meshgrid(x, y)


def tilt_stack(rng, T=14):
    x, y, (X, Y) = grid()
    t = pd.to_datetime("2015-01-01") + pd.to_timedelta(np.sort(rng.uniform(0, 6 * 365, T)), unit="D")
    td = (t - t[0]).days.values.astype(float)
    surf = 50.0 + 3e-4 * (X - X.mean()) + 5.0 * np.sin(Y / 3e3)
    trend = -0.004 * (1 + (X - X.min()) / np.ptp(X))                    # m/day
    z = np.full((T, y.size, x.size), np.nan)
    for k in range(T):
        r0, c0 = rng.integers(0, 20), rng.integers(0, 24)
        h, w = rng.integers(16, 40 - r0 + 1), rng.integers(20, 56 - c0 + 1)
        cov = np.zeros((y.size, x.size), bool)
        cov[r0:r0 + h, c0:c0 + w] = True
        plane = (rng.normal(0, 0.3) + rng.normal(0, 2e-6) * (X - X[cov].mean())
                 + rng.normal(0, 1e-6) * (Y - Y[cov].mean()))
        zk = surf + trend * td[k] + plane + rng.normal(0, 0.3, X.shape)
        zk[rng.uniform(size=X.shape) < 0.02] += 25.0                     # blunders, for IRLS
        z[k] = np.where(cov, zk, np.nan)
    return xr.DataArray(z, dims=("time", "y", "x"), coords={"time": t, "y": y, "x": x,
                        "dem_id": ("time", np.array([f"S{k}" for k in range(T)]))})


def t1(rng):
    print("T1 tilt equivalence")
    st = tilt_stack(rng)
    T = st.sizes["time"]
    ez = rng.uniform(0.1, 2.0, T)
    for robust in (False, True):
        params, _ = fit_tilt_stack(st, min_width=2000.0, Ez=ez, robust=robust, solver="spsolve")
        g = EpochGraph.from_stack(st, models=NodeModel(plane=True, ez=1.0), ez=ez, min_width=2000.0, verbose=False)
        sol = adjust(g, pixel_sigma=(10.0, 1.0), robust=robust, pcg_rtol=1e-13, verbose=False)
        dz = sol.nodes["dz"].to_numpy()
        m = dz.mean()
        pf = sol.pixel_fields(g)
        sup = params.obs_support.values
        e_dz = np.max(np.abs((dz - m) - params.tilt_dz.values))
        e_dx = np.max(np.abs(sol.nodes["dx"].to_numpy() - params.tilt_dx.values))
        e_dy = np.max(np.abs(sol.nodes["dy"].to_numpy() - params.tilt_dy.values))
        e_int = np.nanmax(np.abs((pf.intercept.values + m - params.intercept.values)[sup]))
        e_tr = np.nanmax(np.abs((pf.trend_per_day.values - params.dhdt.values)[sup]))
        tag = "IRLS" if robust else "plain"
        check(f"{tag}: same plane flags", np.array_equal(sol.nodes["fit_xy"].to_numpy(), params.fit_xy.values))
        check(f"{tag}: offsets and slopes", e_dz < 1e-5 and e_dx < 1e-10 and e_dy < 1e-10,
              f"|d dz| {e_dz:.1e} m, |d dx| {e_dx:.1e}, |d dy| {e_dy:.1e}")
        check(f"{tag}: intercept and trend", e_int < 1e-5 and e_tr < 1e-8,
              f"|d int| {e_int:.1e} m, |d trend| {e_tr:.1e} m/day")


def shelf_case(rng, with_is2: bool, with_cs2: bool = False):
    x, y, (X, Y) = grid(ny=36, nx=60)
    grounded = X < x[18]
    far = X >= x[40]                                                       # only shelf-only strips go here
    T0 = pd.Timestamp("2019-01-01")
    surf = 40.0 + 2e-4 * (X - X.mean()) + 3.0 * np.cos(X / 2.5e3) * np.sin(Y / 2e3)
    thin = np.where(grounded, 0.0, -0.002)                                 # m/day on the shelf
    epochs, src, truth = [], [], []

    def add(t, z, s, off):
        epochs.append((t, z))
        src.append(s)
        truth.append(off)

    for k in range(12):                                                    # aligned: grounded + near shelf
        t = T0 + pd.Timedelta(days=float(rng.uniform(0, 1500)))
        td = (t - T0).days
        off = rng.normal(0, 0.05)
        cov = X < x[40]
        add(t, np.where(cov, surf + thin * td + off + rng.normal(0, 0.3, X.shape), np.nan), "strip", off)
    for k in range(8):                                                     # shelf-only, far shelf
        t = T0 + pd.Timedelta(days=float(rng.uniform(0, 1500)))
        td = (t - T0).days
        off = rng.normal(0, 3.0)
        cov = far
        add(t, np.where(cov, surf + thin * td + off + rng.normal(0, 0.3, X.shape), np.nan), "nocorr", off)
    if with_is2:
        for k in range(10):                                                # tracks across the whole shelf
            t = T0 + pd.Timedelta(days=float(rng.uniform(0, 1500)))
            td = (t - T0).days
            cols = rng.choice(np.arange(18, 60), 3, replace=False)
            cov = np.zeros(X.shape, bool)
            cov[:, cols] = True
            add(t, np.where(cov, surf + thin * td + rng.normal(0, 0.1, X.shape), np.nan), "is2", 0.0)
    if with_cs2:
        for k in range(40):
            t = T0 + pd.Timedelta(days=float(rng.uniform(0, 1500)))
            td = (t - T0).days
            off = -1.8 + rng.normal(0, 1.3)
            r0 = rng.integers(0, 24)
            cov = np.zeros(X.shape, bool)
            cov[r0:r0 + 12, 18:] = True
            zk = surf + thin * td + off + rng.normal(0, 0.8, X.shape)
            zk[rng.uniform(size=X.shape) < 0.02] -= 50.0
            add(t, np.where(cov, zk, np.nan), "cs2", off)
    order = np.argsort([e[0] for e in epochs])
    st = xr.DataArray(np.stack([epochs[i][1] for i in order]), dims=("time", "y", "x"),
                      coords={"time": [epochs[i][0] for i in order], "y": y, "x": x,
                              "source": ("time", np.array([src[i] for i in order]))})
    return st, np.array([truth[i] for i in order]), np.array([src[i] for i in order])


MODELS = {"strip": NodeModel(plane=False, ez=0.1), "nocorr": NodeModel(plane=False, ez=5.0),
          "is2": NodeModel(plane=False, ez=0.05, obs_sigma=0.3),
          "cs2": NodeModel(plane=False, ez=1.5, obs_sigma=1.0, group="cs2", group_sigma=10.0)}


def t2(rng):
    print("T2 anchoring shelf-only strips")
    errs = {}
    for with_is2 in (False, True):
        st, truth, src = shelf_case(np.random.default_rng(7), with_is2)
        g = EpochGraph.from_stack(st, models=MODELS, verbose=False)
        sol = adjust(g, pixel_sigma=(10.0, 1.0), robust=False, verbose=False)
        sel = src == "nocorr"
        errs[with_is2] = float(np.sqrt(np.mean((sol.nodes["dz"].to_numpy()[sel] - truth[sel]) ** 2)))
    check("strips alone cannot fix the far-shelf datums", errs[False] > 1.5, f"rms {errs[False]:.2f} m")
    check("ICESat-2-like passes anchor them", errs[True] < 0.15, f"rms {errs[True]:.3f} m")


def t3(rng):
    print("T3 shared CryoSat-2-like bias")
    st, truth, src = shelf_case(np.random.default_rng(11), with_is2=True, with_cs2=True)
    g = EpochGraph.from_stack(st, models=MODELS, verbose=False)
    sol = adjust(g, pixel_sigma=(10.0, 1.0), robust=True, scale_by="source", verbose=False)
    bias = float(sol.groups["bias"].iloc[0])
    sel = src == "cs2"
    tot = sol.nodes["dz"].to_numpy()[sel] + sol.nodes["group_bias"].to_numpy()[sel]
    rms = float(np.sqrt(np.mean((tot - truth[sel]) ** 2)))
    check("group bias recovered", abs(bias + 1.8 - np.mean(truth[sel] + 1.8)) < 0.1 and abs(bias + 1.8) < 0.5,
          f"bias {bias:+.2f} m (sample mean of truth {np.mean(truth[sel]):+.2f})")
    check("per-pass total offsets", rms < 0.25, f"rms {rms:.3f} m")
    rej = sol.weights[(g.obs_val < -30)]
    check("rift returns rejected by the IRLS", np.mean(rej == 0) > 0.95, f"{np.mean(rej == 0) * 100:.0f}% zero weight")


def t4():
    print("T4 epoch-epoch edges")
    x, y, (X, Y) = grid(ny=4, nx=5)
    z = np.full((3, 4, 5), np.nan)
    z[0, :2, :] = 1.0
    z[1, 1:3, :] = 3.0
    z[2, 3, :] = 0.0
    st = xr.DataArray(z, dims=("time", "y", "x"),
                      coords={"time": pd.to_datetime(["2020-01-01", "2020-01-11", "2020-02-01"]), "y": y, "x": x})
    e = EpochGraph.from_stack(st, models=NodeModel(plane=False), verbose=False).edges()
    row = e[(e.a == 0) & (e.b == 1)]
    check("one edge (0, 1) of 5 shared pixels, mean diff -2 m, 10 days",
          len(e) == 1 and int(row.n_shared.iloc[0]) == 5 and abs(row.mean_diff.iloc[0] + 2.0) < 1e-12
          and abs(row.dt_days.iloc[0] - 10.0) < 1e-9, e.to_dict("records"))


def t5(rng):
    print("T5 save / load")
    st, truth, src = shelf_case(np.random.default_rng(3), with_is2=True)
    g = EpochGraph.from_stack(st, models=MODELS, verbose=False)
    with tempfile.TemporaryDirectory() as d:
        g.save(d)
        h = EpochGraph.load(d)
    a = adjust(g, robust=False, verbose=False)
    b = adjust(h, robust=False, verbose=False)
    da = np.max(np.abs(a.nodes["dz"].to_numpy() - b.nodes["dz"].to_numpy()))
    check("reloaded graph adjusts the same", da < 1e-4, f"max |d dz| {da:.1e} m (float32 storage)")
    check("node table survives", list(h.nodes.columns) == list(g.nodes.columns) and len(h.nodes) == len(g.nodes))


def t6(rng):
    print("T6 measured datum priors (control-residual planes)")
    st, truth, src = shelf_case(np.random.default_rng(7), with_is2=False)
    meas = truth + np.random.default_rng(5).normal(0, 0.1, truth.size)        # control measures each datum
    ez = np.where(src == "nocorr", 0.15, 0.1)
    errs = {}
    for centred in (False, True):
        mean = (meas if centred else np.zeros_like(meas), np.zeros_like(meas), np.zeros_like(meas))
        g = EpochGraph.from_stack(st, models=MODELS, ez=ez, prior_mean=mean, verbose=False)
        sol = adjust(g, robust=False, verbose=False)
        sel = src == "nocorr"
        errs[centred] = float(np.sqrt(np.mean((sol.nodes["dz"].to_numpy()[sel] - truth[sel]) ** 2)))
    spread = float(np.sqrt(np.mean(truth[src == "nocorr"] ** 2)))
    check("zero-centred priors leave the unconstrained part (a common shift + drift in time) wrong",
          errs[False] > 0.5, f"rms {errs[False]:.2f} m (true offsets spread {spread:.2f} m; the network fixes "
          f"their differences, not their mean or drift)")
    check("priors centred on the measured datum recover them", errs[True] < 0.12 and errs[True] < errs[False] / 5,
          f"rms {errs[True]:.3f} m")


R_FLOAT = 1027.0 / (1027.0 - 918.0)       # rho_w / (rho_w - rho_i)
C_RADAR = 1.0 / 1.775                      # firn fraction a sounder converted with ice permittivity keeps
RADAR = NodeModel(plane=False, ez=15.0 / R_FLOAT, obs_sigma=10.0 / R_FLOAT)


def radar_case(seed: int, far: bool):
    """Strips over a shelf (aligned everywhere, or aligned + far-shelf nocorr) and radar picks across it."""
    rng = np.random.default_rng(seed)
    x, y, (X, Y) = grid(ny=36, nx=60)
    T0 = pd.Timestamp("2014-01-01")
    surf = 45.0 + 2e-4 * (X - X.mean()) + 3.0 * np.cos(X / 2.5e3) * np.sin(Y / 2e3)
    thin = -0.002
    epochs, src, truth = [], [], []
    for k in range(12):
        t = T0 + pd.Timedelta(days=float(rng.uniform(0, 1500)))
        off = rng.normal(0, 0.05)
        cov = (X < x[40]) if far else np.ones(X.shape, bool)
        epochs.append((t, np.where(cov, surf + thin * (t - T0).days + off + rng.normal(0, 0.3, X.shape), np.nan)))
        src.append("strip")
        truth.append(off)
    if far:
        for k in range(8):
            t = T0 + pd.Timedelta(days=float(rng.uniform(0, 1500)))
            off = 2.5 + rng.normal(0, 1.5)                                # a common shift nothing on the grid sees
            epochs.append((t, np.where(X >= x[40], surf + thin * (t - T0).days + off + rng.normal(0, 0.3, X.shape),
                                       np.nan)))
            src.append("nocorr")
            truth.append(off)
    order = np.argsort([e[0] for e in epochs])
    st = xr.DataArray(np.stack([epochs[i][1] for i in order]), dims=("time", "y", "x"),
                      coords={"time": [epochs[i][0] for i in order], "y": y, "x": x,
                              "source": ("time", np.array([src[i] for i in order]))})
    d_prior = 10.0 + 1.0 * (X - X.min()) / np.ptp(X)
    field = GridField.covering("firn", x, y, 2500.0, sigma=3.0, smooth_sigma=2.0)
    fx = field.x0 + field.spacing * (np.arange(field.n) % field.nx)
    fy = field.y0 + field.spacing * (np.arange(field.n) // field.nx)
    node_vals = 2.5 * np.sin(2 * np.pi * (fx - field.x0) / 16e3) * np.cos(2 * np.pi * (fy - field.y0) / 12e3)
    d_true = d_prior + field.evaluate(node_vals, X, Y)
    rows = []
    for f in range(8):                                                   # a flight: one row line, one column line
        t = T0 + pd.Timedelta(days=float(rng.uniform(0, 1500)))
        bias = rng.normal(0, 8.0)
        r0, c0 = rng.integers(2, 34), rng.integers(20, 58)
        lines = [(np.full(500, y[r0]), np.linspace(x[18], x[-1], 500)), (np.linspace(y[0], y[-1], 400), np.full(400, x[c0]))]
        for py, px in lines:
            ci = np.rint((px - x[0]) / 250.0).astype(int)
            ri = np.rint((py - y[0]) / -250.0).astype(int)
            s_t = surf[ri, ci] + thin * (t - T0).days
            d = d_true[ri, ci]
            H = R_FLOAT * s_t - (R_FLOAT - C_RADAR) * d + bias + rng.normal(0, 20.0, px.size)
            rows.append(pd.DataFrame({"x": px, "y": py, "time": t, "thickness": H, "flight": f"F{f}", "bias": bias}))
    picks = pd.concat(rows, ignore_index=True)
    picks = picks[picks.x >= x[18]]                                      # floating part only
    return st, np.array([truth[i] for i in order]), np.array([src[i] for i in order]), picks, d_prior, d_true, field


def t7(rng):
    print("T7 thickness observations + firn field")
    st, truth, src, picks, d_prior, d_true, field = radar_case(21, far=False)
    models = {"strip": NodeModel(plane=False, ez=0.1)}
    g0 = EpochGraph.from_stack(st, models=models, verbose=False)
    s0 = adjust(g0, robust=False, verbose=False)
    g = EpochGraph.from_stack(st, models=models, verbose=False)
    info = g.add_thickness(picks, model=RADAR, source="radar", rho_ratio=R_FLOAT, firn_in_thickness=C_RADAR,
                           node="flight", firn_prior=d_prior, firn_field=field, verbose=False)
    sol = adjust(g, robust=True, scale_by="source", verbose=False)
    est = sol.field_grid(g, "firn").values
    radar = g.obs_node >= len(st.time)
    pix = g.pix_flat[np.unique(g.obs_pix[radar])]
    true_c = (d_true - d_prior).ravel()[pix]
    est_c = est.ravel()[pix]
    err = (est_c - est_c.mean()) - (true_c - true_c.mean())
    rel = float(np.sqrt(np.mean(err ** 2)) / np.sqrt(np.mean((true_c - true_c.mean()) ** 2)))
    check("firn correction pattern along the tracks", rel < 0.3, f"rms error {rel * 100:.0f}% of the pattern's rms "
          f"({np.sqrt(np.mean((true_c - true_c.mean()) ** 2)):.2f} m)")
    nd = sol.nodes.iloc[len(st.time):]
    b_est = ((nd["dz"] + nd["group_bias"]) * nd["unit_scale"]).to_numpy()
    b_true = picks.groupby("flight")["bias"].first().reindex(nd["dem_id"]).to_numpy()
    e_b = float(np.sqrt(np.mean(((b_est - b_est.mean()) - (b_true - b_true.mean())) ** 2)))
    check("relative flight biases", e_b < 3.0, f"rms {e_b:.2f} m of thickness (true spread "
          f"{np.std(b_true):.1f} m; common mode: biases {b_est.mean() - b_true.mean():+.1f} m, firn "
          f"{est_c.mean() - true_c.mean():+.2f} m)")
    dmove = float(np.max(np.abs(sol.nodes["dz"].to_numpy()[:len(st.time)] - s0.nodes["dz"].to_numpy())))
    check("strip datums unmoved by the thickness rows", dmove < 0.02, f"max |d dz| {dmove * 100:.2f} cm; "
          f"{int(info.n_cells.sum())} cell observations on {len(info)} flights")


def t8(rng):
    print("T8 thickness rows anchor far-shelf strips")
    st, truth, src, picks, d_prior, d_true, field = radar_case(33, far=True)
    models = {"strip": NodeModel(plane=False, ez=0.1), "nocorr": NodeModel(plane=False, ez=5.0)}
    sel = src == "nocorr"
    errs = {}
    for with_radar in (False, True):
        g = EpochGraph.from_stack(st, models=models, verbose=False)
        if with_radar:
            d_known = d_true + np.random.default_rng(1).normal(0, 0.3, d_true.shape)
            g.add_thickness(picks, model=NodeModel(plane=False, ez=5.0 / R_FLOAT, obs_sigma=10.0 / R_FLOAT),
                            source="radar", rho_ratio=R_FLOAT, firn_in_thickness=C_RADAR, node="flight",
                            firn_prior=d_known, verbose=False)
        sol = adjust(g, robust=False, verbose=False)
        errs[with_radar] = float(np.sqrt(np.mean((sol.nodes["dz"].to_numpy()[:len(st.time)][sel] - truth[sel]) ** 2)))
    check("strips alone cannot fix the far-shelf datums", errs[False] > 1.5, f"rms {errs[False]:.2f} m")
    check("radar thickness with a known firn anchors them", errs[True] < 0.6, f"rms {errs[True]:.2f} m")


def t9(rng):
    print("T9 thickness nodes and fields: save / load, basis at new times")
    st, truth, src, picks, d_prior, d_true, field = radar_case(5, far=False)
    tb, prec = hat_basis(st.time.values, 365.0, 2.0)
    g = EpochGraph.from_stack(st, models={"strip": NodeModel(plane=False, ez=0.1)}, basis=tb, verbose=False)
    g.add_thickness(picks, model=RADAR, source="radar", rho_ratio=R_FLOAT, firn_in_thickness=C_RADAR, node="flight",
                    firn_prior=d_prior, firn_field=field, verbose=False)
    with tempfile.TemporaryDirectory() as d:
        g.save(d)
        h = EpochGraph.load(d)
    a = adjust(g, pixel_precision=prec, robust=False, verbose=False)
    b = adjust(h, pixel_precision=prec, robust=False, verbose=False)
    dz = float(np.max(np.abs(a.nodes["dz"].to_numpy() - b.nodes["dz"].to_numpy())))
    df = float(np.max(np.abs(a.fields["firn"] - b.fields["firn"])))
    check("reloaded graph adjusts the same", dz < 1e-3 and df < 1e-3, f"max |d dz| {dz:.1e}, |d firn| {df:.1e} m")
    B = tb(pd.to_datetime(["2013-06-01", "2015-03-15", "2030-01-01"]).values)
    check("hat basis at new times is a partition of unity", np.allclose(B.sum(axis=1), 1.0) and (B >= 0).all())


def dense_reference(g, pix_precision):
    """The adjustment's normal equations assembled explicitly and solved directly (no Schur, no PCG)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    n, K, npx, q = g.nodes, g.n_nodes, g.n_pixels, g.basis.shape[1]
    fit = n["fit_xy"].to_numpy(bool) & (n["n_obs"].to_numpy() > 0)
    nxy, G, F = int(fit.sum()), len(g.groups), g.obs_field.shape[1]
    col_x = np.full(K, -1)
    col_y = np.full(K, -1)
    col_x[fit] = K + np.arange(nxy)
    col_y[fit] = K + nxy + np.arange(nxy)
    grp = n["group"].to_numpy(int)
    P = K + 2 * nxy + G + F
    N = g.n_obs
    i = np.arange(N)
    k = g.obs_node
    rows, cols, vals = [], [], []

    def add(r, c, v):
        rows.append(r)
        cols.append(c)
        vals.append(v)
    Gi = g.basis[k]
    for a in range(q):                                                    # pixel coefficients first
        add(i, g.obs_pix * q + a, Gi[:, a])
    off = npx * q
    add(i, off + k, np.ones(N))
    hx = col_x[k] >= 0
    add(i[hx], off + col_x[k][hx], g.obs_xn[hx])
    add(i[hx], off + col_y[k][hx], g.obs_yn[hx])
    hg = grp[k] >= 0
    add(i[hg], off + K + 2 * nxy + grp[k][hg], np.ones(int(hg.sum())))
    Ac = g.obs_field.tocoo()
    add(Ac.row, off + K + 2 * nxy + G + Ac.col, Ac.data)
    X = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, off + P))
    w = g.obs_w / n["obs_sigma"].to_numpy(float)[k] ** 2
    prior_e = np.concatenate([1 / n["ez"].to_numpy(float) ** 2, 1 / n["ex"].to_numpy(float)[fit] ** 2,
                              1 / n["ey"].to_numpy(float)[fit] ** 2, 1 / g.groups["sigma"].to_numpy(float) ** 2])
    mean_e = np.concatenate([n["dz0"].to_numpy(float), n["dx0"].to_numpy(float)[fit], n["dy0"].to_numpy(float)[fit],
                             np.zeros(G)])
    L = sp.block_diag([sp.kron(sp.identity(npx), sp.csr_matrix(pix_precision)), sp.diags(prior_e),
                       g.field_precision()], format="csr")
    mu = np.concatenate([np.zeros(off), mean_e, np.zeros(F)])
    u = spsolve((X.T @ sp.diags(w) @ X + L).tocsc(), X.T @ (w * g.obs_val) + L @ mu)
    return u[off:off + K], u[off + K + 2 * nxy + G:]


def t10(rng):
    print("T10 exactness against the direct solve (planes, biases, thickness, field, hat basis, weights)")
    st, truth, src, picks, d_prior, d_true, field = radar_case(9, far=True)
    tb, prec = hat_basis(st.time.values, 300.0, 2.0)
    models = {"strip": NodeModel(plane=True, ez=0.3), "nocorr": NodeModel(plane=True, ez=5.0, group="nocorr",
                                                                           group_sigma=4.0)}
    g = EpochGraph.from_stack(st, models=models, min_width=2000.0, basis=tb, verbose=False)
    g.add_thickness(picks.assign(campaign=np.where(picks.flight.isin(["F0", "F1", "F2"]), "A", "B")),
                    model=RADAR, source="radar", rho_ratio=R_FLOAT, firn_in_thickness=C_RADAR, node="flight",
                    group="campaign", firn_prior=d_prior, firn_field=field, verbose=False)
    g.obs_w = np.random.default_rng(2).uniform(0.5, 2.0, g.n_obs)
    sol = adjust(g, pixel_precision=prec, robust=False, pcg_rtol=1e-13, verbose=False)
    dz_ref, f_ref = dense_reference(g, prec)
    e_dz = float(np.max(np.abs(sol.nodes["dz"].to_numpy() - dz_ref)))
    e_f = float(np.max(np.abs(sol.fields["firn"] - f_ref)))
    check("offsets and field equal the direct solve", e_dz < 1e-6 and e_f < 1e-6,
          f"max |d dz| {e_dz:.1e} m, |d field| {e_f:.1e} m ({int(g.nodes['fit_xy'].sum())} plane nodes, "
          f"{len(g.groups)} biases, {g.obs_field.shape[1]} field nodes, {len(tb.knots)} knots)")


def thinning_case(seed):
    rng = np.random.default_rng(seed)
    x, y, (X, Y) = grid(ny=20, nx=30)
    T0 = pd.Timestamp("2010-01-01")
    surf = 50.0 + 3.0 * np.cos(X / 2e3) * np.sin(Y / 1.5e3)
    thin = -2.5 / 365.25
    ep, src, truth = [], [], []
    for d in np.sort(rng.beta(2.0, 2.0, 30)) * 14 * 365.25:                # strips sparse at both ends
        off = rng.normal(0, 0.3)
        ep.append((T0 + pd.Timedelta(days=float(d)), surf + thin * d + off + rng.normal(0, 0.3, X.shape)))
        src.append("strip")
        truth.append(off)
    for d in np.sort(rng.uniform(9, 14, 12)) * 365.25:                     # anchors in the last five years
        cov = np.zeros(X.shape, bool)
        cov[:, rng.choice(x.size, 3, replace=False)] = True
        ep.append((T0 + pd.Timedelta(days=float(d)), np.where(cov, surf + thin * d + rng.normal(0, 0.1, X.shape),
                                                                 np.nan)))
        src.append("is2")
        truth.append(0.0)
    o = np.argsort([e[0] for e in ep])
    st = xr.DataArray(np.stack([ep[i][1] for i in o]), dims=("time", "y", "x"),
                      coords={"time": [ep[i][0] for i in o], "y": y, "x": x,
                              "source": ("time", np.array([src[i] for i in o]))})
    return st, np.array([truth[i] for i in o]), np.array([src[i] for i in o])


def t11(rng):
    print("T11 the knot-value prior and trends")
    st, truth, src = thinning_case(4)
    models = {"strip": NodeModel(plane=False, ez=1.0), "is2": NodeModel(plane=False, ez=0.1, obs_sigma=0.3)}
    yrs = (pd.to_datetime(st.time.values) - pd.Timestamp("2010-01-01")).days.values / 365.25
    s = src == "strip"
    out = {}
    for vs in (10.0, None):
        tb, prec = hat_basis(st.time.values, 365.25, 2.0) if vs is None else hat_basis(st.time.values, 365.25, 2.0,
                                                                                         value_sigma=vs)
        g = EpochGraph.from_stack(st, models=models, basis=tb, verbose=False)
        err = adjust(g, pixel_precision=prec, robust=False, verbose=False).nodes["dz"].to_numpy()[s] - truth[s]
        out[vs] = (float(np.sqrt(np.mean(err ** 2))), float(np.polyfit(yrs[s], err, 1)[0]))
    check("a 10 m knot-value prior bends the trend (the failure mode)", out[10.0][0] > 1.0 and abs(out[10.0][1]) > 0.3,
          f"datum rms {out[10.0][0]:.2f} m, trend {out[10.0][1]:+.2f} m/yr")
    check("the default prior does not", out[None][0] < 0.2 and abs(out[None][1]) < 0.05,
          f"datum rms {out[None][0]:.2f} m, trend {out[None][1]:+.3f} m/yr")


def main() -> int:
    rng = np.random.default_rng(0)
    t1(rng)
    t2(rng)
    t3(rng)
    t4()
    t5(rng)
    t6(rng)
    t7(rng)
    t8(rng)
    t9(rng)
    t10(rng)
    t11(rng)
    if FAILS:
        print(f"GATE FAILED: {FAILS}")
        return 1
    print("GATE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
