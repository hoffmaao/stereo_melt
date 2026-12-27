"""Gate: short-window advected ties recover strip datums (plane + floating offset) and the Ds/Dt prior error.

Synthetic: a rough surface advected at 1 km/yr in x while it thins at a spatially varying rate (the material
derivative), one half floating; strips with known planes and floating offsets plus 0.2 m white noise; ICESat-2-
like tracks (offset removed, 0.05 m noise) set the absolute level. The Ds/Dt prior is wrong by +0.8 m/yr over one
quarter of the domain. Pass: the recovered datum error matches truth to < 0.10 m rms over every strip's cells, the
prior error is recovered within 0.3 m/yr (tie-weighted) where it was injected, and without gamma unknowns it is worse.

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python; $PY tests/gate_advected_ties.py
"""
import numpy as np
import pandas as pd

from stereo_melt.graph.advected_ties import (LINK_COLUMNS, TieGrid, correction_field, solve_ties,
                                             strip_altimetry_ties, strip_strip_ties)

rng = np.random.default_rng(3)
ny, nx, dx = 160, 200, 250.0
x = np.arange(nx) * dx
y = (np.arange(ny) * dx)[::-1]
X, Y = np.meshgrid(x, y)
U = 1000.0                                                      # m/yr in x
ux, uy = np.full((ny, nx), U), np.zeros((ny, nx))
wfloat = (np.arange(ny)[:, None] >= ny // 2).astype(float) * np.ones((1, nx))   # south half floating


def topo(xx, yy):
    return (40 * np.sin(2 * np.pi * xx / 9000.0) * np.cos(2 * np.pi * yy / 13000.0)
            + 15 * np.sin(2 * np.pi * (xx + 0.3 * yy) / 4000.0) + 300 - 0.004 * yy)


def D_true(xx):                                                 # m/yr, material derivative, varies along flow
    return -1.0 - 2.0 * np.exp(-((xx - 25000.0) / 8000.0) ** 2)


def surface(t_yr):
    """s(x, t) = s0(x - U t) + integral of D along the parcel path (exact, by quadrature)."""
    tau = np.linspace(0.0, t_yr, 33)
    acc = np.trapz([D_true(X - U * (t_yr - s)) for s in tau], tau, axis=0) if t_yr > 0 else 0.0
    return topo(X - U * t_yr, Y) + acc


T0 = np.datetime64("2020-01-01")
n_strips = 36
days = np.sort(rng.uniform(0, 240, n_strips))
t = T0 + (days * 86400).astype("timedelta64[s]")
Z = np.full((n_strips, ny, nx), np.nan)
truth = np.zeros((n_strips, 4))
centres = np.zeros((n_strips, 2))
for k in range(n_strips):
    r0, c0 = rng.integers(0, ny - 70), rng.integers(0, nx - 90)
    sl = (slice(r0, r0 + 70), slice(c0, c0 + 90))
    xb, yb = X[sl].mean(), Y[sl].mean()
    centres[k] = xb, yb
    d0, ddx, ddy, df = rng.normal(0, 1.0), rng.normal(0, 2e-5), rng.normal(0, 2e-5), rng.normal(0, 0.3)
    truth[k] = d0, ddx, ddy, df
    s = surface(days[k] / 365.25)
    err = d0 + ddx * (X - xb) + ddy * (Y - yb) + wfloat * df
    Z[k][sl] = (s + err + rng.normal(0, 0.2, s.shape))[sl]

passes = []
for j in range(14):
    dd = rng.uniform(0, 240)
    c = rng.integers(5, nx - 5)
    r = np.arange(ny)
    cc = np.clip(c + ((r - ny / 2) * 0.15).astype(int), 0, nx - 1)
    s = surface(dd / 365.25)
    passes.append(("is2", T0 + np.timedelta64(int(dd * 86400), "s"), r, cc, s[r, cc] + rng.normal(0, 0.05, r.size)))

gamma_true = np.zeros((ny, nx))
gamma_true[: ny // 2, 80:] = 0.8                                # prior off by 0.8 m/yr on two coarse tiles (NE)
dsdt_prior = D_true(X) - gamma_true                             # gamma = true - prior


def run(gamma_on: bool):
    grid = TieGrid(x=x, y=y, ux=ux, uy=uy, dsdt=dsdt_prior, wfloat=wfloat, tile=32, gamma_tile=80, min_cells=40)
    links = strip_strip_ties(Z, t, grid, max_days=60, verbose=False)
    links += strip_altimetry_ties(Z, t, passes, grid, max_days=20, verbose=False)
    L = pd.DataFrame(links, columns=LINK_COLUMNS)
    sol = solve_ties(L, centres, sig_gamma=1.0 if gamma_on else 1e-6, sig_model=0.05,
                     source_sigma={"is2": 0.05}, verbose=False)
    err = []
    for q in sol.strips.itertuples(index=False):
        k = int(q.k)
        fin = np.isfinite(Z[k])
        est = correction_field(q, centres[k], X, Y, wfloat)[fin]
        tr = (truth[k, 0] + truth[k, 1] * (X - centres[k, 0]) + truth[k, 2] * (Y - centres[k, 1])
              + wfloat * truth[k, 3])[fin]
        err.append(np.sqrt(np.mean((est - tr) ** 2)))
    g = sol.gamma
    inj = g.gtile.isin(np.unique(grid.gtile_id[gamma_true > 0]))
    g_inj = float(np.average(g.gamma[inj], weights=g.n_ties[inj]))      # tie-weighted, over the injected tiles
    return np.sqrt(np.mean(np.square(err))), g_inj, len(L), sol


rms, g_ne, n, sol = run(True)
rms0, _, _, _ = run(False)
print(f"ties {n}; datum error rms {rms:.3f} m (no gamma unknowns: {rms0:.3f} m); gamma on the injected tiles {g_ne:+.2f} "
      f"m/yr (truth +0.80)")
ok = rms < 0.10 and abs(g_ne - 0.8) < 0.3 and rms0 > rms
print("PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
