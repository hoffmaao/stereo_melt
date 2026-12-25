"""Two checks of a solved epoch graph before a melt run reads its levels (stereo_melt's interpreter, from ``examples/``)::

    $PY -W ignore -m shelves.graph_gates --graph <solved graph> --package <package.npz> --tide-layer <layer.npz> [--plain <graph with the firn still in>]

Tide: the offsets of the passes and of the strips over floating ice must not follow the tide and barometer that were taken out of them (slope 0; +-1: the whole tide sits in the offsets,
because the product had taken it out already, or because it was not taken out). After ``graph_tide_check.py`` of stokes_ensemble.
Firn: what is left in the levelled heights of a firn model's changes in time (``firn_changes.py``), by a regression with a level for every 2 km block, one trend, one yearly cycle and the
modelled air: 1 = all of it, 0 = nothing. Heights that had it taken out before the solve should give 0; a graph solved with the firn in gives something between 0 and 1, because the wish
for smooth surfaces and the free offsets of the strips take a part of it. Sd: quarters of years redrawn.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


def nmad(e):
    return 1.4826 * float(np.median(np.abs(e - np.median(e))))


def decimal_year(t):
    t = pd.DatetimeIndex(t)
    return (t.year + (t.dayofyear - 1 + t.hour / 24) / 365.25).to_numpy(float)


def tide_gate(g: Path, layer: Path, rng) -> dict:
    """Slope of the offsets on tide + barometer by source, its sd, epochs, scatter of the two (m)."""
    n, o, p, q = pd.read_parquet(g / "solution_nodes.parquet"), np.load(g / "observations.npz"), np.load(g / "pixels.npz"), np.load(layer, allow_pickle=True)
    key = {k: i for i, k in enumerate(q["dem_id"].astype(str))}
    k = np.array([key.get(i, -1) for i in n["dem_id"].astype(str)])
    row, col = np.divmod(p["flat_index"], p["x"].size)
    r, c = (np.array([np.argmin(np.abs(q[a] - v)) for v in p[a]])[i] for a, i in (("y", row), ("x", col)))
    w, hc, P = q["w_float"][r, c], (q["hc_re"] + 1j * q["hc_im"])[:, r, c], q["P_re"] + 1j * q["P_im"]
    px, nd, K = o["pixel"], o["node"], len(n)
    m = np.bincount(nd, minlength=K)
    mean = lambda v: np.bincount(nd, np.nan_to_num(v)[px], K) / np.maximum(m, 1)  # noqa: E731
    H, wm = np.stack([mean(w * h.real) + 1j * mean(w * h.imag) for h in hc]), mean(w)
    T = np.where(k >= 0, np.real(np.einsum("cn,nc->n", H, P[np.maximum(k, 0)])) + wm * q["ibe"][np.maximum(k, 0)], np.nan)

    def fit(x, v):
        A, keep = np.c_[x, np.ones(v.size)], np.ones(v.size, bool)
        for _ in range(6):
            b = np.linalg.lstsq(A[keep], v[keep], rcond=None)[0]
            e = v - A @ b
            keep = np.abs(e - np.median(e[keep])) < 3.5 * nmad(e[keep]) + 1e-9
        return b[0]
    out = {}
    for s in n["source"].unique():
        j = np.flatnonzero((n["source"] == s).to_numpy() & (m >= 30) & (wm > 0.5) & np.isfinite(T))
        if j.size < 8:
            continue
        v = n["dz"].to_numpy(float)[j]
        sd = np.std([fit(T[i], v[a]) for a in (rng.integers(0, j.size, j.size) for _ in range(300)) for i in (j[a],)])
        out[s] = dict(slope=float(fit(T[j], v)), sd=float(sd), epochs=int(j.size), tide_sd_m=float(T[j].std()), offsets_nmad_m=nmad(v))
    return out


def firn_gate(g: Path, plain: Path, package: Path, rng, draws=100) -> dict:
    """Slope on each model's air, and its sd, of CryoSat-2 as it enters, of the graph's surfaces at its places and times, and of the levelled strips; floating ice."""
    n, o, p, k = pd.read_parquet(g / "solution_nodes.parquet"), np.load(g / "observations.npz"), np.load(g / "pixels.npz"), np.load(package)
    raw = np.load(plain / "observations.npz")["value"]
    air = {m: raw - np.load(plain.with_name(f"{plain.name}_dfirn_{m}") / "observations.npz")["value"] for m in ("imau", "gemb") if plain.with_name(f"{plain.name}_dfirn_{m}").exists()}
    r0, r1, c0, c1 = k["window"]
    nx, fl = p["x"].size, np.zeros((p["y"].size, p["x"].size), bool)
    fl[r0:r1, c0:c1] = k["domain"]
    on, src, t = fl.ravel()[p["flat_index"]][o["pixel"]], n["source"].to_numpy(), decimal_year(n["time"])
    with xr.open_dataset(g / "solution_pixels.nc") as ds:
        C = np.stack([ds[f"knot_{i}"].values.ravel()[p["flat_index"]] for i in range(p["basis"].shape[1])], 1)
    C -= np.median(C, 1, keepdims=True)
    out = {}
    for source, what in (("ctempo", "heights_as_they_enter"), ("ctempo", "graph_surfaces_there"), ("strip", "levelled_heights")):
        q = np.flatnonzero(on & (src[o["node"]] == source))
        e, j = o["node"][q], o["pixel"][q]
        v = o["value"][q].astype(float)
        if what.startswith("graph"):
            v = (p["basis"][e] * C[j]).sum(1)
        elif what.startswith("levelled"):
            v = v - sum(n[a].to_numpy()[e] * f for a, f in (("dz", 1.0), ("group_bias", 1.0), ("dx", o["x_centred"][q]), ("dy", o["y_centred"][q])))
        f = p["flat_index"][j]
        b = np.unique((f // nx // 8) * nx + f % nx // 8, return_inverse=True)[1]
        d = pd.DataFrame(dict(e=e, b=b, v=v, **{m: a[q] for m, a in air.items()})).groupby(["e", "b"]).median().reset_index()
        w = 1 / np.bincount(d.e)[d.e] if source != "strip" else np.ones(len(d))
        T, B = t[d.e], d.b.to_numpy()
        quarter = np.unique(np.floor(T * 4), return_inverse=True)[1]

        def fit(w, m):
            s = np.maximum(np.bincount(B, w), 1e-30)
            free = lambda c: c - (np.bincount(B, w * c) / s)[B]  # noqa: E731
            x, y = np.stack([free(c) for c in (T - 2017, np.cos(2 * np.pi * T), np.sin(2 * np.pi * T), d[m].to_numpy())], 1), free(d.v.to_numpy())
            c = np.linalg.solve(x.T @ (x * w[:, None]), x.T @ (w * y))
            return c[3], y - x @ c
        for m in air:
            keep = np.ones(len(d))
            for _ in range(6):
                c, res = fit(w * keep, m)
                keep = (np.abs(res) < 3.5 * nmad(res)) * 1.0
            K = quarter.max() + 1
            sd = np.std([fit(w * keep * np.bincount(rng.integers(0, K, K), minlength=K)[quarter], m)[0] for _ in range(draws)])
            out[f"{source}_{what}_{m}"] = dict(slope=float(c), sd=float(sd))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", type=Path, required=True)
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--tide-layer", type=Path, required=True)
    ap.add_argument("--plain", type=Path, default=None, help="the graph whose heights still have the firn in, with <plain>_dfirn_{imau,gemb} beside it")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    print(a.graph.name[-90:])
    for s, d in tide_gate(a.graph, a.tide_layer, rng).items():
        print(f"  tide, {s}: slope of the offsets on tide + barometer {d['slope']:+.3f} +- {d['sd']:.3f} ({d['epochs']} epochs, tide + barometer sd {d['tide_sd_m']:.2f} m, offsets nmad {d['offsets_nmad_m']:.2f} m)", flush=True)
    for s, d in (firn_gate(a.graph, a.plain, a.package, rng) if a.plain else {}).items():
        print(f"  firn, {s}: slope on the modelled air {d['slope']:+.2f} +- {d['sd']:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
