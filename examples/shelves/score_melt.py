"""Scores of a shelf's melt runs (graph_melt ``run_trunk.py`` / :mod:`shelves.graph_melt_run`) side by side::

    $PY -m shelves.score_melt --shelf beardmore_shelf --runs _floating _budget _layer --titles floating production layer --graph <epoch graph> \
        [--reference NAME=FILE:VAR[:SCALE] ...] [--values results/beardmore_values.json]

Per run: flux, percentiles, share of the shelf that freezes, misfit to the strips and to every instrument that was held out (``heldout.npz``; also with
each pass's median taken out, because passes keep the offset the epoch graph gave them), and what the half-stack runs ``<run>_A`` / ``<run>_B`` say:
their correlation by wavelength (km) and the noise, half their difference (rms and NMAD; each half has twice the variance of the full stack). What the
halves share is not all signal: they have the velocity, the firn, the geoid and the graph's datums in common, and strips made from the same images
unless ``--halves img``. Most scores also come for the ice within and beyond 2 and 10 km of the grounded ice. ``--reference``: other maps on any grid
(xarray files), compared over the same cells beyond 2 km. Negative = melt. Writes ``results/<shelf>_melt_scores_<name>.json``; ``--values`` puts the same numbers
into one flat table per form, units in the names, next to what the file already has.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter

from shelves import config

OUT, RHO_I = Path("/wd2/projects/graph_melt/outputs"), 918.0
BANDS = ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, None))    # wavelengths, km
NEAR = (2, 10)                                                            # km from the grounded ice; within the first the ice may not float freely


def nmad(v):
    v = np.asarray(v, float)[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else np.nan


def smooth(f, m, s):
    """Gaussian mean (sd ``s`` cells) over the cells of ``m``."""
    return gaussian_filter(np.where(m, np.nan_to_num(f), 0.0), s) / np.maximum(gaussian_filter(m.astype(float), s), 1e-9)


def band(f, m, lo, hi, dx):
    """The part of ``f`` between two wavelengths (km; half power at the ends)."""
    s = lambda w: 0.187 * w * 1e3 / dx  # noqa: E731
    return (f if not lo else smooth(f, m, s(lo))) - (smooth(f, m, s(hi)) if hi else 0.0)


def label(lo, hi):
    return f"{lo}-{hi}km" if hi else f"over{lo}km"


def load(run):
    d = OUT / run
    if not (d / "result.npz").exists():
        return None
    z = np.load(d / "result.npz", allow_pickle=True)
    r = dict(melt=z["melt"].astype(float), mask=z["mask"], x=z["x"], y=z["y"], summary=json.load(open(d / "summary.json")), dir=d)
    if "melt_fixed_only" in z.files:
        r["fixed_only"], r["moving"] = z["melt_fixed_only"], z["melt_moving"]
    return r


def heldout(r, nodes):
    f = r["dir"] / "heldout.npz"
    if not f.exists():
        return {}
    h = np.load(f)
    e, src, out = h["z"] - h["model"], nodes["source"].to_numpy()[h["node"]], {}
    for s in np.unique(src):
        k = src == s
        q = e[k] - pd.Series(e[k]).groupby(h["node"][k]).transform("median").to_numpy()
        out[f"heldout_{s}_heights"] = int(k.sum())
        out[f"heldout_{s}_passes"] = int(np.unique(h["node"][k]).size)
        out[f"heldout_{s}_median_m"] = float(np.median(e[k]))
        out[f"heldout_{s}_nmad_m"] = nmad(e[k])
        out[f"heldout_{s}_nmad_within_pass_m"] = nmad(q)
    return out


def grounding_distance(x, y):
    """Distance (km) of every cell from grounded ice or rock (BedMachine's mask)."""
    with xr.open_dataset(config.recipe.BEDMACHINE_NC) as d:
        k = d.mask.sel(x=slice(x.min() - 3e4, x.max() + 3e4), y=slice(y.max() + 3e4, y.min() - 3e4)).load()
    f = xr.DataArray(distance_transform_edt(~np.isin(k.values, (1, 2))) * abs(float(k.x[1] - k.x[0])) / 1e3, coords=k.coords, dims=k.dims)
    return f.interp(x=xr.DataArray(x, dims="x"), y=xr.DataArray(y, dims="y")).transpose("y", "x").values


def score(r, gl):
    """Flat table of one run, units in the names; ``gl``: distance from the grounded ice (km)."""
    m, dx, f = r["mask"], abs(float(r["x"][1] - r["x"][0])), r["melt"]
    flux = lambda v, on: float(np.nansum(v[on]) * dx ** 2 * RHO_I / 1e12)  # noqa: E731
    v = f[m]
    o = dict(run=r["dir"].name, area_km2=float(m.sum() * dx ** 2 / 1e6), flux_gt_yr=flux(f, m), mean_m_yr=float(np.nanmean(v)))
    o |= {f"p{q:02d}_m_yr": float(np.nanpercentile(v, q)) for q in (5, 25, 50, 75, 95)}
    o |= dict(rms_m_yr=float(np.sqrt(np.nanmean(v ** 2))), melting_cells_flux_gt_yr=flux(np.minimum(f, 0), m), freezing_cells_flux_gt_yr=flux(np.maximum(f, 0), m),
              accretion_fraction_over_0_m_yr=float(np.mean(v > 0)), accretion_fraction_over_2_m_yr=float(np.mean(v > 2)))
    zones = [(f"{w}_{d}km_of_grounded_ice", m & ((gl <= d) == (w == "within"))) for d in NEAR for w in ("within", "beyond")]
    for n, on in zones:
        o |= {f"{n}_area_km2": float(on.sum() * dx ** 2 / 1e6), f"{n}_flux_gt_yr": flux(f, on), f"{n}_mean_m_yr": float(np.nanmean(f[on])), f"{n}_rms_m_yr": float(np.sqrt(np.nanmean(f[on] ** 2)))}
    o["strips_nmad_m"] = r["summary"]["residual_by_source_m"]["strip"]["nmad"]
    if "glas" in r["summary"]["residual_by_source_m"]:
        o["icesat1_nmad_m"] = r["summary"]["residual_by_source_m"]["glas"]["nmad"]
    inner = binary_erosion(m, iterations=2)
    far = inner & (gl > NEAR[0])
    o |= {f"beyond_{d}km_of_grounded_ice_rms_{label(*b)}_m_yr": float(np.sqrt(np.mean(band(f, m, *b, dx)[inner & (gl > d)] ** 2))) for d in NEAR for b in BANDS}
    if r.get("A") and r.get("B"):
        A, B = r["A"]["melt"], r["B"]["melt"]
        o |= dict(flux_half_A_gt_yr=flux(A, m), flux_half_B_gt_yr=flux(B, m))
        for n, on in [("", inner)] + [(n + "_", inner & on) for n, on in zones]:
            e = (0.5 * (A - B))[on]
            o |= {f"{n}half_split_noise_rms_m_yr": float(np.sqrt(np.nanmean(e ** 2))), f"{n}half_split_noise_nmad_m_yr": nmad(e),
                  f"{n}halves_corr_all": float(np.corrcoef(A[on], B[on])[0, 1])}
        e = (0.5 * (A - B))[m]                                       # with the two outermost rings of cells
        o |= dict(half_split_noise_all_cells_rms_m_yr=float(np.sqrt(np.nanmean(e ** 2))), half_split_noise_all_cells_nmad_m_yr=nmad(e))
        for b in BANDS:
            p, q = (band(v, m, *b, dx)[inner] for v in (A, B))
            o |= {f"halves_corr_{label(*b)}": float(np.corrcoef(p, q)[0, 1]), f"half_split_noise_{label(*b)}_m_yr": float(np.sqrt(np.mean((p - q) ** 2)) / 2)}
            for d in NEAR:                                           # the few steep kilometres at the grounded ice carry most of the variance
                w = (gl > d)[inner]
                o |= {f"beyond_{d}km_of_grounded_ice_halves_corr_{label(*b)}": float(np.corrcoef(p[w], q[w])[0, 1]),
                      f"beyond_{d}km_of_grounded_ice_half_split_noise_{label(*b)}_m_yr": float(np.sqrt(np.mean((p[w] - q[w]) ** 2)) / 2)}
        for w in (0, 2, 4):                                          # share of the shelf above twice the local noise: raw cells, and means over w km
            g = (lambda v: v) if not w else (lambda v: smooth(v, m, 0.187 * w * 1e3 / dx))
            nz = np.sqrt(smooth((g(A) - g(B)) ** 2, m, 3e3 / dx)) / 2
            o[f"area_above_2_noise_{f'{w}km_mean' if w else 'raw_cells'}_fraction"] = float(np.mean(np.abs(g(f))[far] > 2 * nz[far]))
    return o


def compare(name, spec, R, gl):
    """Another map on the cells of the runs; patterns only beyond the first kilometres from the grounded ice."""
    first = next(iter(R.values()))
    m, dx = first["mask"], abs(float(first["x"][1] - first["x"][0]))
    path, var, *sc = spec.split(":")
    with xr.open_dataset(path) as d:
        v = d[var].squeeze().interp(x=xr.DataArray(first["x"], dims="x"), y=xr.DataArray(first["y"], dims="y"), method="nearest").transpose("y", "x").values
    v = v * (float(sc[0]) if sc else 1.0)
    on = m & np.isfinite(v)
    o = dict(file=path, covered_fraction=float(on.sum() / m.sum()), flux_gt_yr=float(v[on].sum() * dx ** 2 * RHO_I / 1e12), mean_m_yr=float(v[on].mean()))
    o |= {f"p{q:02d}_m_yr": float(np.percentile(v[on], q)) for q in (5, 25, 50, 75, 95)} | dict(accretion_fraction_over_0_m_yr=float(np.mean(v[on] > 0)))
    far = on & (gl > NEAR[0])
    o |= {f"beyond_{NEAR[0]}km_of_grounded_ice_flux_gt_yr": float(v[far].sum() * dx ** 2 * RHO_I / 1e12), f"beyond_{NEAR[0]}km_of_grounded_ice_mean_m_yr": float(v[far].mean())}
    for k, r in R.items():
        f, vv = r["melt"], np.where(far, v, np.nan)
        o |= {f"{k}_minus_this_mean_m_yr": float(np.mean(f[on] - v[on])), f"{k}_flux_on_these_cells_gt_yr": float(f[on].sum() * dx ** 2 * RHO_I / 1e12),
              f"beyond_{NEAR[0]}km_of_grounded_ice_{k}_minus_this_mean_m_yr": float(np.mean(f[far] - v[far]))}
        for w in (4, 16):
            p, q = (smooth(z, far, 0.187 * w * 1e3 / dx)[far] for z in (f, vv))
            o |= {f"{k}_corr_beyond_{w}km": float(np.corrcoef(p, q)[0, 1]), f"{k}_rms_difference_beyond_{w}km_m_yr": float(np.sqrt(np.mean((p - q) ** 2)))}
    return o


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--runs", nargs="+", required=True, help="labels after <shelf>_full_sequential_<res>m")
    ap.add_argument("--titles", nargs="*", default=[])
    ap.add_argument("--res", type=int, default=500)
    ap.add_argument("--graph", required=True, help="epoch-graph folder (for the instruments' names)")
    ap.add_argument("--halves", default="", help="other halves than <run>_A and _B: with 'img', <run>_img_A and _img_B (shelves.image_halves)")
    ap.add_argument("--reference", nargs="*", default=[])
    ap.add_argument("--name", default="runs")
    ap.add_argument("--values", type=Path, default=None, help="flat table of all forms: this call's entries are added to it or replaced")
    a = ap.parse_args()
    P = config.paths(a.shelf, a.root)
    nodes = pd.read_parquet(Path(a.graph) / "nodes.parquet")
    base, R = f"{P.shelf.name}_full_sequential_{a.res}m", {}
    h = f"_{a.halves}" if a.halves else ""
    for i, lab in enumerate(a.runs):
        r = load(base + lab)
        if r is None:
            print("no run", base + lab)
            continue
        R[a.titles[i] if i < len(a.titles) else lab.strip("_")] = dict(r, A=load(f"{base}{lab}{h}_A"), B=load(f"{base}{lab}{h}_B"))
    if not R:
        return 1
    first = next(iter(R.values()))
    gl = grounding_distance(first["x"], first["y"])
    S = {k: score(r, gl) | heldout(r, nodes) for k, r in R.items()}
    show(S)
    if a.reference:
        S["other_maps"] = {}
        for ref in a.reference:
            name, spec = ref.split("=", 1)
            o = S["other_maps"][name] = compare(name, spec, R, gl)
            print(f"{name}: covers {o['covered_fraction']:.0%}, {o['flux_gt_yr']:+.2f} Gt/yr ({o[f'beyond_{NEAR[0]}km_of_grounded_ice_flux_gt_yr']:+.2f} beyond {NEAR[0]} km), mean {o['mean_m_yr']:+.2f}, median {o['p50_m_yr']:+.2f} m/yr, freezes on {o['accretion_fraction_over_0_m_yr']:.0%}")
            for k in R:
                print(f"    {k}: minus this {o[f'{k}_minus_this_mean_m_yr']:+.2f} m/yr, corr beyond 4/16 km {o[f'{k}_corr_beyond_4km']:+.2f}/{o[f'{k}_corr_beyond_16km']:+.2f}, "
                      f"rms difference {o[f'{k}_rms_difference_beyond_4km_m_yr']:.2f}/{o[f'{k}_rms_difference_beyond_16km_m_yr']:.2f} m/yr")
    P.results.mkdir(exist_ok=True)
    out = P.results / f"{P.shelf.name}_melt_scores_{a.name}.json"
    out.write_text(json.dumps(S, indent=1))
    print("wrote", out)
    if a.values:
        old = json.loads(a.values.read_text()) if a.values.exists() else {}
        old.setdefault("other_maps", {}).update(S.pop("other_maps", {}))
        old.update(S)
        a.values.write_text(json.dumps(old, indent=1, default=float))
        print("wrote", a.values)
    return 0


def show(S):
    runs = list(S)
    keys = [k for k in dict.fromkeys(k for r in runs for k in S[r]) if k != "run"]
    print(f"{'':72s}" + "".join(f"{r:>16}" for r in runs))
    for k in keys:
        print(f"{k:72s}" + "".join(f"{'-' if S[r].get(k) is None else format(S[r][k], ',.0f' if k.endswith(('km2', 'heights', 'passes')) else '.3f'):>16}" for r in runs))


if __name__ == "__main__":
    sys.exit(main())
