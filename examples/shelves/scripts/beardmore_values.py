"""All numbers of the Beardmore melt in one file, one table per form, units in the key names (negative = melt)::

    PYTHONPATH=. $PY -W ignore shelves/scripts/beardmore_values.py          # from examples/, after beardmore_forms.sh

Writes ``shelves/beardmore_shelf/results/beardmore_values_g3.json``. ``floating``, ``corrected_in_the_solve``, ``layer``: the primary set, exact EGM2008 geoid, a firn that follows
IMAU-FDM v1.2A in time and is taken out of every height BEFORE the strips are levelled, CryoSat-2 with its product's own tide and barometer. ``firn_versions``: totals of the same forms
with a firn fixed at its mean of 2009-2023 and with GEMB v1.5 in time; ``firn_shift``: what that changes; ``levels``: the epoch graphs before and after. ``beardmore_values_g2.json``
(this script until 24 Dec, 03:20) is superseded: tide and barometer had been taken out of CryoSat-2 twice, and the firn out of the strips after they were levelled.
``sensitivity`` and ``floating_halves_without_common_images`` come from earlier runs on that old graph, with a fixed firn and the first version of the geoid correction (label c2), which
left thin lines (``geoid_correction_leftover``); their differences are taken between runs of that same version.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import binary_erosion

import stereo_melt.envsetup  # noqa: F401
from shelves import config
from shelves.firn_changes import model as firn_model
from shelves.graph_gates import firn_gate, tide_gate
from shelves.scripts.firn_on_grounded_ice import slopes
from shelves.score_melt import BANDS, NEAR, band, compare, grounding_distance, heldout, label, load, nmad, score

P = config.paths("beardmore_shelf")
GRAPH = "beardmore_shelf_epoch_graph_250m_rec_"
TWICE = "alt_is2ground_ctempo_glas_atm_hat1y_c2_v100_replane_loose10m0.0005_cut_ctempo0.4m_blind_atm"           # until g2: tide and barometer taken out of CryoSat-2 a second time
TAG = "alt_is2ground_ctempo_glas_atm_hat1y_c2_v100_replane_loose10m0.0005_cut_ctempo0.15m_blind_atm_owntide"
GRAPH0 = f"{GRAPH}{TAG}_egm2_imau"                                                        # heights as they come, no firn taken out, levels solved with them
PACKAGE = Path(f"/wd2/projects/graph_melt/data/beardmore_shelf_full_rec_graph_{TAG}_vg500_v2000_egm2_imau.npz")
TIDE = "/wd2/projects/graph_melt/data/external/beardmore_shelf_tide_layer_cats2008_rec.npz"
RUN, RUNS = "beardmore_shelf_full_sequential_500m", Path("/wd2/projects/graph_melt/outputs")
KIND = {"floating": "_floating", "corrected_in_the_solve": "_budget", "layer": "_layer"}
FORMS = {k: v + "_g3_dfirn_imau" for k, v in KIND.items()}                                # the primary set, full + halves
FIRN = {"fixed": {k: v + "_g3" for k, v in KIND.items()}, "imau_in_time": FORMS, "gemb_in_time": {k: v + "_g3_dfirn_gemb" for k, v in KIND.items()}}
SUPERSEDED = {k: v + "_g2_dfirn_imau" for k, v in KIND.items()}
FIRST = {k: v + "_c2" for k, v in KIND.items()}                                           # fixed firn, first version of the geoid correction
OTHER = {"floating_prior_5_m_yr_everywhere": ("_float_u5", "floating"), "layer_prior_5_m_yr_everywhere": ("_layer_u5", "floating_prior_5_m_yr_everywhere"),
         "layer_viscosity_x0.5": ("_layer_c2_eta0.5", "layer"), "layer_viscosity_x2": ("_layer_c2_eta2", "layer"),
         "floating_prior_5_m_yr_whole_metre_geoid_bedmachine_firn": ("_floating", "floating_prior_5_m_yr_everywhere")}      # run, and the run it is compared with
D, OLD = "../data", "beardmore_shelf/processed/beardmore_shelf"
MAPS = {"Adusumilli2020_2010_2018": f"{D}/Adusumilli2020/Adusumilli_2020_iceshelf_melt_rates_2010-2018_v0.20230504.nc:meltRate:-1.0893",
        "Paolo2023_1992_2017": f"{D}/Paolo2024/Paolo_2023_iceshelf_melt_rates_1992-2017_v1.0.20240220.nc:meltRate:-1.0893",
        "old_driver_path_2019_2024": f"{OLD}_melt_path_125m_fullrecscr_2019-01-01_2024-01-10.nc:melt_rate_lagrangian",
        "old_driver_budget_inverse_2009_2024": f"{OLD}_lininv_budget_125m_fullrec_path_2009-01-01_2024-01-10.nc:melt_rate"}


JUMP = 2016 + 14 / 366                                                     # 15 January 2016: surface melt on the Ross Ice Shelf, CryoSat-2's heights jump
MOUTH = (76.0, 106.0, -716.0, -680.0)                                      # km, the ice in front of Beardmore Glacier


def zones(maps, r0, gl):
    """Mean of every map over the glacier's mouth and over the rest, both beyond 2 km from the grounded ice, on the cells that all maps have."""
    x, y = np.meshgrid(r0["x"] / 1e3, r0["y"] / 1e3)
    box = (x > MOUTH[0]) & (x < MOUTH[1]) & (y > MOUTH[2]) & (y < MOUTH[3])
    on = r0["mask"] & (gl > NEAR[0]) & np.all([np.isfinite(v) for v in maps.values()], axis=0)
    out = dict(mouth_box_km=MOUTH, note="cells beyond 2 km from the grounded ice that every map covers")
    for n, k in (("mouth", on & box), ("rest", on & ~box)):
        out[f"{n}_area_km2"] = float(k.sum() * 0.25)
        for q, v in maps.items():
            out |= {f"{n}_{q}_mean_m_yr": float(v[k].mean()), f"{n}_{q}_median_m_yr": float(np.median(v[k])), f"{n}_{q}_flux_gt_yr": float(v[k].sum() * 0.25e6 * 918 / 1e12)}
    return out


def published(spec, r0):
    path, var, scale = spec.split(":")
    with xr.open_dataset(path) as d:
        return d[var].squeeze().interp(x=xr.DataArray(r0["x"], dims="x"), y=xr.DataArray(r0["y"], dims="y"), method="nearest").transpose("y", "x").values * float(scale)


def firn_trends(r0):
    """What a fixed firn field leaves in the melt if a firn model's changes are real: -(air trend) * rho_w / (rho_w - rho_i), mean over the sector. Models: IMAU-FDM v1.2A, GEMB v1.5."""
    Y, X = np.nonzero(r0["mask"][::4, ::4])
    X, Y = r0["x"][::4][X], r0["y"][::4][Y]
    ratio, area, out = 1028 / (1028 - 918), r0["mask"].sum() * 0.25e6, {}
    for name in ("imau", "gemb"):
        px, py, t, v = firn_model(name, np.sort(r0["x"]), np.sort(r0["y"]))
        for tag, a, b in (("2009_2023", 2009, 2024), ("oct2012_2023", 2012.8, 2024), ("2009_2018", 2009, 2019)):
            k = (t >= a) & (t < b)
            s = np.polyfit(t[k] - t[k].mean(), v[k], 1)[0]
            m = RBFInterpolator(np.c_[px, py] / 1e4, s, kernel="thin_plate_spline", neighbors=40)(np.c_[X, Y] / 1e4).mean()
            out |= {f"{name}_{tag}_air_trend_m_yr": float(m), f"{name}_{tag}_as_melt_m_yr": float(-m * ratio), f"{name}_{tag}_as_flux_gt_yr": float(-m * ratio * area * 918 / 1e12)}
    return out


def decimal_year(nodes):
    return (nodes.time.dt.year + (nodes.time.dt.dayofyear - 1) / 365.25).to_numpy()


def shelf_rows(nodes, source, floating=True):
    """Heights of one source on the floating (or grounded) ice from the graph: node, flat pixel index, height minus reference surface, and the air firn_changes.py took from each for both models."""
    g, k = P.processed / GRAPH0, np.load(PACKAGE)
    r0, r1, c0, c1 = k["window"]
    pix, o = np.load(g / "pixels.npz"), np.load(g / "observations.npz")
    nx, fl = pix["x"].size, np.zeros((pix["y"].size, pix["x"].size), bool)
    fl[r0:r1, c0:c1] = k["domain"]
    on = (fl.ravel()[pix["flat_index"]][o["pixel"]] == floating) & (nodes["source"].to_numpy()[o["node"]] == source)
    v = o["value"][on].astype(float)
    return o["node"][on], pix["flat_index"][o["pixel"][on]], nx, v, {n: v - np.load(g.with_name(f"{g.name}_dfirn_{n}") / "observations.npz")["value"][on] for n in ("imau", "gemb")}


def firn_as_strips_sample(nodes, ratio, area):
    """Trend of the models' air at the strips' own times and places: a line through every 500 m cell's strips, mean over the cells. It is what a solve with a fixed firn takes for melt."""
    node, flat, nx, _, air = shelf_rows(nodes, "strip")
    _, c = np.unique((flat // nx // 2) * nx + flat % nx // 2, return_inverse=True)
    t, m = decimal_year(nodes)[node], np.bincount(c)
    t = t - (np.bincount(c, t) / m)[c]
    q, out = np.bincount(c, t ** 2), {}
    ok = (m >= 20) & (q > 0)
    lev, y = np.where(ok, 1 / np.maximum(q, 1e-30), 0)[c] * t ** 2 / ok.sum(), np.floor(decimal_year(nodes)[node])
    for lab, lo, hi in (("2009_2011", 2009, 2011), ("2012", 2012, 2012), ("2013", 2013, 2013), ("2014_2021", 2014, 2021), ("2022_2023", 2022, 2024), ("2021_2023", 2021, 2024)):
        k = (y >= lo) & (y <= hi)
        out |= {f"strip_heights_from_{lab}_share": float(k.mean()), f"leverage_on_a_trend_from_{lab}_share": float(lev[k].sum())}
    for n, a in air.items():
        s = float((np.bincount(c, t * a)[(m >= 20) & (q > 0)] / q[(m >= 20) & (q > 0)]).mean())
        out |= {f"{n}_as_strips_sample_it_air_trend_m_yr": s, f"{n}_as_strips_sample_it_as_melt_m_yr": -s * ratio, f"{n}_as_strips_sample_it_as_flux_gt_yr": -s * ratio * area * 918 / 1e12}
    return out


def cryosat2_alone(nodes, ratio, area, steady, block=8, draws=200):
    """What the held-out CryoSat-2 says by itself, without any solve: height = level of its 2 km block + one trend and one yearly cycle for all blocks (+ slope x a model's air).
    Every pass of 50 heights or more counts once; sd from redrawn quarters of years. Trend: of the surface as it is and after a model's air is taken out. Slope: 1 = the model's
    changes are in the heights in full. ``step_free``: the same with a step on 15 January 2016 left free (the surface melt of that month changed what the radar returns from on the
    Ross Ice Shelf, Adusumilli et al. 2020). The trend does not survive it, the slope does. The joint graph levels the strips with these heights: no independent check of the net."""
    node, flat, nx, v, air = shelf_rows(nodes, "ctempo")
    _, b = np.unique((flat // nx // block) * nx + flat % nx // block, return_inverse=True)
    lev = np.zeros(node.max() + 1)
    for _ in range(12):                                                                 # medians by block and by pass in turn
        c = pd.Series(v - lev[node]).groupby(b).median().to_numpy()
        q = pd.Series(v - c[b]).groupby(node).median()
        lev[q.index] = q.to_numpy()
    e, n = v - c[b] - lev[node], np.bincount(node)
    k = (np.abs(e) < 3 * nmad(e)) & (n[node] >= 50)
    ids = np.unique(node[k])
    k &= np.isin(node, ids[np.abs(lev[ids] - np.median(lev[ids])) < 4 * nmad(lev[ids])])
    d = pd.DataFrame(dict(node=node[k], b=b[k], v=v[k], one=1 / np.bincount(node[k])[node[k]]) | {n: a[k] for n, a in air.items()})
    g = d.groupby(["node", "b"])
    d = g.mean().join(g.size().rename("m")).reset_index()                                # one row per pass and block
    t, bl, w = decimal_year(nodes)[d.node], d.b.to_numpy(), (d.one * d.m).to_numpy()
    uq, qi = np.unique(np.floor(t * 4), return_inverse=True)
    rng = np.random.default_rng(0)
    pick = [np.bincount(rng.integers(0, uq.size, uq.size), minlength=uq.size)[qi] for _ in range(draws)]
    after = (t > JUMP).astype(float)

    def fit(y, *extra):
        def one(w):
            s = np.maximum(np.bincount(bl, w), 1e-30)
            free = lambda c: c - (np.bincount(bl, w * c) / s)[bl]  # noqa: E731
            x = np.stack([free(c) for c in (t - 2017, np.cos(2 * np.pi * t), np.sin(2 * np.pi * t), *extra)], 1)
            return np.linalg.solve(x.T @ (x * w[:, None]), x.T @ (w * free(y)))
        return one(w), np.std([one(w * j) for j in pick], 0)

    out = dict(cryosat2_passes_in_trend=int(np.unique(d.node).size), cryosat2_pass_levels_nmad_m=nmad(lev[ids]))
    for n in ("", "imau", "gemb"):
        y = d.v.to_numpy() - (d[n].to_numpy() if n else 0)
        c, s = fit(y)
        tag = "cryosat2_surface_trend" + (f"_minus_{n}_air" if n else "")
        out |= {f"{tag}_m_yr": float(c[0]), f"{tag}_sd_m_yr": float(s[0]), f"{tag}_as_thickness_m_yr": float(c[0] * ratio), f"{tag}_as_thickness_sd_m_yr": float(s[0] * ratio),
                f"{tag}_as_mean_melt_m_yr": float(c[0] * ratio + steady), f"{tag}_as_net_melt_gt_yr": float((c[0] * ratio + steady) * area * 918 / 1e12)}
        c, s = fit(y, after)
        out |= {f"{tag}_step_free_m_yr": float(c[0]), f"{tag}_step_free_sd_m_yr": float(s[0]), f"{tag}_step_free_as_net_melt_gt_yr": float((c[0] * ratio + steady) * area * 918 / 1e12),
                f"{tag}_step_jan_2016_m": float(c[3]), f"{tag}_step_jan_2016_sd_m": float(s[3])}
        if n:
            c, s = fit(d.v.to_numpy(), d[n].to_numpy())
            out |= {f"{n}_changes_seen_by_cryosat2_slope_1_all_0_none": float(c[3]), f"{n}_changes_seen_by_cryosat2_slope_sd": float(s[3])}
            c, s = fit(d.v.to_numpy(), d[n].to_numpy(), after)
            out |= {f"{n}_changes_seen_by_cryosat2_slope_step_free": float(c[3]), f"{n}_changes_seen_by_cryosat2_slope_step_free_sd": float(s[3])}
    return out


def firn_in_time(r0, nodes):
    k = np.load(PACKAGE)
    ratio, area = float(k["rho_w"] / (k["rho_w"] - k["rho_i"])), r0["mask"].sum() * 0.25e6
    h, dx = np.nanmedian(k["H_obs"], 0), float(k["x"][1] - k["x"][0])                     # north-up grid
    h = np.where(k["domain"].astype(bool), h, np.nan)
    budget = np.gradient(k["vx"][0] * h, dx, axis=1) - np.gradient(k["vy"][0] * h, dx, axis=0) - k["a_dot"]
    steady = float(np.nanmean(budget))
    return dict(mean_melt_of_a_shelf_in_balance_m_yr=steady, thickness_per_surface=ratio, shelf_area_km2=float(area / 1e6)) | firn_as_strips_sample(nodes, ratio, area) | cryosat2_alone(nodes, ratio, area, steady) | slopes(lambda s: shelf_rows(nodes, s, floating=False), decimal_year(nodes))


def levels(ratio, area):
    """The epoch graphs next to each other: CryoSat-2 with tide and barometer taken out twice (g2) or once, the firn's change (IMAU-FDM) taken out of the heights after the levels were
    solved (g2) or before. For each: CryoSat-2's shared biases (over the shelf, on grounded ice), the withheld ATM flight of Nov 2013 minus the graph's surface, ICESat-1's offsets (2009;
    in every graph with a prior of 0 +- 0.2 m), and the strips on the floating ice after their datums and after the air: mean level by year against g2, and the mean over the 500 m cells of
    a line through each cell's strips, also as melt and as Gt/yr. A melt solve with a firn in time reads nothing else from the graph."""
    k = np.load(PACKAGE)
    r0, r1, c0, c1 = k["window"]
    solves = {"tide_twice_firn_after": (TWICE, "", "_egm2_imau_dfirn_imau"), "tide_twice_firn_first": (TWICE, "_egm2_imau_dfirn_imau_first", None), "tide_once_firn_after": (TAG, "", "_dfirn_imau"),
              "tide_once_firn_first": (TAG, "_dfirn_imau_first", None), "tide_once_gemb_first": (TAG, "_dfirn_gemb_first", None), "tide_once_firn_first_cryosat2_split_in_2016": (TAG, "_dfirn_imau_first_cs2split", None)}
    reference = lambda tag: np.load(P.processed / f"{GRAPH}{tag}" / "pixels.npz")["z_ref"]  # noqa: E731  (heights are stored without it; every graph makes its own from all sources)
    out, base = {}, None
    for name, (tag, solve, air) in solves.items():
        g = P.processed / f"{GRAPH}{tag}{solve}"
        if not (g / "solution_nodes.parquet").exists():
            continue
        n, o, pix = pd.read_parquet(g / "solution_nodes.parquet"), np.load(g / "observations.npz"), np.load(g / "pixels.npz")
        src, nx, fl, t = n["source"].to_numpy(), pix["x"].size, np.zeros((pix["y"].size, pix["x"].size), bool), decimal_year(n)
        fl[r0:r1, c0:c1] = k["domain"]
        afloat = fl.ravel()[pix["flat_index"]]
        d = {f"cryosat2_bias_{'grounded' if 'ground' in q else 'shelf'}{'_from_2016' if '_from_' in q else ''}_m": float(b) for q, b in pd.read_parquet(g / "solution_groups.parquet").set_index("name")["bias"].items()}
        m = src[o["node"]] == "atm"
        j = o["pixel"][m]
        with xr.open_dataset(g / "solution_pixels.nc") as ds:
            c = np.stack([ds[f"knot_{i}"].values.ravel()[pix["flat_index"][j]] for i in range(pix["basis"].shape[1])], 1)
        e = o["value"][m] + pix["z_ref"][j] - (pix["basis"][o["node"][m]] * c).sum(1)
        for ice, on in (("floating", afloat[j]), ("grounded", ~afloat[j])):
            d |= {f"atm_minus_surface_{ice}_median_m": float(np.median(e[on])), f"atm_minus_surface_{ice}_nmad_m": nmad(e[on]), f"atm_{ice}_heights": int(on.sum())}
        z = n["dz"].to_numpy()[src == "glas"]
        d |= dict(icesat1_offsets_median_m=float(np.median(z)), icesat1_offsets_mean_m=float(z.mean()), icesat1_offsets_mean_sd_m=float(z.std() / np.sqrt(z.size)),
                  cryosat2_pass_offsets_nmad_m=nmad(n["dz"].to_numpy()[src == "ctempo"]))
        q = np.flatnonzero(afloat[o["pixel"]] & (src[o["node"]] == "strip"))
        i, flat = o["node"][q], pix["flat_index"][o["pixel"][q]]
        v = o["value"] if air is None else np.load(P.processed / f"{GRAPH}{tag}{air}" / "observations.npz")["value"]
        v = v[q] + (reference(tag) - reference(TWICE))[o["pixel"][q]] - sum(n[a].to_numpy()[i] * f for a, f in (("dz", 1.0), ("group_bias", 1.0), ("dx", o["x_centred"][q]), ("dy", o["y_centred"][q])))
        y, c = np.floor(t[i]), np.unique((flat // nx // 2) * nx + flat % nx // 2, return_inverse=True)[1]
        w = np.bincount(c)
        u = t[i] - (np.bincount(c, t[i]) / w)[c]
        uu = np.bincount(c, u * u)
        ok = (w >= 20) & (uu > 0)
        rate = float((np.bincount(c, u * v)[ok] / uu[ok]).mean())
        d |= dict(strips_trend_cm_yr=100 * rate, strips_trend_as_melt_m_yr=rate * ratio, strips_trend_as_flux_gt_yr=rate * ratio * area * 918 / 1e12)
        key = pd.MultiIndex.from_arrays([n["dem_id"].to_numpy(str)[i], flat])
        if base is None:
            base = key, v
        if not key.equals(base[0]):
            raise ValueError(f"{name}: other strip heights than {next(iter(out))}")
        d |= {f"strips_{int(a)}_minus_g2_m": float((v - base[1])[y == a].mean()) for a in np.unique(y)}
        out[name] = d
    if {"tide_twice_firn_after", "tide_once_firn_first"} <= set(out):
        f = lambda a, b: out[a]["strips_trend_as_flux_gt_yr"] - out[b]["strips_trend_as_flux_gt_yr"]  # noqa: E731
        out["change_of_the_net_expected_from_the_strips_trend_gt_yr"] = dict(both=f("tide_once_firn_first", "tide_twice_firn_after")) | {
            a: f(b, c) for a, b, c in (("tide_alone_firn_after", "tide_once_firn_after", "tide_twice_firn_after"), ("order_alone_tide_twice", "tide_twice_firn_first", "tide_twice_firn_after"),
                                       ("order_alone_tide_once", "tide_once_firn_first", "tide_once_firn_after"), ("tide_alone_firn_first", "tide_once_firn_first", "tide_twice_firn_first")) if b in out and c in out}
    return out


GATED = {"firn_fixed": f"{TAG}_egm2_imau", "imau_first": f"{TAG}_egm2_imau_dfirn_imau_first", "gemb_first": f"{TAG}_egm2_imau_dfirn_gemb_first", "superseded_g2_graph": f"{TWICE}_egm2_imau"}


def gate(solve):
    """graph_gates.py on a graph that feeds the runs. Tide: slope of the offsets of the passes / strips over the floating ice on our tide + barometer, 0 = handled right, -1 = taken out twice.
    Firn: slope of the levelled strips on the modelled air; the graph with the firn left in should show it, one whose heights had it taken out first should show none."""
    g, rng = P.processed / f"{GRAPH}{solve}", np.random.default_rng(0)
    if not (g / "solution_nodes.parquet").exists():
        return None
    t, f = tide_gate(g, TIDE, rng), firn_gate(g, P.processed / GRAPH0, PACKAGE, rng)
    return {f"tide_{lab}_{a}": t[s][a] for lab, s in (("cryosat2_passes", "ctempo"), ("strips", "strip")) for a in t[s]} | {f"firn_{s}_air_{a}": b for s, w in f.items() for a, b in w.items()}


def start_of_record(r, r0, nodes, gl, draws=60):
    """Where and when does the surface of a form leave the floating one, and which of the two do the altimeters follow at the start of the record? ICESat-1 is IN the solve,
    CryoSat-2 is held out. Open shelf = beyond 10 km from the grounded ice; every pass free of its median."""
    src, t = nodes["source"].to_numpy(), decimal_year(nodes)
    free = lambda v, n: v - pd.Series(v).groupby(n).transform("median").to_numpy()  # noqa: E731
    dist, rng, out = np.flipud(gl)[np.flipud(r0["mask"])], np.random.default_rng(0), {}
    h, g = (np.load(q["dir"] / "heldout.npz") for q in (r0, r))
    k = (src[h["node"]] == "ctempo") & (dist[h["cell"]] > NEAR[1])
    n, d = h["node"][k], (g["model"] - h["model"])[k]
    e, f, y, d0 = free((h["z"] - h["model"])[k], n), free((h["z"] - g["model"])[k], n), np.floor(t[n]), free(d, n)
    for a, b in ((2010, 2011), (2012, 2012), (2013, 2014), (2015, 2017), (2018, 2023)):
        q = (y >= a) & (y <= b)
        w = q & (np.abs(e) < 3 * nmad(e[q])) & (np.abs(d0) < np.percentile(np.abs(d0[q]), 99))
        ids, i = np.unique(n[w], return_inverse=True)
        xy, xx = np.bincount(i, d0[w] * e[w]), np.bincount(i, d0[w] ** 2)
        pick = [rng.integers(0, ids.size, ids.size) for _ in range(draws)]
        out |= {f"open_shelf_{a}_{b}_{m}": float(v) for m, v in dict(surfaces_differ_nmad_m=nmad(d0[q]), cryosat2_misfit_floating_m=nmad(e[q]), cryosat2_misfit_this_form_m=nmad(f[q]),
                cryosat2_side_taken_0_floating_1_this_form=xy.sum() / xx.sum(), cryosat2_side_taken_sd=np.std([xy[j].sum() / xx[j].sum() for j in pick])).items()}
    files = [q["dir"] / "altimeters_in_solve.npz" for q in (r0, r)]
    if not all(q.exists() for q in files):
        return out
    a, b = (np.load(q) for q in files)
    m = (a["source"] == "glas") & (a["robust"] > 0) & (b["robust"] > 0)
    cell, when, ra, rb = a["cell"][m], a["t"][m], a["resid_m"][m], b["resid_m"][m]        # residual = model minus height
    _, n = np.unique(when, return_inverse=True)
    for z, q in (("open_shelf", dist[cell] > NEAR[1]), ("2_10km", (dist[cell] > NEAR[0]) & (dist[cell] <= NEAR[1])), ("all", dist[cell] > -1)):
        out |= {f"icesat1_{z}_heights": int(q.sum()), f"icesat1_{z}_misfit_floating_m": nmad(ra[q]), f"icesat1_{z}_misfit_this_form_m": nmad(rb[q]), f"icesat1_{z}_surfaces_differ_nmad_m": nmad((rb - ra)[q])}
    # Two passes over one 500 m cell: what a form leaves over on both. By how far apart they run in the cell: relief of the cell itself would come back at any distance,
    # the height of the spot under the laser only where the second pass hits the same spot. And between neighbouring cells.
    where = laser_pixels(r0, nodes, a)[:, m]
    x = pd.DataFrame(dict(cell=cell, n=n, x=where[0], y=where[1], a=np.clip(free(ra, n), -1, 1), b=np.clip(free(rb, n), -1, 1)))[dist[cell] > NEAR[0]].groupby(["cell", "n"]).agg(
        dict(x="mean", y="mean", a="median", b="median")).reset_index()
    z = x.merge(x, on="cell", suffixes=("", "2"))
    z = z[z.n < z.n2]
    away, ids = np.hypot(z.x - z.x2, z.y - z.y2), (z.n * 10000 + z.n2).to_numpy()
    for lab, q in (("same_250m_pixels", away == 0), ("up_to_150m_apart", (away > 0) & (away <= 150)), ("150_to_260m_apart", (away > 150) & (away <= 260))):
        _, i = np.unique(ids[q], return_inverse=True)
        out[f"icesat1_two_passes_{lab}_cells"] = int(q.sum())
        for u, f in (("a", "floating"), ("b", "this_form")):
            v, w = z[u][q].to_numpy(), z[u + "2"][q].to_numpy()
            S = np.stack([np.bincount(i, v * w), np.bincount(i, (v ** 2 + w ** 2) / 2)])
            c = lambda S: S[0].sum() / S[1].sum()  # noqa: E731
            out |= {f"icesat1_two_passes_{lab}_residual_corr_{f}": float(c(S)), f"icesat1_two_passes_{lab}_residual_corr_{f}_sd": float(np.std([c(S[:, rng.integers(0, S.shape[1], S.shape[1])]) for _ in range(500)]))}
    row, col = np.nonzero(np.flipud(r0["mask"]))
    q = x[["n", "a", "b"]].to_numpy().T
    away = np.hypot(np.subtract.outer(row[x.cell], row[x.cell]), np.subtract.outer(col[x.cell], col[x.cell])) * 0.5
    for lab, lo, hi in (("same_cell", 0, 0.1), ("next_cells", 0.4, 1.3)):
        i, j = np.nonzero((np.subtract.outer(q[0], q[0]) != 0) & (away >= lo) & (away < hi))
        out |= {f"icesat1_residual_covariance_between_passes_{lab}_{f}_m2": float(np.mean(v[i] * v[j])) for f, v in (("floating", q[1]), ("this_form", q[2]))}
    return out


def laser_pixels(r0, nodes, a):
    """x, y (m) of the graph pixel of every ICESat-1 height in ``altimeters_in_solve.npz``, in its order."""
    k, o, pix = np.load(PACKAGE), np.load(P.processed / GRAPH0 / "observations.npz"), np.load(P.processed / GRAPH0 / "pixels.npz")
    w, nx = k["window"], pix["x"].size
    flat = pix["flat_index"][o["pixel"][nodes["source"].to_numpy()[o["node"]] == "glas"]]
    m = np.flipud(r0["mask"])
    row, col = flat // nx - w[0], flat % nx - w[2]
    ok = (row >= 0) & (row < 2 * m.shape[0]) & (col >= 0) & (col < 2 * m.shape[1])
    number = np.full(m.shape, -1)
    number[m] = np.arange(m.sum())
    c = number[m.shape[0] - 1 - row[ok] // 2, col[ok] // 2]
    xy = np.stack([pix["x"][flat % nx], pix["y"][flat // nx]])[:, ok][:, c >= 0]
    if not np.array_equal(c[c >= 0], a["cell"][a["source"] == "glas"]):
        raise ValueError("the ICESat-1 heights of the run are not those of the graph")
    out = np.full((2, a["cell"].size), np.nan)
    out[:, a["source"] == "glas"] = xy
    return out


def layer_numerics():
    """Lead-in and time step of the layer form, tried on 25 x 25 km in front of the glacier."""
    m = {k: np.load(RUNS / f"{RUN}_croptest_layer_{k}" / "result.npz")["melt"] for k in ("l30_dt1", "l80_dt1", "l50_dt1", "l50_dt0.5")}
    d = {"lead_in_30_minus_80_yr": m["l30_dt1"] - m["l80_dt1"], "time_step_0.5_minus_1_yr": m["l50_dt0.5"] - m["l50_dt1"]}
    return {"cutout_melt_rms_m_yr": float(np.sqrt(np.nanmean(m["l50_dt1"] ** 2)))} | {
        f"{k}_{n}_m_yr": float(f(v[np.isfinite(v)])) for k, v in d.items() for n, f in (("rms", lambda q: np.sqrt(np.mean(q ** 2))), ("nmad", nmad))}


def settings(nodes):
    k = np.load(PACKAGE)
    d = k["domain"].astype(bool)
    r0, r1, c0, c1 = k["window"]
    eta = np.load(P.processed / "beardmore_shelf_eta_field_250m_glen_m20_s3km.npz")["eta_pas"][r0:r1, c0:c1]
    o = np.load(P.processed / GRAPH0 / "observations.npz")
    pix = np.load(P.processed / GRAPH0 / "pixels.npz")
    fl = np.zeros((pix["y"].size, pix["x"].size), bool)
    fl[r0:r1, c0:c1] = d
    on = np.bincount(o["node"][fl.ravel()[pix["flat_index"]][o["pixel"]]], minlength=len(nodes))
    src = nodes["source"].to_numpy()
    q = lambda v: [float(p) for p in np.nanpercentile(v[d], (5, 50, 95))]  # noqa: E731
    out = dict(sign="negative = melt, m/yr of ice (918 kg/m3)", grid_m=500, window="2009-01 to 2023-12", knots="every 2 yr, 2008-2024",
               melt_prior="sd = 2 x the local melt level of the first floating run (|melt| over one ice thickness, averaged over four), 2000 m along and 250 m across the flow; the same for every form and half",
               transport_misfit_m_yr=1.0, geoid="EGM2008", firn="IMAU-FDM v1.2A, following it in time (fixed part: its mean of 2009-2023); the change is taken out of every height before the graph levels the strips, and in the same way out of the held-out CryoSat-2 and ATM heights",
               cryosat2="CryoTEMPO points with the product's own tide and barometer, not corrected again", velocity="MEaSUREs phase map, gaps filled, 2 km Gaussian",
               travelling_melt="off", thickness_p05_p50_p95_m=q(np.nanmedian(k["H_obs"], 0)), speed_p05_p50_p95_m_yr=q(np.hypot(k["vx"][0], k["vy"][0])),
               surface_balance_p05_p50_p95_m_yr=q(k["a_dot"]), firn_air_p05_p50_p95_m=q(k["firn"]), viscosity_p05_p50_p95_pa_s=q(eta))
    bias = pd.read_parquet(P.processed / GRAPH0 / "groups.parquet").set_index("name")["sigma"]
    for s, n in (("strip", "strips"), ("glas", "icesat1_passes"), ("is2ground", "icesat2_passes_on_grounded_ice"), ("ctempo", "cryosat2_passes_on_the_shelf"), ("ctempoground", "cryosat2_passes_on_grounded_ice")):
        out[f"graph_prior_sd_of_the_offset_of_{n}_m"] = float(np.median(nodes["ez"].to_numpy()[src == s]))
    out |= {f"graph_prior_sd_of_cryosat2_bias_{'grounded_ice' if 'ground' in n else 'shelf'}_m": float(b) for n, b in bias.items()}
    out["graph_prior_sd_of_a_strips_tilt_m_per_km"] = float(1e3 * np.median(nodes["ex"].to_numpy()[src == "strip"]))
    for s, n in (("strip", "strips"), ("glas", "icesat1_passes"), ("ctempo", "cryosat2_passes"), ("atm", "atm_flights")):
        m = (src == s) & (on > 0)
        out |= {f"{n}_on_the_shelf": int(m.sum()), f"{n}_heights_250m": int(on[m].sum()), f"{n}_first": str(nodes.time[m].min())[:10], f"{n}_last": str(nodes.time[m].max())[:10]}
    return out


def difference(r, r0, gl):
    m, far = r["mask"], binary_erosion(r["mask"], iterations=2) & (gl > NEAR[0])
    d = r["melt"] - r0["melt"]
    o = dict(mean_m_yr=float(np.nanmean(d[m])), nmad_m_yr=nmad(d[m]), flux_gt_yr=float(np.nansum(d[m]) * 0.25e6 * 918 / 1e12), beyond_2km_of_grounded_ice_flux_gt_yr=float(np.nansum(d[m & (gl > NEAR[0])]) * 0.25e6 * 918 / 1e12),
             beyond_2km_of_grounded_ice_rms_m_yr=float(np.sqrt(np.mean(d[far] ** 2))), beyond_2km_of_grounded_ice_nmad_m_yr=nmad(d[far]))
    for b in BANDS:
        p, q = (band(v, m, *b, 500.0)[far] for v in (r["melt"], r0["melt"]))
        o |= {f"corr_{label(*b)}": float(np.corrcoef(p, q)[0, 1]), f"rms_ratio_{label(*b)}": float(np.sqrt(np.mean(p ** 2) / np.mean(q ** 2)))}
    return o


def side(r, r0, nodes, gl, draws=300):
    """Where the surface of a form differs from the floating one, which of them do the held-out heights follow? Slope of (height minus floating surface) on (form's minus
    floating surface), every pass free of its median, beyond 2 km from the grounded ice: 0 = the floating surface, 1 = the form's; sd from redrawn passes (ATM: pieces of its one flight)."""
    h, g = (np.load(q["dir"] / "heldout.npz") for q in (r0, r))
    src, dist, t = nodes["source"].to_numpy()[h["node"]], np.flipud(gl)[np.flipud(r0["mask"])][h["cell"]], decimal_year(nodes)[h["node"]]
    free = lambda v, n: v - pd.Series(v).groupby(n).transform("median").to_numpy()  # noqa: E731
    rng, out = np.random.default_rng(0), {}
    near = (dist > NEAR[0]) & (dist <= NEAR[1])
    for s in ("ctempo", "atm"):
        for lab, q in (("", dist > NEAR[0]), ("_2_10km", near), ("_2_10km_from_2015", near & (t >= 2015)), ("_beyond_10km", dist > NEAR[1])):
            k = (src == s) & q
            if k.sum() < 50:
                continue
            n = h["node"][k]
            d, e = free((g["model"] - h["model"])[k], n), free((h["z"] - h["model"])[k], n)
            o = {"heights_compared": int(k.sum()), "misfit_floating_m": nmad(e), "misfit_this_form_m": nmad(e - d)}
            w = (np.abs(e) < 3 * nmad(e)) & (np.abs(d) < np.percentile(np.abs(d), 99))
            d, e, n = d[w], e[w], n[w]
            i = np.arange(d.size) // 70 if s == "atm" else np.unique(n, return_inverse=True)[1]
            S = np.stack([np.bincount(i, d * e), np.bincount(i, d * d)])
            b = [np.divide(*S[:, rng.integers(0, S.shape[1], S.shape[1])].sum(1)) for _ in range(draws)]
            o |= {"side_taken_0_floating_1_this_form": float(np.divide(*S.sum(1))), "side_taken_sd": float(np.std(b)), "surfaces_differ_rms_m": float(np.sqrt(np.mean(d ** 2)))}
            out |= {f"heldout_{s}{lab}_{m}": v for m, v in o.items()}
    return out


REGIONS = {"in_front_of_the_glacier_0_20km": (76, 106, -700, 0), "in_front_of_the_glacier_20_40km": (76, 106, -720, -700), "in_front_of_the_glacier_40_60km": (76, 106, -740, -720),
           "in_front_of_the_glacier_60_80km": (76, 106, -760, -740), "eastern_edge": (120, 999, -999, 0), "western_corner": (0, 70, -715, 0)}      # km


def regions(R, gl):
    """Mean melt of every form by region, and its difference from the floating form in front of the glacier and elsewhere; beyond 2 km from the grounded ice."""
    r0 = R["floating"]
    x, y = np.meshgrid(r0["x"] / 1e3, r0["y"] / 1e3)
    far, out = r0["mask"] & (gl > NEAR[0]), dict(regions_km_x0_x1_y0_y1=REGIONS)
    box = (x > MOUTH[0]) & (x < MOUTH[1]) & (y > MOUTH[2]) & (y < MOUTH[3])
    rest = r0["melt"][far & ~box]
    out |= {f"rest_floating_p{q:02d}_m_yr": float(np.percentile(rest, q)) for q in (5, 95)} | dict(rest_floating_share_that_freezes=float((rest > 0).mean()))
    near = r0["mask"] & (gl <= NEAR[0])
    out |= dict(within_2km_area_km2=float(near.sum() * 0.25), within_2km_floating_rms_m_yr=float(np.sqrt(np.mean(r0["melt"][near] ** 2))))
    for k, r in R.items():
        out |= {f"{n}_{k}_mean_m_yr": float(r["melt"][far & (x > a) & (x < b) & (y > c) & (y <= d)].mean()) for n, (a, b, c, d) in REGIONS.items()}
        if k != "floating":
            d = r["melt"] - r0["melt"]
            out |= {f"{n}_{k}_minus_floating_{m}_m_yr": float(f(d[q])) for n, q in (("mouth", far & box), ("rest", far & ~box)) for m, f in (("rms", lambda v: np.sqrt(np.mean(v ** 2))), ("nmad", nmad))}
    return out


def cells_of_250m(gl, R):
    """The same solves (primary set) on 250 m cells, averaged to the 500 m cells, against the 500 m maps: what of the short waves is made by the grid? Crops ``east`` and ``mouth`` and the
    whole sector ``all`` (``g3cut`` runs of stokes_ensemble/detail/feedback/geoid/bshelf_250.sh, whichever are there); cells beyond 2 km from the grounded ice and from the crop's edge."""
    out = {}
    for crop in ("east", "mouth", "all"):
        for form in ("floating", "layer"):
            f, r5 = load(f"beardmore_shelf_full_sequential_250m_g3cut_{crop}_{form}"), R[form]
            if f is None:
                continue
            at = {}
            for c in ("x", "y"):                                                         # a crop may start on the second half of a 500 m cell
                for skip in (0, 1):
                    q = f[c][skip:]
                    q = q[:q.size // 2 * 2].reshape(-1, 2).mean(1)
                    k = np.abs(r5[c][:, None] - q).argmin(0)
                    if np.abs(r5[c][k] - q).max() < 1:
                        at[c] = skip, q.size, k
            (sx, nx, j), (sy, ny, i) = at["x"], at["y"]
            pair = lambda v: v[sy:sy + 2 * ny, sx:sx + 2 * nx].reshape(ny, 2, nx, 2)  # noqa: E731, B023
            n = pair(f["mask"].astype(float)).sum((1, 3))
            m = (n >= 3) & r5["mask"][np.ix_(i, j)]
            a, b = np.where(m, pair(np.where(f["mask"], f["melt"], 0.0)).sum((1, 3)) / np.maximum(n, 1), 0.0), np.where(m, r5["melt"][np.ix_(i, j)], 0.0)
            on = binary_erosion(m, iterations=4) & (gl[np.ix_(i, j)] > NEAR[0])
            d = dict(area_km2=float(on.sum() * 0.25), mean_250m_m_yr=float(a[on].mean()), mean_500m_m_yr=float(b[on].mean()), corr_all=float(np.corrcoef(a[on], b[on])[0, 1]))
            for w in BANDS[:4]:
                p, q = (band(v, m, *w, 500.0)[on] for v in (a, b))
                d |= {f"{label(*w)}_rms_250m_m_yr": float(np.sqrt(np.mean(p ** 2))), f"{label(*w)}_rms_500m_m_yr": float(np.sqrt(np.mean(q ** 2))), f"{label(*w)}_corr": float(np.corrcoef(p, q)[0, 1])}
            out[f"{crop}_{form}"] = d
    return out


KEEP = ("run", "flux_gt_yr", "mean_m_yr", "p05_m_yr", "p50_m_yr", "p95_m_yr", "accretion_fraction_over_0_m_yr", "within_2km_of_grounded_ice_flux_gt_yr", "beyond_2km_of_grounded_ice_flux_gt_yr",
        "beyond_2km_of_grounded_ice_mean_m_yr", "beyond_2km_of_grounded_ice_rms_m_yr", "strips_nmad_m", "icesat1_nmad_m")


def totals(r, gl, nodes):
    return {n: v for n, v in (score(r, gl) | heldout(r, nodes)).items() if n in KEEP or n.startswith("heldout")}


def main():
    f = P.results / "beardmore_values_g3.json"
    nodes = pd.read_parquet(P.processed / GRAPH0 / "nodes.parquet")
    runs = {k: load(RUN + v) for k, v in FORMS.items()}
    missing = [FORMS[k] for k, v in runs.items() if v is None]
    if missing:
        raise SystemExit(f"not there yet: {missing}")
    R = {k: dict(v, A=load(f"{RUN}{FORMS[k]}_A"), B=load(f"{RUN}{FORMS[k]}_B")) for k, v in runs.items()}
    r0 = R["floating"]
    gl = grounding_distance(r0["x"], r0["y"])
    left = json.loads((P.results / "beardmore_values.json").read_text())["geoid_correction_leftover"]
    left["applies_to"] = "NOT to floating, corrected_in_the_solve, layer, firn_versions; only to the c2 runs (old graph): sensitivity, floating_halves_without_common_images, layer_numerics, and the run whose melt level sets the prior's width"
    V = dict(settings=settings(nodes))
    V |= {k: score(R[k], gl) | heldout(R[k], nodes) for k in FORMS}
    k = np.load(PACKAGE)
    ratio, area = float(k["rho_w"] / (k["rho_w"] - k["rho_i"])), r0["mask"].sum() * 0.25e6
    pool = ProcessPoolExecutor(6)                                                        # the slow parts next to each other
    gates = {n: pool.submit(gate, g) for n, g in GATED.items()}
    change, level = pool.submit(firn_in_time, r0, nodes), pool.submit(levels, ratio, area)
    sides, start = {k: pool.submit(side, R[k], r0, nodes, gl) for k in list(FORMS)[1:]}, pool.submit(start_of_record, R["layer"], r0, nodes, gl)
    V["minus_floating"] = {k: difference(R[k], r0, gl) | f.result() for k, f in sides.items()}

    firn = {n: {k: r for k, r in ((k, load(RUN + lab)) for k, lab in labs.items()) if r} for n, labs in FIRN.items()}
    V["firn_versions"] = {n: {k: totals(r, gl, nodes) for k, r in rs.items()} for n, rs in firn.items()}
    V["firn_shift"] = {f"{a}_minus_{b}": {k: difference(firn[a][k], firn[b][k], gl) for k in firn[a] if k in firn[b]} for a, b in (("imau_in_time", "fixed"), ("gemb_in_time", "fixed"), ("gemb_in_time", "imau_in_time"))}
    V["firn_change"] = firn_trends(r0) | change.result()

    V["levels"] = level.result()
    V["gates"] = {n: f.result() for n, f in gates.items() if f.result()}
    for m in ("imau", "gemb"):                                                           # the net that would be wrong if what is left of the firn were an error of the levels
        if f"{m}_first" in V["gates"]:
            V["gates"][f"{m}_first"]["firn_left_in_the_strips_as_flux_gt_yr"] = V["gates"][f"{m}_first"][f"firn_strip_levelled_heights_{m}_air_slope"] * V["firn_change"][f"{m}_as_strips_sample_it_as_flux_gt_yr"]
    g2 = {k: load(RUN + v) for k, v in SUPERSEDED.items()}
    V["minus_superseded_g2"] = {k: difference(R[k], g2[k], gl) for k in FORMS if g2[k]}

    V["other_maps"] = {k: compare(k, s, R, gl) for k, s in MAPS.items()}
    V["glacier_mouth_and_rest"] = zones({n: R[n]["melt"] for n in FORMS} | {f"{k}_firn_{n}": r["melt"] for n, rs in firn.items() if n != "imau_in_time" for k, r in rs.items()}
                                        | {k: published(MAPS[k], r0) for k in list(MAPS)[:2]}, r0, gl)
    V["regions"] = regions({n: R[n] for n in FORMS}, gl)
    V["layer_at_the_start_of_the_record"] = start.result()
    V["cells_of_250m_against_500m"] = cells_of_250m(gl, R)

    c2 = {k: load(RUN + v) for k, v in FIRST.items()} | {k: load(RUN + v[0]) for k, v in OTHER.items()}
    V["sensitivity"] = {k: totals(c2[k], gl, nodes) | {f"minus_{b}": difference(c2[k], c2[b], gl)} for k, (_, b) in OTHER.items() if c2[k]}
    A, B = (load(f"{RUN}_floating_c2_img_{s}") for s in "AB")
    s = score(dict(c2["floating"], A=A, B=B), gl)
    V["floating_halves_without_common_images"] = {k: v for k, v in s.items() if "half" in k or "halves" in k or "above_2_noise" in k}
    s = score(dict(c2["floating"], A=load(f"{RUN}_floating_c2_A"), B=load(f"{RUN}_floating_c2_B")), gl)
    V["floating_halves_that_share_images_same_version"] = {k: v for k, v in s.items() if k in V["floating_halves_without_common_images"]}
    V["exact_geoid_minus_first_version_fixed_firn"] = {k: difference(load(f"{RUN}{KIND[k]}_g2"), c2[k], gl) for k in FORMS}                     # both on the old levels
    V |= dict(layer_numerics=layer_numerics(), geoid_correction_leftover=left)

    w, z = V["firn_versions"], V["firn_change"]
    net = lambda n: ", ".join(f"{k.replace('_', ' ')} {v['flux_gt_yr']:+.2f}" for k, v in w[n].items())  # noqa: E731
    V = dict(read_first=f"Net melt in Gt/yr (negative = melt). Firn following IMAU-FDM in time (primary): {net('imau_in_time')}. GEMB in time: {net('gemb_in_time')}. Firn fixed: {net('fixed')}. The choice moves the whole map by a nearly constant rate "
             f"and leaves the pattern as it is. Which change is real (1 = the model's change is in the heights in full): ICESat-2 on the grounded ice around the shelf {z['icesat2_grounded_slope_on_imau_air']:.2f} +- {z['icesat2_grounded_slope_on_imau_air_sd']:.2f} of IMAU-FDM's, "
             f"{z['icesat2_grounded_slope_on_gemb_air']:.1f} +- {z['icesat2_grounded_slope_on_gemb_air_sd']:.1f} of GEMB's; the held-out CryoSat-2 on the shelf {z['imau_changes_seen_by_cryosat2_slope_1_all_0_none']:.2f} +- {z['imau_changes_seen_by_cryosat2_slope_sd']:.2f} and "
             f"{z['gemb_changes_seen_by_cryosat2_slope_1_all_0_none']:.2f} +- {z['gemb_changes_seen_by_cryosat2_slope_sd']:.2f}. The net is not distinguishable from zero.") | V
    f.write_text(json.dumps(V, indent=1))
    print("wrote", f, {k: len(v) for k, v in V.items() if v})
    return 0


if __name__ == "__main__":
    sys.exit(main())
