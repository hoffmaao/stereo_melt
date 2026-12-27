"""Epoch graph of a shelf: every strip's datum solved jointly with the altimetry passes and the radar thickness.

Pine Island's production solve (``pig.build_epoch_graph --mode alt --from-raw --radar --basis hat --knot-years 1
--value-sigma 100 --replane``) on a registry shelf's corrected stack. Node models, radar model and firn field are PIG's.
Strips keep an offset prior set by their control (``*.sources.json``) and a plane; strips without control get 5 m and
1e-4; a strip ``pc_align`` left more than 3 m from its control is offset-only unless ``--replane`` (default) decides
planes on the full footprint::

    OMP_NUM_THREADS=8 $PY -m shelves.build_epoch_graph --shelf thwaites --tag all --alt-sources eolis,ctempo,lvis,atm

Reads the ``<tag>_corrected`` stack, its minimum-extent mask, the altimetry stacks (of ``--alt-tag``: they depend on the
grid only, so one set serves every stack of a shelf) and ``data/opr_picks.parquet``.
Writes ``processed/<shelf>_epoch_graph_<res>m_<tag>_<label>/`` (graph, solution, ``summary.json``) and the strips with
the solved datums removed as stack tag ``<tag>_graph_<label>``.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import json
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import binary_erosion

from pig.build_epoch_graph import ALT_MODELS, FIRN_FIELD, RADAR_MODEL
from pig.compare_radar_thickness import N_ICE, R
from pig.run_melt import load_floating_mask
from shelves import config
from stereo_melt import altimetry_stack as alt
from stereo_melt.coregister.control_source import build_per_epoch_ez
from stereo_melt.coregister.tilt import build_static_area_polygon_mask, build_static_control_mask
from stereo_melt.graph import EpochGraph, GridField, NodeModel, adjust, hat_basis, node_models_table
from stereo_melt.graph.direct import adjust_direct
from stereo_melt.io.bedmachine import load_firn_on_grid
from stereo_melt.stack import load_stack, save_stack

# next to Pine Island's sources: ICESat-2 on slow grounded ice, and ICESat-1 (campaign bias, pointing on slopes, tide: 0.2 m a crossing)
CLASSES = {**ALT_MODELS, "is2ground": ALT_MODELS["is2grid"], "glas": NodeModel(plane=False, ez=0.2, obs_sigma=0.3)}
NOCORR_EZ, NOCORR_EXY = 5.0, 1e-4                             # strips without control: metres of offset, tilts to 1e-4
MIN_WIDTH = 10_000.0                                          # footprint a strip needs for a plane (m)


def altimetry(P, tag: str, res: int, source: str) -> xr.DataArray:
    """Every pass of one source in the window (raw: the graph estimates the offsets)."""
    files = sorted(P.processed.glob(P.stack(f"{tag}_{source}", res, "altstack", "[0-9]*").name))
    if not files:
        raise SystemExit(f"no {source} altimetry stack for tag {tag}: run shelves.build_altimetry_stack --source {source}")
    a = xr.concat([load_stack(f).load() for f in files], dim="time").sortby("time")
    a = a.sel(time=slice(*map(np.datetime64, P.shelf.window)))
    a = a.isel(time=np.sort(np.unique(a.dem_id.values, return_index=True)[1]))
    a.attrs["source"] = source
    print(f"  {source}: {a.sizes['time']} passes", flush=True)
    return a


def radar_points(P, stack, floating) -> pd.DataFrame:
    """Picks on fully floating ice of the domain; node = radar segment, group = campaign."""
    p = pd.read_parquet(P.data / "opr_picks.parquet")
    p = p[(p.time >= pd.Timestamp(P.shelf.window[0])) & (p.time < pd.Timestamp(P.shelf.window[1]))]
    gx, gy = stack.x.values, stack.y.values
    col = np.rint((p.x.to_numpy() - gx[0]) / (gx[1] - gx[0])).astype(int)
    row = np.rint((p.y.to_numpy() - gy[0]) / (gy[1] - gy[0])).astype(int)
    on = (col >= 0) & (col < gx.size) & (row >= 0) & (row < gy.size)
    on &= floating[np.clip(row, 0, gy.size - 1), np.clip(col, 0, gx.size - 1)]
    on &= alt.floating_weight_at(p.x.to_numpy(), p.y.to_numpy(), gx, gy, config.recipe.BEDMACHINE_NC) >= 0.999
    p = p[on].copy()
    p["node"], p["campaign"] = "radar_" + p.frame.astype(str).str.slice(0, 10), "radar_" + p.collection.astype(str)
    print(f"  radar: {len(p)} picks, {p.node.nunique()} segments, {p.campaign.nunique()} campaigns", flush=True)
    return p


def remove_datums(strips: xr.DataArray, nodes: pd.DataFrame, label: str) -> xr.DataArray:
    """The strips minus their solved offsets and planes; altimetry sets the level, so no gauge is taken out."""
    X, Y = np.meshgrid(strips.x.values, strips.y.values)
    data = strips.values.astype(float, copy=True)
    for k, n in enumerate(nodes.itertuples()):
        data[k] -= n.dz + n.group_bias + n.dx * (X - n.xbar) + n.dy * (Y - n.ybar)
    out = strips.copy(data=data)
    out.attrs["corrections"] = f"{out.attrs.get('corrections', '')}; epoch-graph datums ({label})"
    return out


def cut_at_grounding_line(p: xr.DataArray, floating, margin_m: float = 3000.0) -> list[xr.DataArray]:
    """A source's passes in two: over the shelf ``margin_m`` inside its edges, and the rest (source ``<name>ground``)."""
    shelf = binary_erosion(floating, iterations=max(1, round(margin_m / abs(float(p.x[1] - p.x[0])))), border_value=1)
    out = []
    for on, end in ((shelf, ""), (~shelf, "ground")):
        q = p.where(xr.DataArray(on, dims=("y", "x")))
        q = q.isel(time=np.flatnonzero(np.isfinite(q.values).reshape(q.sizes["time"], -1).sum(1) >= 5))
        ids = np.char.add(q.dem_id.values.astype(str), f"_{end}" if end else "").astype(object)
        q = q.assign_coords(dem_id=("time", ids))
        q.attrs = {**p.attrs, "source": p.attrs["source"] + end}                # merge_epochs labels the epochs by it
        print(f"    {q.attrs['source']}: {ids.size} passes", flush=True)
        out.append(q)
    return out


def assemble(a, P, strips, ids, ez, control, sources):
    """The graph with every row and prior, each epoch's source, which epochs are strips, and the precision of a pixel's surface."""
    R_ = config.recipe
    MODELS = dict(CLASSES)
    with xr.open_dataset(P.stack(f"{a.tag}_corrected", a.res, "min_extent")) as ds:
        floating = np.asarray(load_floating_mask(strips), bool) & (ds.min_extent_mask.values > 0)
    passes = []
    for s in list(sources):
        p = altimetry(P, a.alt_tag or a.tag, a.res, s)
        if s in a.cut.split(","):
            passes += cut_at_grounding_line(p, floating)
            m = MODELS[s]
            MODELS[s + "ground"], MODELS[s] = replace(m, group=f"{m.group}_ground"), replace(m, ez=a.cut_ez)
            sources.append(s + "ground")
        else:
            passes.append(p)
    stack = alt.merge_epochs(strips.astype(np.float32), *passes)          # 10,000 epochs on a big shelf: 35 GB in single precision
    del passes
    sv = stack.source_variant.values.astype(str)
    source = np.where(np.isin(sv, sources) & ~np.isin(stack.dem_id.values.astype(str), ids), sv, "strip")       # strips aligned to ICESat-1 are "glas" too
    is_strip = source == "strip"
    models = {"strip": NodeModel(plane=True, ex=R_.TILT_EX, ey=R_.TILT_EY), **{s: MODELS[s] for s in sources}}
    prior = dict(zip(ids, np.asarray(ez, float)))
    all_ids = stack.dem_id.values.astype(str)
    Ez = np.array([prior[i] if s == "strip" else models[s].ez for i, s in zip(all_ids, source)])
    Ex, Ey = (np.array([getattr(models[s], k) for s in source]) for k in ("ex", "ey"))
    loose = is_strip & (sv == "nocorr")
    Ez[loose], Ex[loose], Ey[loose] = NOCORR_EZ, NOCORR_EXY, NOCORR_EXY
    if a.loose_strips:
        for e, floor in zip((Ez, Ex, Ey), (a.loose_strips[0], a.loose_strips[1], a.loose_strips[1])):
            e[is_strip] = np.maximum(e[is_strip], floor)
    flat = None
    if a.no_replane:
        from stereo_melt.coregister.alignment_quality import aggregate_basin_quality
        p50 = aggregate_basin_quality(P.sources).groupby("dem_id").end_p50.max()
        flat = np.array([p50.get(i, np.nan) > 3.0 for i in all_ids])
    print(f"  {int(loose.sum())} strips without control; domain {int((control | floating).sum())} cells, {int(floating.sum())} floating", flush=True)
    print(node_models_table({**models, **({} if a.no_radar else {"radar": RADAR_MODEL})}).to_string(index=False), flush=True)
    basis, precision = hat_basis(stack.time.values, 365.25 * a.knot_years, a.curv_sigma, value_sigma=a.value_sigma)
    graph = EpochGraph.from_stack(stack, models=models, source=source, observation_mask=control | floating, min_width=MIN_WIDTH,
                                  offset_only=flat, ez=Ez, ex=Ex, ey=Ey, basis=basis)
    if a.withhold:
        blind = np.isin(source, a.withhold.split(","))
        graph.obs_w = np.where(blind[graph.obs_node], 1e-12, graph.obs_w)
        print(f"  withheld: {int(blind.sum())} passes, {int(blind[graph.obs_node].sum())} heights", flush=True)
    if not a.no_radar:
        X, Y = np.meshgrid(stack.x.values, stack.y.values)
        graph.add_thickness(radar_points(P, stack, floating), model=RADAR_MODEL, source="radar", rho_ratio=R, firn_in_thickness=1.0 / N_ICE,
                            node="node", group="campaign", firn_field=GridField.covering("firn", X[floating], Y[floating], **FIRN_FIELD),
                            firn_prior=np.asarray(load_firn_on_grid(stack.isel(time=0), R_.BEDMACHINE_NC).values, float))
    return graph, source, is_strip, precision


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--res", type=int, default=250)
    ap.add_argument("--alt-sources", default="is2grid,eolis,ctempo,lvis,atm")
    ap.add_argument("--alt-tag", default=None, help="tag of the altimetry stacks (default: --tag)")
    ap.add_argument("--suffix", default="", help="added to the label (another set of altimetry stacks, say)")
    ap.add_argument("--no-radar", action="store_true")
    ap.add_argument("--knot-years", type=float, default=1.0)
    ap.add_argument("--curv-sigma", type=float, default=2.0, help="prior std of a knot second difference (m)")
    ap.add_argument("--value-sigma", type=float, default=100.0, help="prior std of a knot value about the pixel's median (m)")
    ap.add_argument("--loose-strips", type=float, nargs=2, default=None, metavar=("EZ", "EXY"), help="every strip's offset and tilts at least this free (m, m/m): "
                    "on flat, featureless ice the alignment leaves tilts of metres per 10 km, and its control is no prior on them")
    ap.add_argument("--cut", default="", help="sources whose passes are cut at the grounding line into two nodes with a shared bias each (the shelf's part keeps the "
                    "source's name, the rest is <source>ground): a radar altimeter's return point sits high on sloping grounded ice and not on a flat shelf")
    ap.add_argument("--cut-ez", type=float, default=0.4, help="prior std of a pass's own offset over the shelf (m) for those sources")
    ap.add_argument("--withhold", default="", help="sources whose passes stay in the graph's lists but do not weigh on anything (independent heights for scoring)")
    ap.add_argument("--no-replane", action="store_true", help="planes only where pc_align ended within 3 m of the control")
    ap.add_argument("--irls", type=int, default=8)
    ap.add_argument("--solver", choices=("pcg", "direct"), default="pcg", help="direct: elimination (stereo_melt.graph.direct), the same answer in minutes instead of hours")
    ap.add_argument("--reuse", default=None, metavar="FOLDER", help="take the graph (rows and priors) saved there instead of building it: another --curv-sigma, --value-sigma or --solver")
    a = ap.parse_args()
    P, t0, R_ = config.paths(a.shelf, a.root), time.time(), config.recipe
    sources = [s for s in a.alt_sources.split(",") if s]
    label = "_".join(["alt", *sources] + ([] if a.no_radar else ["radar"]) + [f"hat{a.knot_years:g}y", f"c{a.curv_sigma:g}",
                     f"v{a.value_sigma:g}"] + ([] if a.no_replane else ["replane"])
                     + ([f"loose{a.loose_strips[0]:g}m{a.loose_strips[1]:g}"] if a.loose_strips else []) + ([f"cut_{a.cut.replace(',', '_')}{a.cut_ez:g}m"] if a.cut else []) + ([f"blind_{a.withhold.replace(',', '_')}"] if a.withhold else []))
    label += f"_{a.suffix}" if a.suffix else ""
    strips = load_stack(P.stack(f"{a.tag}_corrected", a.res)).load()
    ids = strips.dem_id.values.astype(str)
    control = np.asarray(build_static_control_mask(strips, shapefile_mask=build_static_area_polygon_mask(strips, R_.BEDMACHINE_NC)), bool)
    ez, by_control = build_per_epoch_ez(strips.time.values, [(d.parent, v) for d, v in P.sources], epoch_dem_ids=ids)
    print(f"{P.shelf.title}: {ids.size} strips, offset priors by control {dict(by_control)}; static control {int(control.sum())} cells", flush=True)

    if a.reuse:
        graph = EpochGraph.load(a.reuse)
        source = graph.nodes.source.to_numpy(str)
        source = source[source != "radar"]
        is_strip = source == "strip"
        basis, precision = hat_basis(graph.nodes.time.to_numpy()[:source.size], 365.25 * a.knot_years, a.curv_sigma, value_sigma=a.value_sigma)
        if not np.allclose(basis.knots, graph.time_basis.knots):
            raise SystemExit(f"{a.reuse}: its knots are not every {a.knot_years:g} yr")
        print(f"  rows and priors of {a.reuse}", flush=True)
    else:
        graph, source, is_strip, precision = assemble(a, P, strips, ids, ez, control, sources)
    if not np.array_equal(graph.nodes.dem_id.to_numpy(str)[:source.size][is_strip], ids):
        raise SystemExit("the graph's strips are not the stack's")
    out = P.processed / f"{P.shelf.name}_epoch_graph_{a.res}m_{a.tag}_{label}"
    graph.save(out)
    print(f"  wrote graph {out.name} ({time.time() - t0:.0f} s)", flush=True)
    how = dict(pixel_sigma=(10.0, 1.0), pixel_precision=precision, robust=True, robust_max_iter=a.irls, scale_by="source")
    sol = adjust_direct(graph, **how) if a.solver == "direct" else adjust(graph, pcg_rtol=1e-10, **how)
    np.save(out / "solution_weights.npy", sol.weights.astype(np.float32))
    sol.nodes.to_parquet(out / "solution_nodes.parquet")
    sol.groups.to_parquet(out / "solution_groups.parquet")
    sol.pixel_fields(graph).to_netcdf(out / "solution_pixels.nc")
    if not a.no_radar:
        sol.field_grid(graph, "firn").to_netcdf(out / "solution_firn_correction.nc")
    n = sol.nodes.iloc[:source.size]                          # the epochs; radar segments follow them
    f = P.stack(f"{a.tag}_graph_{label}", a.res)
    save_stack(remove_datums(strips, n[is_strip], label), f)

    total = (n.dz + n.group_bias).to_numpy()
    kept = n.weight_frac_kept.to_numpy()
    rows = {}
    for s in dict.fromkeys(source):
        k = source == s
        rows[s] = dict(epochs=int(k.sum()), offset_median_m=float(np.median(total[k])), kept=float(np.nanmean(kept[k])),
                       offset_nmad_m=float(1.4826 * np.median(np.abs(total[k] - np.median(total[k])))))
    summary = dict(shelf=P.shelf.name, tag=a.tag, label=label, graph=repr(graph), sources=rows, groups=sol.groups.to_dict("records"),
                   **{k: v for k, v in sol.info.items() if k != "scales"})
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(pd.DataFrame(rows).T.round(3).to_string())
    print(f"wrote {out}\nwrote {f} ({time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
