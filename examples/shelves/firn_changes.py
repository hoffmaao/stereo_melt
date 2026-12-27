"""Takes the change of the firn with time out of the heights of a finished epoch graph (stereo_melt's interpreter, from ``examples/``)::

    $PY -m shelves.firn_changes --graph <epoch graph folder> --model imau --label dfirn

The melt runs subtract one firn field, the model's mean of 2009-2023. Where the firn loses air the surface sinks and a run with a fixed firn reads thinner ice, so
melt: 1 cm of air a year is 9 cm of ice. Here every height, of strips and altimeters alike, loses what the model's air departs from that mean at its own time and
place. The datums of the strips stay as the graph found them. Writes ``<graph>_<label>``: its own ``observations.npz``, links to everything else.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer
from scipy.interpolate import RBFInterpolator

import stereo_melt.envsetup  # noqa: F401
from shelves.static_fields import FIRN


def model(name, x, y, years=(2009, 2024)):
    """Nodes (m), times (decimal years) and air (m) minus its mean over ``years`` around a grid."""
    if name == "imau":
        with xr.open_dataset(FIRN / "imau-fdm-v1.2A" / "FDMv12A_FirnAir_ANT27_1979-2023_detrended.nc", decode_times=False) as d:
            px, py = Transformer.from_crs(4326, 3031, always_xy=True).transform(d.lon.values, d.lat.values)
            near = (px > x.min() - 12e4) & (px < x.max() + 12e4) & (py > y.min() - 12e4) & (py < y.max() + 12e4)
            t, v, px, py = d.time.values, d.FirnAir.values[:, near], px[near], py[near]
    else:
        with xr.open_dataset(FIRN / "gemb-v1.5" / "GEMB_Antarctica_FAC_1979_2025_mesh_10km_v1_5.nc", decode_times=False) as d:
            d = d.sel(x=slice(x.min() - 6e4, x.max() + 6e4), y=slice(y.min() - 6e4, y.max() + 6e4))
            t, v = d.time.values, d.dFAC.values.reshape(d.time.size, -1)
            px, py = (q.ravel() for q in np.meshgrid(d.x.values, d.y.values))
    ok = np.isfinite(v).all(0)
    v = v[:, ok]
    return px[ok], py[ok], t, v - v[(t >= years[0]) & (t < years[1])].mean(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", type=Path, required=True)
    ap.add_argument("--model", choices=("imau", "gemb"), default="imau")
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    new = a.graph.with_name(f"{a.graph.name}_{a.label}")
    if new.exists():
        raise SystemExit(f"{new.name} exists")
    pix, o, n = np.load(a.graph / "pixels.npz"), dict(np.load(a.graph / "observations.npz")), pd.read_parquet(a.graph / "nodes.parquet")
    x, y = pix["x"], pix["y"]
    px, py, t, v = model(a.model, x, y)
    w, s, modes = np.linalg.svd(v, full_matrices=False)                               # few modes carry the field: spline those, not every epoch
    m = int(np.searchsorted(np.cumsum(s ** 2) / np.sum(s ** 2), 0.9999)) + 1
    X, Y = x[pix["flat_index"] % x.size], y[pix["flat_index"] // x.size]
    field = RBFInterpolator(np.c_[px, py] / 1e4, modes[:m].T, kernel="thin_plate_spline", neighbors=40)(np.c_[X, Y] / 1e4)
    when = n.time.dt.year + (n.time.dt.dayofyear - 1 + n.time.dt.hour / 24) / 365.25
    coef = np.stack([np.interp(when, t, w[:, j] * s[j]) for j in range(m)], 1)
    air = np.concatenate([(coef[i] * field[p]).sum(1) for i, p in zip(np.array_split(o["node"], 64), np.array_split(o["pixel"], 64))])
    air[(n.source.to_numpy() == "radar")[o["node"]]] = 0.0      # a sounder reads the thickness itself
    o["value"] = (o["value"] - air).astype(o["value"].dtype)
    new.mkdir()
    for f in a.graph.iterdir():
        if f.name != "observations.npz":
            (new / f.name).symlink_to(f.resolve())
    np.savez(new / "observations.npz", **o)
    yr = np.floor(when.to_numpy())[o["node"]]
    print(f"{a.model}: {px.size} nodes, {m} modes; air taken from the heights by year (m): " + " ".join(f"{int(j)} {air[yr == j].mean():+.2f}" for j in np.unique(yr)) + f"\nwrote {new}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
