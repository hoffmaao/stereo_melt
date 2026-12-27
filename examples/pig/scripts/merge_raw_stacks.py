"""PIG: the union of raw strip stacks built on the same grid, as a new raw stack tag.

Each ``build_stack`` run reads the production roots plus whatever ``PIG_SOURCES`` adds
(``stac``, ``nocorr``), so two such stacks share the production strips; their union by
``dem_id`` (first occurrence kept, sorted by time) carries every strip once, without
re-reprojecting anything. The new tag gets the links the epoch-graph driver needs:
the altimetry stacks and the window-minimum extent of ``--link-tag`` (same grid).
Run the graph on it with ``PIG_SOURCES`` naming every root it draws on, so the
per-strip control class and alignment gate resolve::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && $PY -m pig.scripts.merge_raw_stacks \\
        --tags is2ctempo_stac is2ctempo_sheltilt_full_nocorr --out is2ctempo_all
"""
from __future__ import annotations

import argparse
import os

import stereo_melt.envsetup  # noqa: F401

import numpy as np
import xarray as xr

from pig import config
from stereo_melt.stack import load_stack, save_stack

W = f"{config.START_TIME}_{config.END_TIME}"

RES = 250                       # grid resolution (m) in file names; --res sets it


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="+", required=True, help="raw stack tags (pig_stack_250m_<tag>_<window>.nc); "
                    "<tag>@<start>_<end> reads a stack built in another window (e.g. the 2024 strips alone)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--link-tag", default="is2ctempo_sheltilt_qcey",
                    help="tag whose altimetry stacks and min-extent mask the new tag links to")
    ap.add_argument("--link-window", default=None, help="window of --link-tag's min-extent mask (default this one)")
    ap.add_argument("--res", type=int, default=250, help="grid resolution (m) in the stack/graph file names")
    args = ap.parse_args()
    global RES
    RES = args.res
    parts, seen = [], set()
    ref = None
    for spec in args.tags:
        tag, _, win = spec.partition("@")
        st = load_stack(config.PROCESSED_DIR / f"pig_stack_{RES}m_{tag}_{win or W}.nc")
        if ref is None:
            ref = st
        elif not (np.array_equal(st.x.values, ref.x.values) and np.array_equal(st.y.values, ref.y.values)):
            raise SystemExit(f"{tag} is not on the grid of {args.tags[0]}")
        ids = st.dem_id.values.astype(str)
        new = np.array([i not in seen for i in ids])
        seen.update(ids[new])
        print(f"  {tag}: {st.sizes['time']} epochs, {int(new.sum())} new "
              f"({dict(zip(*np.unique(st.source_variant.values[new].astype(str), return_counts=True)))})", flush=True)
        if new.any():
            # object strings: concat keeps the first part's fixed width and would cut longer ids (seg14 -> seg1)
            parts.append(st.isel(time=np.flatnonzero(new)).assign_coords(
                dem_id=("time", ids[new].astype(object)),
                source_variant=("time", st.source_variant.values[new].astype(str).astype(object))))
    out = xr.concat(parts, dim="time").sortby("time")
    out = out.assign_coords(dem_id=("time", out.dem_id.values.astype(str)),
                            source_variant=("time", out.source_variant.values.astype(str)))
    out.attrs.update(ref.attrs)
    out.attrs["merged_from"] = ", ".join(args.tags)
    dst = config.PROCESSED_DIR / f"pig_stack_{RES}m_{args.out}_{W}.nc"
    save_stack(out, dst)
    print(f"wrote {dst.name}: {out.sizes['time']} epochs "
          f"({dict(zip(*np.unique(out.source_variant.values.astype(str), return_counts=True)))})", flush=True)
    links = {f"pig_min_extent_{RES}m_{args.out}_{W}.nc": f"pig_min_extent_{RES}m_{args.link_tag}_{args.link_window or W}.nc"}
    for f in config.PROCESSED_DIR.glob(f"pig_altstack_{RES}m_{args.link_tag}_*.nc"):
        if f.name.startswith(f"pig_altstack_{RES}m_{args.out}_"):    # the new tag's own (e.g. built at this tag)
            continue
        links[f.name.replace(args.link_tag, args.out, 1)] = f.name
    for name, target in links.items():
        link = config.PROCESSED_DIR / name
        if not link.exists():
            os.symlink(config.PROCESSED_DIR / target, link)
    print(f"  linked {len(links)} altimetry / min-extent files to {args.link_tag}'s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
