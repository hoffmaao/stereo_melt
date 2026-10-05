"""PIG: control-residual-plane QC of one ASP root (PIPELINE stage 6c).

For every aligned DEM in ``<root>/asp_aligned``, the robust plane through the
signed aligned-DEM minus the control ``pc_align`` was fed
(``<root>/reference_files/combined_reference_<dem_id>.csv``;
``alignment_quality.residual_planes_for_strips``). A residual scatter ``sd`` over
5 m on at least 100 control points is an alignment that did not converge over
much of the footprint -- the 2026-09-02 rule that put 15 canon strips into
``BAD_STRIPS`` (``budget_bridging.strip_prior_from_residual_planes`` ``max_sd``).
Writes ``results/pig_strip_residual_planes_<label>.csv`` and
``results/pig_control_residual_alignment_failures_<label>.csv`` and prints the
failures as ``BAD_STRIPS`` lines::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && $PY -m pig.scripts.qc_residual_planes --root data/ASP_stac --label stac
"""
from __future__ import annotations

import argparse

import stereo_melt.envsetup  # noqa: F401

from pig import config
from stereo_melt.coregister.alignment_quality import _read_xyh_csv, residual_planes_for_strips

MAX_SD_M = 5.0
MIN_N = 100


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="ASP root relative to the basin dir, e.g. data/ASP_stac")
    ap.add_argument("--label", required=True, help="output-name label, e.g. stac")
    args = ap.parse_args()
    root = config.BASIN_DIR / args.root
    dems = sorted((root / "asp_aligned").glob("*-trans_reference-DEM.tif"))
    items = []
    for d in dems:
        dem_id = d.name.replace("-trans_reference-DEM.tif", "")
        items.append((dem_id, d, _read_xyh_csv(root / "reference_files" / f"combined_reference_{dem_id}.csv")))
    print(f"{len(items)} aligned DEMs in {root}; {sum(x is None for *_, x in items)} without a control file",
          flush=True)
    tab = residual_planes_for_strips(items, log_every=10)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.RESULTS_DIR / f"pig_strip_residual_planes_{args.label}.csv"
    tab.to_csv(out, index=False)
    fail = tab[(tab.sd > MAX_SD_M) & (tab.n >= MIN_N)].sort_values("sd", ascending=False)
    fail[["dem_id"]].to_csv(config.RESULTS_DIR / f"pig_control_residual_alignment_failures_{args.label}.csv",
                            index=False)
    ok = tab[(tab.n >= MIN_N) & (tab.sd <= MAX_SD_M)]
    print(f"wrote {out}: {len(ok)} pass (sd median {ok.sd.median():.2f} m), {len(fail)} fail sd > {MAX_SD_M:g} m, "
          f"{int((tab.n < MIN_N).sum())} with < {MIN_N} control points", flush=True)
    for r in fail.itertuples():
        print(f'    "{r.dem_id}",  # sd={r.sd:.3g}m offset={r.offset:+.3g}m n={r.n} [{args.label}]')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
