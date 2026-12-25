"""Which melt prior does a shelf's own data prefer? One floating problem of graph_melt's ``run_trunk.py``, solved again and again with other widths
(graph_melt's interpreter, from its folder; same flags as the run, then the priors to try)::

    cd /wd2/projects/graph_melt && PYTHONPATH=src SCAN="1:2,1:5,0.5:2:4000:500" SCAN_OUT=outputs/<shelf>_prior_scan $GPY -u \
        /wd2/projects/stereo_melt/examples/shelves/melt_prior_scan.py --package ... --transport-sigma 1 --melt-spde 2000 250 2 <run_trunk flags>

``SCAN``: transport sigma : prior sd of the melt (m/yr) [: its lengths along and across the flow (m)]. An sd written ``x0.5`` is per cell: half
the local melt level of an earlier run of the whole shelf, ``SCAN_LEVEL=<its result.npz>`` (``--melt-spde-local`` of the run). The robust weights come from the flags' own
prior and stay as they are, so the log evidences of the surface rows compare. Each line of ``<SCAN_OUT>.jsonl`` also has the held-out misfit per
instrument (as it is, and with every pass's median taken out, as passes carry offsets), the flux and the melt's spread; the maps go to
``<SCAN_OUT>.npz``. Run it with ``--split A`` and ``B`` too: what the halves share is signal, whatever the evidence says of errors it takes as white.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/wd2/projects/stereo_melt/examples/shelves")
from graph_melt_run import rt  # noqa: E402

build = rt.build


def nmad(v):
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else float("nan")


def heldout_misfit(pr, sol, ev, g):
    """Per instrument: nmad of the held-out heights against the solved surface, as they are and without every pass's median."""
    r = ev["z"] - rt.model_surface(pr, sol, ev["cell"], ev["t"])
    src = g.nodes["source"].to_numpy()[ev["node"]]
    out = {}
    for s in np.unique(src):
        q = pd.Series(r[src == s]).groupby(ev["node"][src == s])
        out[s] = dict(n=int((src == s).sum()), median=round(float(np.median(r[src == s])), 3), nmad=round(nmad(r[src == s]), 4),
                      nmad_in_pass=round(nmad((r[src == s] - q.transform("median").to_numpy())), 4))
    return out


def level(path, d):
    """The local melt level of an earlier run (``--melt-spde-local``'s) at the cells of this problem, which may be a cut-out of it."""
    from graph_melt.moving import melt_level
    z = np.load(path)
    m, dx = z["mask"], abs(float(z["x"][1] - z["x"][0]))
    f = np.full(m.shape, np.nan)
    f[m] = melt_level(m, dx, float(np.nanmedian(rt.package_thickness(d))), z["melt"][m])
    j, i = (np.rint((d[k][:, None] - z[k][None]) / dx).__abs__().argmin(1) for k in ("y", "x"))
    if not (np.allclose(z["y"][j], d["y"]) and np.allclose(z["x"][i], d["x"])):
        raise ValueError(f"{path}: not on this grid")
    v = f[np.ix_(j, i)][d["mask"]]
    return np.where(np.isfinite(v), v, np.nanmedian(v))


def scan(args, d, g, sol_nodes):
    pr, used, ev, strips = build(args, d, g, sol_nodes)
    names = [n for n in ("strip", "eolis") + rt.LASERS if n in pr.counts]
    s0 = pr.solve_robust(names, n_iter=args.irls, method="direct", log=rt.log, group_names=tuple(args.group_scales))
    base = {id(b): b["w"].copy() for b in pr.blocks if b["name"] == "transport"}
    area = abs(float(d["x"][1] - d["x"][0])) ** 2
    v = [d[k][:, d["mask"]] for k in ("vx", "vy")]
    out, maps = os.environ["SCAN_OUT"], {}
    for p in os.environ["SCAN"].split(","):
        t0 = time.time()
        q = p.split(":")
        ts, La, Lc = float(q[0]), *([float(w) for w in q[2:4]] or args.melt_spde[:2])
        sd = float(q[1][1:]) * level(os.environ["SCAN_LEVEL"], d) if q[1].startswith("x") else float(q[1])
        for b in pr.blocks:
            if b["name"] == "transport":
                b["w"] = base[id(b)] * args.transport_sigma / ts
        pr.blocks = [b for b in pr.blocks if b["name"] != "melt_spde"]
        pr.counts.pop("melt_spde", None)
        pr.add_melt_spde(*v, La, Lc, sd, interp=args.interp)
        sol = pr.solve("direct")
        b = sol["b"]
        row = dict(transport_sigma=ts, prior_sd=sd if np.ndim(sd) == 0 else q[1], L_along=La, L_across=Lc, log_evidence=round(float(pr.log_evidence(set(names), sol)), 1),
                   flux_gt_yr=round(rt.flux_gt(b, area), 3), melt_p05_p25_p50_p75_p95=[round(float(q), 2) for q in np.percentile(b, [5, 25, 50, 75, 95])],
                   melt_sd=round(float(b.std()), 3), held_out=heldout_misfit(pr, sol, ev, g) if ev is not None else None, kept=s0.get("kept"),
                   split=args.split, package=args.package, label=args.label, seconds=round(time.time() - t0))
        maps[p] = pr.to_grid(b)[::-1].astype(np.float32)
        with open(out + ".jsonl", "a") as fh:
            fh.write(json.dumps(row, default=float) + "\n")
        np.savez(out + ".npz", x=d["x"], y=d["y"][::-1], H=pr.to_grid(np.median(sol["H"], 1))[::-1].astype(np.float32), **maps)
        rt.log("scan " + json.dumps({k: q for k, q in row.items() if k not in ("kept", "package")}, default=float))
    print("SCAN_DONE", flush=True)
    sys.exit(0)


rt.build = scan
if __name__ == "__main__":
    sys.exit(rt.main())
