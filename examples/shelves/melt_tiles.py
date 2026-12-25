"""The melt of a shelf on the cells of its package (250 m) with the layer transport graph, in overlapping tiles (one solve of 130,000 cells takes a day, its 21 tiles three hours).
Several runs may work on one set: a tile that one of them solves is left to it.

    $PY -m shelves.melt_tiles setup --shelf ross_j9 --tag rec --recipe slow --package K.npz --graph DIR --eta E.npz --tide T.npz    # processed/<shelf>_melt_<tag>.json
    $PY -m shelves.melt_tiles level --shelf ross_j9 --tag rec [--from RESULT.npz]      # flotation on cells twice as wide, whole shelf (or a finished run): its local melt level sets the prior's width
    $PY -m shelves.melt_tiles run   --shelf ross_j9 --tag rec --form layer --splits full A B --workers 4
    $PY -m shelves.melt_tiles join  --shelf ross_j9 --tag rec --form layer --split full  # processed/<shelf>_melt_<tag>_<form><split>.npz
    $PY -m shelves.melt_tiles halves --shelf ross_j9 --tag rec                 # both halves in the flotation form on the level run's wide cells: the noise for melt_error.py, at a small part of the cost

The form is the one of the paper: the surface read through the stresses of the ice (``--bridging-form layer``), one melt map fixed in space, relief that rides on the surface as an own
unknown, a prior of half the local melt level; ``--form floating`` is the flotation form it is compared with. CryoSat-2 sets datums and is held out. Recipes: ``slow`` is Beardmore's
(2-year knots, 1 m/yr of misfit in the transport), ``fast`` Pine Island's (1-year knots, 4 m/yr, one robust scale per strip and pass). A half (A, B: every second strip and pass)
starts from the full record's solution, the full record from that of another set of runs on the same tiles (``--start-tag``: the same data with another velocity, say). Runs are graph_melt's (``graph_melt/outputs/<shelf>_full_sequential_250m_<tag>_<tile>_<form>...``); a finished one is skipped.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from shelves import config
from shelves.registry import SHELVES_DIR, get

GM = Path("/wd2/projects/graph_melt")
GPY = "/home/hoffmaao/miniconda3/envs/graph_melt/bin/python"
SLOTS = SHELVES_DIR / "logs" / "gpu_places"
TORCH = "/wd2/projects/stokes_ensemble/.venv_gpu/lib/python3.12/site-packages"
RUN = SHELVES_DIR / "graph_melt_run.py"
COMMON = ("--variant sequential --ibe-reference mean --fix-firn --sigma-mass 4 --melt-smooth 1e6 --strong").split()
RECIPES = {"slow": dict(solve="--knot-years 2.0 --transport-sigma 1 --group-scales strip is2 glas".split(), layer="--layer-lead 50 --layer-dt 1".split(), width=5),
           "fast": dict(solve="--knot-years 1.0 --transport-sigma 4 --group-scales strip is2 lvis --epoch-scales".split(), layer="--layer-lead 10 --layer-dt 0.5".split(), width=50)}
LAYER = "--bridging-form layer --layer-n 3 --layer-near 1 --layer-rtol 1e-5 --layer-iters 600 --layer-keep-factor --carried-relief 1 125".split()
FORMS = {"layer": "layer_p250x0.5_c1x125", "floating": "floating_p250x0.5"}
RIM = 3                                                       # cells at a cut whose melt is not used


def paths(a):
    P = config.paths(a.shelf, a.root)
    f = P.processed / f"{P.shelf.name}_melt_{a.tag}.json"
    return P, f, json.loads(f.read_text()) if f.exists() else {}


def cells(c: dict) -> int:
    """Cell size of the set's package (m)."""
    return c.get("res", 250)


def folder(P, a, label: str, res: int = 250) -> Path:
    return GM / "outputs" / f"{P.shelf.name}_full_sequential_{res}m_{a.tag}_{label}"


def own_ice(P, z, m: np.ndarray) -> np.ndarray:
    """The floating cells that belong to the shelf (to the shelf a part is of); all where it has no outline of its own."""
    from shelves.melt_report import outline_of
    names = (get(P.shelf.parent) if P.shelf.parent else P.shelf).features
    return m & np.isin(outline_of(z["x"], z["y"], m), names) if names else m


def setup(a) -> None:
    """The tiles: squares of ``--core`` cells with ice of the shelf itself (a box also holds ice of its neighbours, which have maps of their own) and with a thickness somewhere
    (ice of the outline that has broken away since has none), each with ``--margin`` cells of the others around it."""
    import pandas as pd
    P, f, _ = paths(a)
    z = np.load(a.package)
    m, core, mar = z["domain"].astype(bool), a.core, a.margin
    ice, H = own_ice(P, z, m), z["H_obs"]
    thick, left = m & ((H > 50).any(0) if H.ndim == 3 else H > 50), [0, 0]
    ny, nx = (int(np.ceil(n / core)) for n in m.shape)
    rows, cols = ([int(round(q * n / k)) for q in range(k + 1)] for n, k in zip(m.shape, (ny, nx)))
    tiles = []
    for i in range(ny):
        for j in range(nx):
            if m[rows[i]:rows[i + 1], cols[j]:cols[j + 1]].sum() < 50:
                continue
            c = max(rows[i] - mar, 0), min(rows[i + 1] + mar, m.shape[0]), max(cols[j] - mar, 0), min(cols[j + 1] + mar, m.shape[1])
            no = 0 if ice[rows[i]:rows[i + 1], cols[j]:cols[j + 1]].sum() < 50 else 1 if not thick[c[0]:c[1], c[2]:c[3]].any() else None
            if no is not None:
                left[no] += 1
                continue
            tiles.append(dict(name=f"t{i:02d}{j:02d}", crop=c, cells=int(m[c[0]:c[1], c[2]:c[3]].sum())))
    source = pd.read_parquet(a.graph / "nodes.parquet", columns=["source"]).source.to_numpy()
    sources, own = set(source), {}
    if a.altimetry_alone:                                     # CryoSat-2 in the solve, the strips' heights out of it
        own["drop"] = str(f.with_name(f"{f.stem}_strip_rows.npz"))
        np.savez(own["drop"], obs=np.flatnonzero(source[np.load(a.graph / "observations.npz")["node"]] == "strip"))
    if a.ground:                                              # the surface's level next to grounded ice is an unknown, the thickness comes in from the grounded side (ground_zone.py)
        own["ground"] = str(a.ground.resolve(strict=True))
    f.write_text(json.dumps(dict(recipe=a.recipe, package=str(a.package), graph=str(a.graph), eta=str(a.eta), tide=str(a.tide), t_start=a.t_start, t_end=a.t_end, irls=a.irls, radar="radar" in sources,
                                 hold_out=[] if a.altimetry_alone else sorted(sources & {"atm", "ctempo"}), res=int(z["res_m"]), margin=mar, corner=[int(v) for v in z["window"][[0, 2]]], tiles=tiles, **own), indent=1))
    print(f"{P.shelf.title}: {len(tiles)} tiles, {min(t['cells'] for t in tiles)}-{max(t['cells'] for t in tiles)} cells, {sum(t['cells'] for t in tiles)} in all for {int(ice.sum())} of its own; "
          f"left out: {left[0]} with other shelves' ice only, {left[1]} without a thickness\nwrote {f}")


def busy(out: Path) -> bool:
    """Another run of this program is solving it (``solve`` holds the lock as long as it works on a folder)."""
    try:
        with open(out / "busy") as g:
            fcntl.flock(g, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return False


def solve(P, a, c: dict, label: str, flags, res: int | None = None, split: str = "full") -> bool:
    res = res or cells(c)
    out = folder(P, a, label, res)
    if (out / "result.npz").exists():
        return True
    out.mkdir(parents=True, exist_ok=True)
    mine = open(out / "busy", "w")                            # closed, and with it given back, when this function returns
    fcntl.flock(mine, fcntl.LOCK_EX)
    if (out / "result.npz").exists():
        return True
    log = GM / "outputs" / f"{P.shelf.name}_{res}m_{a.tag}_{label}.log"
    cmd = [GPY, "-W", "ignore", "-u", str(RUN), "--package", c["package"], "--graph", c["graph"], "--tide-layer", c["tide"], *COMMON, *RECIPES[c["recipe"]]["solve"], "--t-start", str(c["t_start"]),
           "--t-end", str(c["t_end"]), "--hold-out", *c["hold_out"], *([] if c["radar"] else ["--no-radar"]), "--coarsen", str(res // cells(c)), "--row-workers", str(a.threads), "--split", split, "--irls", str(c["irls"]),
           *(["--drop-rows", c["drop"]] if "drop" in c else []), "--label", f"_{a.tag}_{label}", *map(str, flags)]
    env = dict(os.environ, PYTHONPATH=f"{GM}/src", PYTHONUNBUFFERED="1", OMP_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS=str(a.threads), GRAPH_MELT_TORCH=TORCH, HELDOUT=str(out / "heldout.npz"),
               EARLY_RTOL=os.environ.get("EARLY_RTOL", "1e-3"), **({"GROUND": c["ground"]} if "ground" in c else {}))      # the solves that only feed the robust weights stop early (graph_melt_run.py)
    t0 = time.time()
    with open(log, "w") as f:
        code = subprocess.run(["nice", "-n", str(a.nice), *cmd], cwd=GM, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    print(f"[{time.strftime('%T')}] {label}: exit {code} ({(time.time() - t0) / 60:.0f} min)", flush=True)
    return code == 0


def level(a) -> int:
    """The flotation run on cells twice as wide, and its melt on the cells of the package for the priors of the tiles."""
    P, f, c = paths(a)
    wide = 2 * cells(c)
    if not a.source and not solve(P, a, c, "floating_level", ["--melt-spde", 2000, 250, RECIPES[c["recipe"]]["width"]], res=wide):
        return 1
    z, k = np.load(a.source or folder(P, a, "floating_level", wide) / "result.npz"), np.load(c["package"])
    i, j = (np.abs(z[n][None] - k[n][:, None]).argmin(1) for n in ("y", "x"))
    np.savez(f.with_name(f"{f.stem}_level.npz"), melt=z["melt"][np.ix_(i, j)], mask=z["mask"][np.ix_(i, j)], x=k["x"], y=k["y"])
    print(f"wrote {f.with_name(f'{f.stem}_level.npz')}")
    return 0


def halves(a) -> int:
    """Both halves (every second strip and pass) of the whole shelf in the flotation form on cells twice as wide, with the prior of the tiles: the noise of the heights over squares of 2 km for the error map."""
    P, _, c = paths(a)
    wide, a = 2 * cells(c), argparse.Namespace(**{**vars(a), "tag": a.tag + c["recipe"]})
    flags = ["--melt-spde", 2000, 250, RECIPES[c["recipe"]]["width"], "--melt-spde-local", a.source or folder(P, a, "floating_level", wide) / "result.npz", 0.5]
    done = {}
    ws = [threading.Thread(target=lambda h=h: done.update({h: solve(P, a, c, f"floating_half{h}", flags, res=wide, split=h)})) for h in "AB"]
    for w in ws:
        w.start()
    for w in ws:
        w.join()
    return 0 if all(done.values()) else 1


def tile_level(f: Path, t: dict) -> Path:
    """The level map cut to a tile."""
    out = f.with_name(f"{f.stem}_tiles") / f"level_{t['name']}.npz"
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        z, (r0, r1, c0, c1) = np.load(f.with_name(f"{f.stem}_level.npz")), t["crop"]
        np.savez(out, melt=z["melt"][r0:r1, c0:c1], mask=z["mask"][r0:r1, c0:c1], x=z["x"][c0:c1], y=z["y"][r0:r1])
    return out


def gpu_free(device: str) -> int:
    n = os.environ.get("CUDA_VISIBLE_DEVICES", device.split(":")[-1]).split(",")[0]
    q = subprocess.run(["nvidia-smi", "-i", n, "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(q.stdout.split()[0])


@contextlib.contextmanager
def card(a):
    """One of the card's places, shared by all runs of this program on the machine (a solve takes its memory only minutes after it starts, so free memory at the start says little).
    Runs take turns: the one that has waited longest goes first."""
    SLOTS.mkdir(exist_ok=True)
    ticket = SLOTS / f"wait_{time.time_ns()}_{threading.get_ident()}"
    mine = open(ticket, "w")
    fcntl.flock(mine, fcntl.LOCK_EX)

    def my_turn():
        for q in sorted(SLOTS.glob("wait_*")):
            if q == ticket:
                break
            try:
                with open(q) as g:
                    fcntl.flock(g, fcntl.LOCK_SH | fcntl.LOCK_NB)          # nobody holds it: its run has ended
                    q.unlink(missing_ok=True)
            except FileNotFoundError:
                continue
            except OSError:
                return False
        return True

    f = None
    while f is None:
        for k in range(a.gpu_places if my_turn() else 0):
            q = open(SLOTS / f"{k:02d}", "w")
            try:
                fcntl.flock(q, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                q.close()
                continue
            if gpu_free(a.device) >= a.gpu_mb:
                f = q
            else:
                q.close()
            break
        if f is None:
            time.sleep(5)
    mine.close()
    ticket.unlink(missing_ok=True)
    try:
        yield
    finally:
        f.close()


def run(a) -> int:
    P, f, c = paths(a)
    jobs = [(s, t) for s in a.splits for t in sorted(c["tiles"], key=lambda t: -t["cells"]) if not a.tiles or t["name"] in a.tiles]
    lock, failed, tries = threading.Lock(), [], {}

    def work():
        while True:
            with lock:                                        # the next one that no other run has; when others have all that are left, their results are waited for
                if not jobs:
                    return
                k = next((k for k, (h, t) in enumerate(jobs) if not busy(folder(P, a, f"{t['name']}_{FORMS[a.form]}" + ("" if h == "full" else f"_{h}"), cells(c)))), None)
                split, t = (None, None) if k is None else jobs.pop(k)
            if t is None:
                time.sleep(10)
                continue
            half = "" if split == "full" else f"_{split}"
            name = f"{t['name']}_{FORMS[a.form]}"
            flags = ["--melt-spde", 2000, 250, RECIPES[c["recipe"]]["width"], "--melt-spde-local", tile_level(f, t), 0.5, "--crop", *(v + c["corner"][k // 2] for k, v in enumerate(t["crop"]))]      # run_trunk counts cells on the graph's grid
            if a.form == "layer":
                full = folder(P, a, name, cells(c)) / "result.npz"
                flags += [*LAYER, *RECIPES[c["recipe"]]["layer"], "--layer-workers", a.threads, "--layer-device", a.device, "--eta-field", c["eta"]]
                other = folder(P, argparse.Namespace(**{**vars(a), "tag": a.start_tag}), name, cells(c)) / "result.npz" if a.start_tag else None
                start = full if half else other
                flags += ["--layer-start", start] if start and start.exists() else []
            todo = not (folder(P, a, name + half, cells(c)) / "result.npz").exists()
            with card(a) if a.form == "layer" and a.device != "cpu" and todo else contextlib.nullcontext():
                ok = solve(P, a, c, name + half, flags, split=split)
            if not ok:
                tries[name + half] = tries.get(name + half, 0) + 1
                if tries[name + half] < 4:                      # mostly the card (no room just then, or its driver fell over): once more, last in the row
                    print(f"[{time.strftime('%T')}] {name + half}: once more later", flush=True)
                    time.sleep(60)
                    with lock:
                        jobs.append((split, t))
                else:
                    failed.append(name + half)

    ws = [threading.Thread(target=work) for _ in range(a.workers)]
    for w in ws:
        w.start()
        time.sleep(1 if a.form == "floating" else 20)
    for w in ws:
        w.join()
    print("MELT_TILES_DONE" if not failed else f"MELT_TILES_FAILED {failed}", flush=True)
    return 1 if failed else 0


def join(a) -> int:
    """The tiles' maps joined, each weight falling to zero over the margins at a cut (not at the shelf's own edge)."""
    P, f, c = paths(a)
    k, half = np.load(c["package"]), "" if a.split == "full" else f"_{a.split}"
    m, n = k["domain"].astype(bool), c["margin"]
    s, s2, w, gone = np.zeros(m.shape), np.zeros(m.shape), np.zeros(m.shape), []
    for t in c["tiles"]:
        r = folder(P, a, f"{t['name']}_{FORMS[a.form]}{half}", cells(c)) / "result.npz"
        if not r.exists():
            gone.append(t["name"])
            continue
        z, (r0, r1, c0, c1) = np.load(r), t["crop"]
        if abs(z["x"] - k["x"][c0:c1]).max() > 1 or abs(z["y"] - k["y"][r0:r1]).max() > 1:
            raise ValueError(f"{r}: not on the package's cells")
        i, j = np.indices(z["mask"].shape)
        e = np.ones(z["mask"].shape)
        for cut, d in ((r0 > 0, i), (r1 < m.shape[0], e.shape[0] - 1 - i), (c0 > 0, j), (c1 < m.shape[1], e.shape[1] - 1 - j)):
            e *= np.clip((d - RIM) / (2 * n - 2 * RIM), 0, 1) if cut else 1.0
        g, b = np.where(z["mask"], e + 1e-6, 0), np.where(z["mask"], z["melt"], 0)
        for q, v in ((s, g * b), (s2, g * b * b), (w, g)):
            q[r0:r1, c0:c1] += v
    ok = m & (w > 1e-4)
    melt = np.where(ok, s / np.maximum(w, 1e-9), np.nan)
    apart = np.sqrt(np.maximum(s2 / np.maximum(w, 1e-9) - np.nan_to_num(melt) ** 2, 0))
    both = ok & (apart > 0)
    out = f.with_name(f"{f.stem}_{a.form}{half}.npz")
    np.savez_compressed(out, x=k["x"], y=k["y"], mask=ok, melt=melt, spread=apart)
    print(f"{P.shelf.title} {a.form} {a.split}: {ok.sum()} of {m.sum()} cells, missing tiles {gone}; neighbours differ by {np.sqrt(np.mean(apart[both] ** 2)) if both.any() else 0:.3f} m/yr rms where they overlap; "
          f"net {np.nansum(melt) * cells(c) ** 2 * 918 / 1e12:+.3f} Gt/yr, rms {np.sqrt(np.nanmean(melt ** 2)):.2f} m/yr\nwrote {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("setup", "level", "run", "join", "halves"))
    config.shelf_arguments(ap)
    ap.add_argument("--tag", required=True, help="names the set of runs")
    ap.add_argument("--recipe", choices=tuple(RECIPES))
    for n in ("package", "graph", "eta", "tide"):
        ap.add_argument(f"--{n}", type=Path)
    ap.add_argument("--ground", type=Path, default=None, help="setup: ground_zone.py's file, for the rule next to grounded ice")
    ap.add_argument("--from", dest="source", type=Path, default=None, help="level, halves: a finished flotation run on the wide cells")
    ap.add_argument("--t-start", type=float, default=2010.85)
    ap.add_argument("--t-end", type=float, default=2025.0)
    ap.add_argument("--irls", type=int, default=3, help="robust reweightings (1 where the heights went through transport flagging before: Pine Island)")
    ap.add_argument("--altimetry-alone", action="store_true", help="setup: CryoSat-2 into the solve, the strips' heights out of it (the interior of a big shelf: shelves/ross_sectors.py)")
    ap.add_argument("--start-tag", default=None, help="run: start the full record from this set's solutions")
    ap.add_argument("--core", type=int, default=100, help="cells of a tile's own")
    ap.add_argument("--margin", type=int, default=16, help="cells shared with each neighbour")
    ap.add_argument("--form", choices=tuple(FORMS), default="layer")
    ap.add_argument("--splits", nargs="+", default=["full"], choices=("full", "A", "B"))
    ap.add_argument("--split", default="full", choices=("full", "A", "B"))
    ap.add_argument("--tiles", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--gpu-mb", type=int, default=1600, help="free memory a layer solve waits for")
    ap.add_argument("--gpu-places", type=int, default=12, help="layer solves on the card at one time, all runs of this program together (each takes .5-1.1 GB)")
    a = ap.parse_args()
    return {"setup": setup, "level": level, "run": run, "join": join, "halves": halves}[a.stage](a) or 0


if __name__ == "__main__":
    sys.exit(main())
