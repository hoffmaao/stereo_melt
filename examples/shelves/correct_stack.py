"""Post-coregistration corrections of a shelf's raw stack: tide + inverse barometer, mean dynamic topography, geoid.

Stages 5a-5c of Pine Island's pipeline (``pig.tilt_fit.prepare_tilt_inputs``) with the shelf's own ERA5 series, the
tide on several processes. The result still carries each strip's datum error, which the epoch graph solves for::

    $PY -m shelves.correct_stack --shelf thwaites --tag all --workers 6

Reads ``processed/<shelf>_stack_<res>m_<tag>_<window>.nc``, writes ``<shelf>_stack_<res>m_<tag>_corrected_<window>.nc``.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from shelves import config
from stereo_melt.corrections.post_coreg import apply_tide_ibe_to_stack
from stereo_melt.pipeline import apply_geoid_to_stack, apply_mdt_to_stack
from stereo_melt.stack import load_stack, save_stack


def _tide(job):
    f, i, era5 = job
    R = config.recipe
    return apply_tide_ibe_to_stack(load_stack(f).isel(time=i).load(), climate_cache_path=era5, bedmachine_path=R.BEDMACHINE_NC,
                                   tide_model=R.TIDE_MODEL, tide_model_dir=R.TIDE_MODEL_DIR)


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--res", type=int, default=250)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    P, t0, R = config.paths(a.shelf, a.root), time.time(), config.recipe
    raw = P.stack(a.tag, a.res)
    out = load_stack(raw).load()
    t = pd.DatetimeIndex(out.time.values)
    if (t == t.normalize()).all():
        raise SystemExit(f"{raw.name}: every epoch is at 00:00; the tide needs acquisition times (rebuild the stack)")
    # a job's cost is loading the tide model and BedMachine's mask, whatever the number of its epochs: as many as the library evaluates in one call
    jobs = [(raw, i, P.era5_nc) for i in np.array_split(np.arange(t.size), max(a.workers, -(-t.size // 64)))]
    data = np.empty(out.shape, dtype=out.dtype)
    with ProcessPoolExecutor(a.workers, mp_context=config.FRESH, max_tasks_per_child=1) as ex:        # HDF5 crashes when a process opens the stack for the 3rd time
        for n, ((_, i, _), part) in enumerate(zip(jobs, ex.map(_tide, jobs)), start=1):
            data[i] = part.values
            if n % 5 == 0 or n == len(jobs):
                print(f"  tide + inverse barometer {i[-1] + 1}/{t.size} epochs ({time.time() - t0:.0f} s)", flush=True)
    shift = out.values - data
    shift = shift[np.abs(shift) > 1e-3]                       # the feathered mask is ~1e-17, not 0, on grounded ice
    print(f"  tide + inverse barometer removed: rms {np.sqrt(np.mean(shift ** 2)):.2f} m over {shift.size} floating values", flush=True)
    out = out.copy(data=data)
    out.attrs.update(part.attrs)
    if P.shelf.mdt:
        out = apply_mdt_to_stack(out, mdt_path=R.DTU22_MDT_XYZ, bedmachine_mask_path=R.BEDMACHINE_NC)
    out = apply_geoid_to_stack(out, bedmachine_path=R.BEDMACHINE_NC)
    save_stack(out, P.stack(f"{a.tag}_corrected", a.res))
    print(f"wrote {P.stack(f'{a.tag}_corrected', a.res)} ({time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
