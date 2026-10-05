r"""``--dem-id`` selection shared by the per-strip batch drivers (control caches + align).

``--dem-id`` takes one or more dem_ids, and ``@FILE`` (argparse
``fromfile_prefix_chars``) reads them one per line, so a batch of newly
downloaded strips can be cached and aligned without touching the rest of the
strip directory. A single id behaves as before.
"""
from __future__ import annotations

FROMFILE_PREFIX = "@"


def add_dem_id_argument(parser) -> None:
    r"""Add ``--dem-id DEM_ID [DEM_ID ...]`` to ``parser``."""
    parser.add_argument("--dem-id", nargs="+", default=None, metavar="DEM_ID",
                        help="Process only these strips (dem_ids); @FILE reads them one per line.")


def select_dem_ids(todo, dem_ids, where: str = "window"):
    r"""Keep the ``(path, time)`` entries of ``todo`` whose stem is in ``dem_ids``.

    ``None`` keeps everything. Requested ids missing from ``todo`` are
    reported; when none is present it is an error, as for a single
    ``--dem-id`` before.
    """
    if dem_ids is None:
        return todo
    want = {dem_ids} if isinstance(dem_ids, str) else set(dem_ids)
    kept = [(p, t) for p, t in todo if p.stem in want]
    if not kept:
        raise SystemExit(f"--dem-id: none of the {len(want)} requested strips is in the {where}")
    missing = sorted(want - {p.stem for p, _ in kept})
    if missing:
        print(f"--dem-id: {len(missing)} of {len(want)} requested strips not in the {where}: "
              + ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else ""))
    return kept
