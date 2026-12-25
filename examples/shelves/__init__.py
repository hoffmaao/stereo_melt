"""Regional driver: the PIG best-stack chain for every Amundsen and Bellingshausen Sea ice shelf.

One record per shelf in :mod:`shelves.registry`; every stage takes ``--shelf NAME`` (run from ``examples/``)::

    $PY -m shelves.fetch_strips --shelf thwaites --workers 6

Per-shelf outputs live under ``examples/shelves/<name>/`` (data, processed, results, logs); raw REMA strips go to the
workspace-wide strip folder shared with the basin drivers, so a strip two shelves see is downloaded once.
"""
