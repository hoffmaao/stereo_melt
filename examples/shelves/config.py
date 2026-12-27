"""Paths and recipe constants of the regional driver.

Shared inputs and the control-filter constants are Pine Island's (:mod:`pig.config`), so both drivers run one recipe;
what differs per shelf is where things go. :func:`paths` gives a shelf's folders, by default under
``examples/shelves/<name>/``; ``--root DIR`` on any stage puts all of them under ``DIR`` instead (tests).

``ERAS`` holds the production alignment flags of ``pig/scripts/align_ground_strips.sh``: CryoTEMPO, ATM and LVIS before
ICESat-2, ICESat-2 added from 2018-10-13, no airborne lidar in 2024. All eras of a shelf share one ASP root, which also
holds the control caches; strips that end without a usable alignment go to ``ASP_nocorr`` (:mod:`shelves.ingest_nocorr`).
"""
from __future__ import annotations

import argparse
import multiprocessing
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from pig import config as recipe
from shelves.registry import END_TIME, START_TIME, STRIPS_DIR, Shelf, get

FRESH = multiprocessing.get_context("forkserver")            # workers that start clean: a forked HDF5 library crashes at random
MIN_FREE_GB = 500.0                                          # no stage starts new output below this
CRYOTEMPO_GRANULES = recipe.DATA_DIR / "CS2" / "tempo_li"
CRYOTEMPO_INDEX = recipe.DATA_DIR / "CS2" / "tempo_li_bounds.csv"
CRYOTEMPO_STORE = recipe.DATA_DIR / "CS2" / "tempo_li_shelves" # its points over the Amundsen and Bellingshausen shelves, by month
CS2_HDRS = recipe.DATA_DIR / "CS2" / "hdrs"
EOLIS_DIR = recipe.DATA_DIR / "EOLIS"                        # CryoSat-2 swath tiles, shared by the shelves
ATL06_STORE = recipe.DATA_DIR / "IS2" / "atl06"              # ICESat-2 segments over those shelves; other sectors: ShelfPaths
AIRBORNE_GRANULES = {"atm": recipe.DATA_DIR / "ATM" / "granules", "lvis": recipe.DATA_DIR / "LVIS" / "granules"}


@dataclass(frozen=True)
class Era:
    start: str
    end: str                # exclusive
    control: str            # align_strips --control
    airborne: bool          # ATM + LVIS attached

    def sources(self) -> tuple[str, ...]:
        """Control caches the era's alignment reads."""
        return (("is2",) if "is2" in self.control else ()) + ("cryotempo",) + (("atm", "lvis") if self.airborne else ())


ERAS = {"preis2": Era(START_TIME, "2018-10-13", "cs2", True),
        "is2era": Era("2018-10-13", "2024-01-10", "is2+cs2", True),
        "2024": Era("2024-01-10", END_TIME, "is2+cs2", False)}


@dataclass(frozen=True)
class ShelfPaths:
    shelf: Shelf
    root: Path

    @property
    def strips_dir(self) -> Path:                            # raw strips at the shelf's pixel size
        return self.shelf.strips_dir

    @property
    def atl06_store(self) -> Path:                           # ICESat-2 segments of the shelf's sector (shelves.fetch_atl06)
        return ATL06_STORE if self.shelf.sector == "ase" else ATL06_STORE.with_name(f"atl06_{self.shelf.sector}")

    @property
    def cryotempo_store(self) -> Path:                       # CryoSat-2 points of the sector, by month (shelves.store_cryotempo)
        return CRYOTEMPO_STORE if self.shelf.sector == "ase" else CRYOTEMPO_STORE.with_name(f"tempo_li_{self.shelf.sector}")

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def asp_root(self) -> Path:                              # control caches + aligned strips
        return self.data / "ASP"

    @property
    def nocorr_root(self) -> Path:                           # strips without a usable alignment
        return self.data / "ASP_nocorr"

    @property
    def mosaic_dir(self) -> Path:                            # REMA mosaic tiles that give the rock control
        return self.data / "rema_mosaic"

    @property
    def era5_nc(self) -> Path:                               # hourly surface pressure at the AOI centroid
        return self.data / "climate" / f"era5_pressure_{'_'.join(self.shelf.window)}.nc"

    @property
    def aoi_shp(self) -> Path:
        return self.data / f"{self.shelf.name}_aoi.shp"

    @property
    def processed(self) -> Path:
        return self.root / "processed"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def figures(self) -> Path:
        return self.root / "figures"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def sources(self) -> list[tuple[Path, str]]:
        """Aligned-strip folders in precedence order, with the ``source_variant`` each gives the stack."""
        if self.shelf.strip_roots:
            return [(Path(d) / "asp_aligned", v) for d, v in self.shelf.strip_roots]
        return [(self.asp_root / "asp_aligned", "aligned"), (self.nocorr_root / "asp_aligned", "nocorr")]

    def stack(self, tag: str, res: int = 250, kind: str = "stack", window: str | None = None) -> Path:
        """``processed/<shelf>_<kind>_<res>m_<tag>_<window>.nc`` (default window: the shelf's)."""
        return self.processed / f"{self.shelf.name}_{kind}_{res}m_{tag}_{window or '_'.join(self.shelf.window)}.nc"

    def ensure(self) -> "ShelfPaths":
        """Create the folders and the AOI shapefile (the registry's outline + buffer)."""
        import geopandas as gpd
        for d in (self.asp_root / "asp_aligned", self.mosaic_dir, self.era5_nc.parent, self.processed, self.results,
                  self.figures, self.logs):
            d.mkdir(parents=True, exist_ok=True)
        aoi = self.shelf.aoi()
        if not self.aoi_shp.exists():
            gpd.GeoDataFrame({"NAME": [self.shelf.name]}, geometry=[aoi], crs="EPSG:3031").to_file(self.aoi_shp)
        elif gpd.read_file(self.aoi_shp).geometry.iloc[0].symmetric_difference(aoi).area > 1e6:
            raise SystemExit(f"{self.aoi_shp} differs from the registry's outline + buffer: move it away first")
        return self

    def catalog(self) -> pd.DataFrame:
        """The shelf's strips (``fetch_strips`` listing), with the id each has on disk, date and era."""
        from stereo_melt.io.rema import strip_pair_seg
        c = pd.read_csv(self.shelf.root / "strips_catalog.csv")
        files = strip_files(self.strips_dir)
        c["dem_id"] = c.dem_id.map(lambda d: files.get(strip_pair_seg(d)))
        c = c[c.dem_id.notna()].copy()
        day = pd.to_datetime(c.dem_id.str.extract(r"_(\d{8})_")[0])
        c["era"] = ""
        for name, e in ERAS.items():
            c.loc[(day >= e.start) & (day < e.end), "era"] = name
        return c.sort_values(["acqdate", "dem_id"]).reset_index(drop=True)


def strip_files(folder: Path = STRIPS_DIR) -> dict:
    """(pair, segment) -> dem_id on disk; 2024 catalog ids and file names differ in ``_lsf``."""
    from stereo_melt.io.rema import strip_pair_seg
    with os.scandir(folder) as it:
        return {strip_pair_seg(e.name): e.name[:-4] for e in it if e.name.startswith("SETSM_") and e.name.endswith(".tif")
                and not e.name.endswith(("_matchtag.tif", "_bitmask.tif"))}


def paths(name: str, root=None) -> ShelfPaths:
    shelf = get(name)
    return ShelfPaths(shelf, Path(root).resolve() if root else shelf.root).ensure()


def shelf_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--shelf", required=True, help="shelf name (shelves.registry)")
    parser.add_argument("--root", default=None, help="write under this folder instead of examples/shelves/<shelf>")
    return parser


def select(ids, lane: str | None):
    """``--lane I/N``: every N-th id starting at I, to split a serial stage over N processes."""
    if lane is None:
        return list(ids)
    i, n = map(int, lane.split("/"))
    if not 0 <= i < n:
        raise SystemExit(f"--lane {lane}: need 0 <= I < N")
    return list(ids)[i::n]


__all__ = ["AIRBORNE_GRANULES", "ATL06_STORE", "CRYOTEMPO_GRANULES", "CRYOTEMPO_INDEX", "CRYOTEMPO_STORE", "CS2_HDRS", "END_TIME", "EOLIS_DIR", "ERAS", "Era",
           "MIN_FREE_GB", "START_TIME", "STRIPS_DIR", "ShelfPaths", "paths", "recipe", "select", "shelf_arguments",
           "strip_files"]
