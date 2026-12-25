"""The Amundsen and Bellingshausen Sea ice shelves of the regional melt program (Pine Island runs in ``pig/``).

Each shelf is the union of named polygons in MEaSUREs ``IceShelf_Antarctica_v02`` plus a buffer for grounded control.
``velocity`` picks the product: ``ase_fused`` = the quarterly Amundsen Sea Embayment mosaics through PIG's Kalman/EOF
fusion, for the shelves they cover from 2015 on; ``measures`` = MEaSUREs' phase map for the rest (over Getz, Cosgrove and
Abbot the mosaics start in August 2019; from then on the two agree to 3-8 % in speed and 1-2 degrees).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

MAIN_DIR = Path("/wd2/projects/stereo_melt")
SHELVES_DIR = MAIN_DIR / "examples" / "shelves"
STRIPS_DIR = MAIN_DIR / "data" / "REMA" / "strips"          # 2 m, shared with the basin drivers (pig.config.STRIPS_DIR)
COARSE_STRIPS_DIR = MAIN_DIR / "data" / "REMA" / "strips_{res}m"           # the versions inside PGC's files (fetch_strips)
OUTLINES_SHP = MAIN_DIR / "data" / "shapefiles" / "IceShelf_Antarctica_v02.shp"
PARTS_DIR = MAIN_DIR / "data" / "shapefiles" / "shelf_parts"                # shelves too big for one stack (shelves.parts)
START_TIME, END_TIME = "2010-01-01", "2025-01-01"           # PIG's full-record window (PIG_END_TIME=2025-01-01)


@dataclass(frozen=True)
class Shelf:
    name: str                   # id for directories and tags
    title: str
    features: tuple[str, ...]   # NAME values in OUTLINES_SHP
    velocity: str               # "ase_fused" | "measures"
    buffer_km: float = 30.0
    window: tuple[str, str] = (START_TIME, END_TIME)
    aoi_file: Path | None = None              # polygon used as it is, for a sector that is no named shelf (features empty)
    strip_roots: tuple[tuple[Path, str], ...] = ()              # (ASP root, source_variant) of an existing study, best control first
    mdt: bool = True            # False south of 79 S, where DTU22 has no mean dynamic topography
    # Pixel of the strips (m). Heights from 16 m are as good as from 2 m (250 m means differ by a typical 0.01-0.1 m) and take 8 MB a strip instead of 450.
    # Aligned they are not: against ICESat-2, 71 Thwaites strips of 2010-2014 lie 14 m from their place as delivered, 25 m after pc_align at 2 m, 32 m at 16 m
    # (scratch/position16.py). So 16 m strips enter as delivered and the epoch graph solves their offsets and tilts (scripts/shelf_chain.sh).
    strip_res: int = 16
    sector: str = "ase"         # shelves of a sector share one store of ICESat-2 and one of CryoSat-2 points (config.ShelfPaths)
    # The firn model whose changes with time are in the shelf's own heights (blocks of 2 km, level and trend free; ICESat-2 | CryoSat-2, share of the variance that goes when they are taken out):
    # IMAU-FDM on Stange, Bach, George VI, Wilkins (7.6-30 | 4.8-24 %; GEMB 3.8-19 | 2.4-9) and Pine Island, GEMB on Getz, Abbot, Venable, Dotson and Crosson (.4-16 | 0.1-12 %; IMAU -9-8.5 | -3.5-7,
    # its swings two to three times too large). Thwaites and Cosgrove do not tell; there the choice is worth .1 Gt/yr. stokes_ensemble detail/feedback/firn_models/judge_new.py, 25 Dec 2026.
    firn_change: str = "imau"   # "imau" | "gemb" (shelves.firn_changes)
    # What those heights leave open about the air's trend over the years (m a year, sd): the slopes of three models' ups and downs on the shelf itself, times their trends, miss the chosen model's
    # trend by 2.5 cm a year (rms of 36 values: 18 shelves or parts, ICESat-2 and CryoSat-2; open_trend.py). None: the two models' difference (little snow falls on the Ross, .1 m a year against 1).
    firn_open: float | None = 0.025
    folder: str | None = None   # where its files go under examples/shelves (default: its name)
    parent: str | None = None   # the shelf this is a part of (shelves.parts); ``aoi_file`` is then the part's ice, without the buffer

    @property
    def root(self) -> Path:
        return SHELVES_DIR / (self.folder or self.name)

    @property
    def strips_dir(self) -> Path:
        return STRIPS_DIR if self.strip_res == 2 else Path(str(COARSE_STRIPS_DIR).format(res=self.strip_res))

    def outline(self):
        """Union of the shelf polygons (EPSG:3031)."""
        import geopandas as gpd
        from shapely.ops import unary_union
        if self.aoi_file is not None:
            return unary_union(gpd.read_file(self.aoi_file).to_crs(3031).geometry.values)
        g = gpd.read_file(OUTLINES_SHP).to_crs(3031)
        sel = g[g.NAME.isin(self.features)]
        missing = set(self.features) - set(sel.NAME)
        if missing:
            raise ValueError(f"{self.name}: {sorted(missing)} not in {OUTLINES_SHP.name}")
        return unary_union(sel.geometry.values)

    def aoi(self):
        """The outline buffered by ``buffer_km`` (grounded control upstream and alongside); ``aoi_file`` unbuffered."""
        return self.outline() if self.aoi_file is not None and self.parent is None else self.outline().buffer(self.buffer_km * 1e3)


SHELVES = {s.name: s for s in (
    Shelf("thwaites", "Thwaites", ("Thwaites",), "ase_fused"),
    Shelf("dotson_crosson", "Dotson and Crosson", ("Dotson", "Crosson"), "ase_fused", firn_change="gemb"),
    Shelf("getz", "Getz", ("Getz", "Getz_1", "Getz_2"), "measures", firn_change="gemb"),
    Shelf("cosgrove", "Cosgrove", ("Cosgrove",), "measures"),
    Shelf("abbot", "Abbot", ("Abbot", "Abbot_1", "Abbot_2", "Abbot_3", "Abbot_4", "Abbot_5", "Abbot_6"), "measures", firn_change="gemb"),
    Shelf("venable", "Venable", ("Venable", "Ferrigno", "Eltanin_Bay"), "measures", firn_change="gemb"),
    Shelf("stange", "Stange", ("Stange",), "measures"),
    Shelf("bach", "Bach", ("Bach",), "measures"),
    Shelf("george_vi", "George VI", ("George_VI",), "measures"),
    Shelf("wilkins", "Wilkins", ("Wilkins", "Brahms", "Verdi", "Mendelssohn"), "measures"),
    # Pine Island's strips, stack and graph are made in pig/; here only its melt in tiles (shelves.melt_tiles, folder shelves/pig)
    Shelf("pig", "Pine Island", ("Pine_Island",), "ase_fused", strip_res=2, sector="pig"),
    # the Ross Ice Shelf in front of Beardmore Glacier: strips aligned by the full-record study in examples/beardmore_shelf
    Shelf("beardmore_shelf", "Beardmore sector, Ross Ice Shelf", (), "measures", window=("2009-01-01", "2024-01-10"), strip_res=2, sector="beardmore",
          aoi_file=MAIN_DIR / "data" / "shapefiles" / "beardmore_shelf_stack_extent.shp", mdt=False, firn_open=None,
          strip_roots=tuple((MAIN_DIR / "examples" / "beardmore_shelf" / "data" / d, v) for d, v in
                            (("ASP", "is2cs2"), ("ASP_ctempoatm", "ctempoatm"), ("ASP_glas", "glas"), ("ASP_nocorr", "nocorr")))),
    # test of the method far from any grounded ice: 64 km around the J9 borehole, where the base freezes on at 2 cm a year (Zotikov et al., 1980)
    Shelf("ross_j9", "Ross Ice Shelf around J9", (), "measures", sector="ross_j9", aoi_file=MAIN_DIR / "data" / "shapefiles" / "ross_j9_box.shp", mdt=False, firn_open=None),
    # tests of the method against the melt that radar on the ice measured (Price et al., 2025): sites S1-S4 near the front, S20-S24 off the Whillans grounding line
    Shelf("ross_front", "Ross Ice Shelf near its front", (), "measures", sector="ross", aoi_file=MAIN_DIR / "data" / "shapefiles" / "ross_front_box.shp", mdt=False, firn_open=None),
    Shelf("ross_south", "Ross Ice Shelf off Whillans Ice Stream", (), "measures", sector="ross", aoi_file=MAIN_DIR / "data" / "shapefiles" / "ross_south_box.shp", mdt=False, firn_open=None),
    # the whole shelf from ICESat-2 and CryoSat-2 alone (no strips): in the box near the front that is as close to the radar's melt as the maps with DEMs
    Shelf("ross", "Ross Ice Shelf", ("Ross_West", "Ross_East"), "measures", buffer_km=15.0, sector="ross_all", mdt=False, firn_open=None),
)}

# the whole Ross in pieces of 200 km (shelves.ross_sectors writes their outlines), each a shelf of its own under shelves/ross/sectors
SHELVES |= {f.stem: Shelf(f.stem, f"Ross Ice Shelf, piece {f.stem[-2:]}", (), "measures", sector="ross_all", aoi_file=f, mdt=False, firn_open=None, folder=f"ross/sectors/{f.stem}")
            for f in sorted((MAIN_DIR / "data" / "shapefiles" / "ross_sectors").glob("ross_p??.shp"))}
SHELVES["ross_test"] = Shelf("ross_test", "Ross box near the front without its strips", (), "measures", sector="ross", aoi_file=SHELVES["ross_front"].aoi_file, mdt=False, firn_open=None,
                             folder="ross/sectors/ross_test")      # the same box as ross_front, for the chain of the pieces

SHELVES |= {f.stem: replace(p, name=f.stem, title=f"{p.title}, part {f.stem[-1]}", features=(), aoi_file=f, folder=f"{p.name}/parts/{f.stem}", parent=p.name)
            for f in sorted(PARTS_DIR.glob("*_p?.shp")) if (p := SHELVES[f.stem.rsplit("_p", 1)[0]])}


def get(name: str) -> Shelf:
    try:
        return SHELVES[name]
    except KeyError:
        raise SystemExit(f"unknown shelf {name!r}; known: {', '.join(SHELVES)}") from None
