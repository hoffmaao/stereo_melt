"""Takahe shear-margin lakes: the repeat-DEM stack over subglacial lake 11.

Every strip that covers part of a 50 km box around the lake is stacked, not
only those over the lake: the ice around it ties the strips together. All of
the box is grounded, so tide, IBE and MDT do not apply, and the geoid, one
static field, would drop out of every height change.

Only strips that ICESat-2 can control are used: from a year before its first
pass over the box (22 October 2018) on.

Set TAKAHE_LAKES_ROOT to the folder that holds control/ and the products.
"""
import os
from pathlib import Path

ROOT = Path(os.environ["TAKAHE_LAKES_ROOT"])
CONTROL = ROOT / "control"
STRIPS_DIR = ROOT / "strips"
ASP_IS2 = ROOT / "ASP"                      # aligned to ICESat-2
PROCESSED = ROOT / "processed"
FIGURES = ROOT / "figures"

INVENTORY = CONTROL / "strips_inventory_sys.json"   # REMA s2s041 strips
IS2_NPZ = CONTROL / "l11_is2_hoffmaao.npz"          # ATL06, x y h t date r
LAKES_NPZ = CONTROL / "l11_sys_hoffmaao.npz"        # lake outlines, 500 m
SPEED_TIF = CONTROL / "speed_120m.tif"              # ITS_LIVE v2, m/yr

START = "2017-10-22"                        # a year before the first ATL06
LAKE = 11
CENTRE = (-1440e3, -543e3)
HALF = 25e3
AOI = (CENTRE[0] - HALF, CENTRE[1] - HALF, CENTRE[0] + HALF, CENTRE[1] + HALF)
RES = 25.0                                  # m, the stack
FIT_RES = 100.0                             # m, the grid of the tilt fit
MIN_AREA_KM2 = 100.0                        # of valid DEM inside the box

LAKE_BUFFER_M = 2000.0                      # kept out of control and tilt fit
IS2_TIME_WINDOW_DAYS = 365
IS2_DISPLACEMENT_BUDGET_M = 10.0            # speed x |time apart|, as PIG
MIN_CONTROL = 200                           # ATL06 points under a strip
MIN_WIDTH_M = 10000.0                       # spread needed to fit slopes

BAD_STRIPS: tuple[str, ...] = ()
