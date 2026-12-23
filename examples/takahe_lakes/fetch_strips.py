"""Crop the REMA 2 m strips to the box, keeping matched, cloud-free pixels.

    python -m takahe_lakes.fetch_strips
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from osgeo import gdal

from takahe_lakes import config

gdal.UseExceptions()
for k, v in {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "5",
             "GDAL_HTTP_RETRY_DELAY": "2", "GDAL_CACHEMAX": "512"}.items():
    gdal.SetConfigOption(k, v)
SPEED = ("/vsicurl/https://its-live-data.s3.amazonaws.com/velocity_mosaic/v2/"
         "static/cog/ITS_LIVE_velocity_120m_RGI19A_0000_v02_v.tif")


def crop(url, res=None, alg=None):
    """A strip raster over the box, on its own 2 m grid or at res (m)."""
    x0, y0, x1, y1 = config.AOI
    src = gdal.Open("/vsicurl/" + url)
    g = src.GetGeoTransform()
    bx0, bx1 = max(x0, g[0]), min(x1, g[0] + g[1] * src.RasterXSize)
    by1, by0 = min(y1, g[3]), max(y0, g[3] + g[5] * src.RasterYSize)
    if bx1 - bx0 < 1000 or by1 - by0 < 1000:
        return None
    kw = {"xRes": res, "yRes": res, "resampleAlg": alg} if res else {}
    return gdal.Translate("", src, format="MEM", projWin=(bx0, by1, bx1, by0), **kw)


def one(s):
    out = config.STRIPS_DIR / (s["id"] + ".tif")
    if out.exists():
        return s["id"], "cached"
    try:
        low = crop(s["dem"], 200.0, "nearest")
        if low is None:
            return s["id"], "outside"
        area = (low.ReadAsArray() > -9000).sum() * 0.04
        if area < config.MIN_AREA_KM2:
            return s["id"], "%.0f km2 only" % area
        dem = crop(s["dem"])
        z = dem.ReadAsArray()
        bit = crop(s["bitmask"]).ReadAsArray()
        tag = crop(s["dem"].replace("_dem.tif", "_matchtag.tif")).ReadAsArray()
        good = (z > -9000) & np.isin(bit, (0, 2)) & (tag == 1)
        if good.sum() * 4e-6 < config.MIN_AREA_KM2:
            return s["id"], "%.0f km2 clear only" % (good.sum() * 4e-6)
        z[~good] = -9999
        band = dem.GetRasterBand(1)
        band.WriteArray(z)
        band.SetNoDataValue(-9999)
        tmp = str(out) + ".part"
        gdal.Translate(tmp, dem, format="GTiff", creationOptions=[
            "COMPRESS=LZW", "PREDICTOR=3", "TILED=YES", "BIGTIFF=IF_SAFER"])
        (config.STRIPS_DIR / (s["id"] + ".tif.part")).rename(out)
        return s["id"], "kept %.0f km2" % (good.sum() * 4e-6)
    except Exception as e:
        return s["id"], "failed: %r" % e


def main():
    config.STRIPS_DIR.mkdir(parents=True, exist_ok=True)
    if not config.SPEED_TIF.exists():
        x0, y0, x1, y1 = config.AOI
        gdal.Translate(str(config.SPEED_TIF), SPEED,
                       projWin=(x0 - 1e3, y1 + 1e3, x1 + 1e3, y0 - 1e3))
    strips = json.loads(config.INVENTORY.read_text())["strips"]
    strips = [s for s in strips if s["date"] >= config.START]
    with ProcessPoolExecutor(24) as pool:
        for r in pool.map(one, strips):
            if r[1] != "outside":
                print(*r, flush=True)
    print("FETCH_DONE")


if __name__ == "__main__":
    main()
