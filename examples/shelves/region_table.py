"""The shelves of the Amundsen and Bellingshausen Seas in one table: area, melt of the layer transport graph, its noise, the published maps on the same cells, unseen heights.

    $PY -m shelves.region_table [--tag d16_imau] [--report]        # --report: run shelves.melt_report first for every shelf whose map is joined

Reads ``processed/<shelf>_melt_<tag>_layer_report.json``; shelves without one are left out. Beside the maps: the totals that Davison et al. (2023) give for each shelf by year (mean of 2011-2020 and their error). Writes ``shelves/results/region_table.{csv,md}``. Each cell counts for one shelf
(``melt_report.outline_of``). Melt is positive, in Gt/yr and m of ice a year.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

import pandas as pd

from stereo_melt.io.davison import load_davison_shelf_timeseries

from shelves import config
from shelves.registry import SHELVES_DIR

ORDER = ("pig", "thwaites", "dotson_crosson", "getz", "cosgrove", "abbot", "venable", "stange", "bach", "george_vi", "wilkins")
TAGS = {"pig": "all4acqr"}
THEIRS = {"Adusumilli 2020": "adusumilli", "Paolo 2023": "paolo", "Davison 2023": "davison"}
DAVISON = {"pig": ["Pine_Island"], "dotson_crosson": ["Dotson", "Crosson"], "george_vi": ["George_VI"], **{s: [s.capitalize()] for s in ("thwaites", "getz", "cosgrove", "abbot", "venable", "stange", "bach", "wilkins")}}


def davison_total(shelf: str) -> tuple[float, float, float]:
    """Mean of Davison et al.'s yearly totals 2011-2020 (Gt/yr, melt positive), their mean error, the area they count (km2)."""
    t = [load_davison_shelf_timeseries(n).query("dates_decimal < 2021") for n in DAVISON[shelf]]
    gt = [d.area_km2.iloc[0] * 917 / 1e6 for d in t]
    return (sum(d.bm_monthly.mean() * g for d, g in zip(t, gt)), sum((d.bm_monthly_errors.mean() * g) ** 2 for d, g in zip(t, gt)) ** 0.5, sum(d.area_km2.iloc[0] for d in t))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="d16_imau")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    rows = []
    for s in ORDER:
        P, tag = config.paths(s, None), TAGS.get(s, a.tag)
        stem = P.processed / f"{s}_melt_{tag}"
        if a.report and stem.with_name(f"{stem.name}_layer.npz").exists():
            subprocess.run([sys.executable, "-W", "ignore", "-m", "shelves.melt_report", "--shelf", s, "--tag", tag], check=True, stdout=subprocess.DEVNULL)
        f = stem.with_name(f"{stem.name}_layer_report.json")
        if not f.exists():
            continue
        r, c = json.loads(f.read_text()), json.loads(stem.with_suffix(".json").read_text())
        sets = list(c.get("parts", {s: c}).values())
        row = dict(shelf=P.shelf.title, km2=r["km2"], melt_gt=r["net"], melt_m_yr=1e12 * r["net"] / (918 * 1e6 * r["km2"]), freezing_gt=r["freezing"],
                   recipe=" + ".join(sorted({q["recipe"] for q in sets})), tiles=sum(len(q["tiles"]) for q in sets))
        e = stem.with_name(f"{stem.name}_layer_error.json")
        if e.exists():                                        # melt_error.py: error of the total; share of the ice where the melt is larger than twice its error
            e = json.loads(e.read_text())
            row.update(error_gt=e["total_error"]["all"], settled=1 - e["open"])
        n = r.get("noise", {})
        row.update(halves="{net_A:.1f} | {net_B:.1f}".format(**n) if n else "", noise_typical=n.get("typical"), noise_rms=n.get("rms"))
        for k, v in THEIRS.items():
            if k in r:
                row.update({f"{v}_km2": r[k]["km2"], f"{v}_ours_gt": r[k]["ours"], f"{v}_gt": r[k]["theirs"], f"{v}_r_4km": r[k].get("r_4km")})
        row["davison_outlines_ours_gt"] = sum(q["net"] for n, q in r["outlines"].items() if n in DAVISON[s])          # our melt on the outlines their yearly totals stand for
        row.update(zip(("davison_years_gt", "davison_years_error", "davison_years_km2"), davison_total(s)))
        for k in ("ctempo", "atm"):
            if f"unseen_{k}" in r:
                row[f"unseen_{k}_m"] = r[f"unseen_{k}"]["nmad"]
        rows.append(row)
    if not rows:
        print("no shelf has a report yet")
        return 0
    d = pd.DataFrame(rows)
    out = SHELVES_DIR / "results"
    out.mkdir(exist_ok=True)
    d.to_csv(out / "region_table.csv", index=False)
    show = lambda v: "" if v is None or v != v else f"{v:,.0f}" if isinstance(v, float) and abs(v) >= 1000 else f"{v:.2f}" if isinstance(v, float) else str(v)      # noqa: E731
    md = "| " + " | ".join(d.columns) + " |\n|" + "---|" * d.shape[1] + "\n" + "\n".join("| " + " | ".join(show(v) for v in r) + " |" for r in d.itertuples(index=False))
    (out / "region_table.md").write_text(md + "\n")
    print(d[["shelf", "km2", "melt_gt", *[c for c in ("error_gt", "settled") if c in d], "melt_m_yr", "halves", *[c for c in d.columns if c.endswith("_gt") and c not in ("melt_gt", "error_gt")]]].round(2).to_string(index=False))
    print(f"wrote {out / 'region_table.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
