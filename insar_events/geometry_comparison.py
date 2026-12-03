"""Agreement between descending (orbit 142) and ascending (orbit 48) detections at 40 m."""
import csv
import json
from datetime import date

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize

import config as cfg
from insar_events.common import from_days, get_logger

log = get_logger("geometries")
DESC = cfg.events_dir(142, "10x2")
ASC = cfg.events_dir(48, "10x2")


def run(min_ha=5.0):
    cfg.GEOMETRY_DIR.mkdir(parents=True, exist_ok=True)
    with rasterio.open(DESC / "pixels.tif") as d:
        tr, shape_ = d.transform, (d.height, d.width)
    de = gpd.read_file(DESC / "events.gpkg").to_crs(cfg.WORK_CRS)
    asc = gpd.read_file(ASC / "events.gpkg").to_crs(cfg.WORK_CRS)
    r_de = rasterize([(g, 1) for g in de.geometry], out_shape=shape_, transform=tr) == 1
    r_asc = rasterize([(g, 1) for g in asc.geometry], out_shape=shape_, transform=tr) == 1
    ha = tr.a ** 2 / 1e4
    summary = {"descending_ha": float(de.area_ha.sum()), "ascending_ha": float(asc.area_ha.sum()),
               "both_ha": round(float((r_de & r_asc).sum() * ha)),
               "descending_only_ha": round(float((r_de & ~r_asc).sum() * ha)),
               "ascending_only_ha": round(float((r_asc & ~r_de).sum() * ha)),
               "iou": float((r_de & r_asc).sum() / (r_de | r_asc).sum())}
    with rasterio.open(ASC / "pixels.tif") as d:
        asc_cls, asc_start = d.read(1), d.read(2)
    rows = []
    for _, e in de[de.area_ha >= min_ha].sort_values("area_ha", ascending=False).iterrows():
        m = rasterize([(e.geometry, 1)], out_shape=shape_, transform=tr) == 1
        hit = m & (asc_cls == 1)
        start_asc = from_days(np.nanmedian(asc_start[hit])) if hit.any() else None
        rows.append({"id": e["id"], "area_ha": e["area_ha"], "start": e["start"],
                     "overlap_pct": round(100 * float((m & r_asc).sum()) / m.sum(), 1),
                     "ascending_start": str(start_asc) if start_asc else "",
                     "start_difference_d": (start_asc - date.fromisoformat(e["start"])).days if start_asc else ""})
    with open(cfg.GEOMETRY_DIR / "event_overlap.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (cfg.GEOMETRY_DIR / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log.info(f"IoU {summary['iou']:.2f}, both {summary['both_ha']} ha, "
             f"descending only {summary['descending_only_ha']} ha, ascending only {summary['ascending_only_ha']} ha")
    return summary, rows
