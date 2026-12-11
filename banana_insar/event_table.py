import json

import numpy as np

from . import config as cfg
from .common import logger, rasterize_geoms, write_csv

LOG = logger("event_table")
OUT = cfg.OUTPUT / "event_table"


def run():
    import geopandas as gpd
    import rasterio
    main = cfg.events_dir(**cfg.MAIN_SERIES)
    e20 = gpd.read_file(main / "events.gpkg").sort_values("start").reset_index(drop=True)
    e40 = gpd.read_file(cfg.events_dir(**cfg.COARSE_SERIES) / "events.gpkg").to_crs(e20.crs)
    asc = gpd.read_file(cfg.events_dir(**cfg.ASCENDING_SERIES) / "events.gpkg").to_crs(e20.crs)
    with rasterio.open(main / "pixels.tif") as d:
        label, start, _, excess = d.read()
        transform = d.transform
    rows = []
    for k, e in e20.iterrows():
        m = rasterize_geoms([e.geometry], label.shape, transform) & (label == 1)
        x, s = excess[m], start[m]
        rows.append({"event": f"E{k + 1}", "start": e["start"], "end": e["end"], "duration_d": int(e["duration_d"]),
                     "area_ha": round(e["area_ha"], 1), "pixels": int(m.sum()),
                     "start_iqr_d": round(float(np.subtract(*np.nanpercentile(s, (75, 25))))),
                     "excess_median": round(float(np.nanmedian(x)), 2),
                     "excess_p25": round(float(np.nanpercentile(x, 25)), 2),
                     "excess_p75": round(float(np.nanpercentile(x, 75)), 2),
                     "ascending_fraction": round(float(asc.geometry.intersection(e.geometry).area.sum()
                                                       / e.geometry.area), 2),
                     "open_at_end": bool(e["open_at_end"]), "detector_id": int(e["id"])})
    write_csv(OUT / "events_20m.csv", rows)
    u20, u40 = e20.geometry.union_all(), e40.geometry.union_all()
    outside = u40.difference(u20)
    lone = [g for g in e40.geometry if not g.intersects(u20)]
    detector = json.loads((main / "summary.json").read_text(encoding="utf-8"))
    summary = {"mask_pixels_20m": detector["mask_pixels"], "event_pixels_20m": int((label == 1).sum()),
               "area_20m_ha": round(u20.area / 1e4, 1), "area_40m_ha": round(u40.area / 1e4, 1),
               "area_40m_inside_20m_ha": round(u40.intersection(u20).area / 1e4, 1),
               "area_40m_outside_20m_ha": round(outside.area / 1e4, 1),
               "area_40m_within_40m_of_20m_ha": round(outside.intersection(u20.buffer(40)).area / 1e4, 1),
               "events_40m_without_20m": len(lone), "area_events_40m_without_20m_ha": round(sum(g.area for g in lone) / 1e4, 1),
               "area_20m_outside_40m_ha": round(u20.difference(u40).area / 1e4, 1)}
    (OUT / "areas.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    LOG.info(summary)
    return rows


if __name__ == "__main__":
    run()
