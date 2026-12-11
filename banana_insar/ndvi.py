import json
from datetime import date, timedelta

import numpy as np

from . import config as cfg
from .common import banana_mask, logger, rasterize_geoms, write_csv
from .sentinel2 import SHAPE, TRANSFORM, load, ndvi

LOG = logger("ndvi")
OUT = cfg.OUTPUT / "ndvi"
DROP = -0.10


class Context:
    def __init__(self):
        import rasterio
        from rasterio.warp import Resampling, reproject
        dates, cube = load()
        self.dates = np.array([date.fromisoformat(d) for d in dates])
        self.ndvi = ndvi(cube)
        label = np.full(SHAPE, np.nan, "float32")
        with rasterio.open(cfg.events_dir(**cfg.MAIN_SERIES) / "pixels.tif") as d:
            reproject(d.read(1), label, src_transform=d.transform, src_crs=d.crs, dst_transform=TRANSFORM,
                      dst_crs=d.crs, resampling=Resampling.nearest)
            self.crs = d.crs
        self.stable = banana_mask(SHAPE, TRANSFORM, self.crs) & (label == 0)


def response(ctx, geometry, start, end):
    inside = rasterize_geoms([geometry], SHAPE, TRANSFORM)
    ring = rasterize_geoms([geometry.buffer(400)], SHAPE, TRANSFORM) & \
        ~rasterize_geoms([geometry.buffer(100)], SHAPE, TRANSFORM) & ctx.stable
    series = []
    for k, d in enumerate(ctx.dates):
        v, r = ctx.ndvi[k][inside], ctx.ndvi[k][ring]
        ok, okr = np.isfinite(v), np.isfinite(r)
        if ok.mean() >= 0.5 and okr.mean() >= 0.5:
            series.append((d, float(np.median(v[ok])), float(np.median(r[okr]))))
    before = [e - a for d, e, a in series if start - timedelta(180) <= d < start]
    during = [e - a for d, e, a in series if start <= d <= end + timedelta(30)]
    if not (before and during):
        return series, np.nan, np.nan, len(before), len(during)
    return (series, float(np.median(during) - np.median(before)), float(min(during) - np.median(before)),
            len(before), len(during))


def evaluate(ctx, gpkg):
    import geopandas as gpd
    rows = []
    for _, e in gpd.read_file(gpkg).to_crs(ctx.crs).iterrows():
        series, d_median, d_min, n_before, n_during = response(ctx, e.geometry, date.fromisoformat(e["start"]),
                                                               date.fromisoformat(e["end"]))
        rows.append({"id": int(e["id"]), "start": e["start"], "end": e["end"], "area_ha": float(e["area_ha"]),
                     "excess_coherence": float(e["excess_coherence"]), "dndvi_median": d_median,
                     "dndvi_minimum": d_min, "n_before": n_before, "n_during": n_during, "series": series})
    return rows


def summary(rows):
    ok = [r for r in rows if np.isfinite(r["dndvi_minimum"])]
    drop = [r for r in ok if r["dndvi_minimum"] <= DROP]
    return {"events": len(rows), "area_ha": round(sum(r["area_ha"] for r in rows), 1), "evaluable": len(ok),
            "with_ndvi_drop": len(drop),
            "area_fraction_with_drop": round(sum(r["area_ha"] for r in drop) / max(sum(r["area_ha"] for r in ok), 1e-9), 3)}


def run():
    ctx = Context()
    base = evaluate(ctx, cfg.events_dir(**cfg.MAIN_SERIES) / "events.gpkg")
    write_csv(OUT / "ndvi_events.csv", [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                                         if k != "series"} for r in base])
    (OUT / "series.json").write_text(json.dumps({str(r["id"]): [(str(a), b, c) for a, b, c in r["series"]]
                                                 for r in base}), encoding="utf-8")
    LOG.info(f"Main series: {summary(base)}")
    rows = []
    for folder in sorted((cfg.OUTPUT / "sensitivity").glob("k*_m*")):
        if (folder / "events.gpkg").exists():
            k, m = folder.name[1:].split("_m")
            rows.append({"k": float(k), "min_pairs": int(m), **summary(evaluate(ctx, folder / "events.gpkg"))})
    if rows:
        write_csv(OUT / "sensitivity_ndvi.csv", rows)
    return base


if __name__ == "__main__":
    run()
