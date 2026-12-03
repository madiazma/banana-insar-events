"""Management-event detector based on sustained coherence above the noise floor.

A standing banana plot is incoherent at C-band over 5 to 12 days, so its coherence stays at the
estimator noise floor. Canopy removal exposes soil or crop residue, which is coherent. The detector
flags, pixel by pixel, sustained runs above the floor and groups them into events.
"""
import json
from datetime import date

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes
from scipy import ndimage
from shapely.geometry import shape
from shapely.ops import unary_union

import config as cfg
from insar_events.common import banana_mask, days, from_days, get_logger, read_band, read_pairs

log = get_logger("events")


def load(series=None):
    """Consecutive 5–12 day coherence stack, pair mid-times and the long pairs used for the noise floor."""
    series = series or cfg.SERIES_DIR
    rows = sorted((p for p in read_pairs(series)
                   if p["step"] == "1" and cfg.MIN_DT <= int(p["dt"]) <= cfg.MAX_DT), key=lambda p: p["ref"])
    stack, t = [], []
    for p in rows:
        a, tr, crs, profile = read_band(p["dir"] + "/coherence.tif")
        a[(a <= 0) | ~np.isfinite(a)] = np.nan
        stack.append(a)
        r, s = date.fromisoformat(p["ref"]), date.fromisoformat(p["sec"])
        t.append(days(p["ref"]) + (s - r).days / 2)
    long_pairs = []
    for p in read_pairs(series):
        if int(p["dt"]) >= cfg.LONG_DT:
            with rasterio.open(p["dir"] + "/coherence.tif") as d:
                long_pairs.append(d.read(1).astype("float32"))
    return (np.array(stack), np.array(t), profile, tr, crs,
            np.array(long_pairs) if long_pairs else None)


def runs(b):
    """Runs of True in a boolean vector as inclusive (start, end) index pairs."""
    d = np.diff(np.r_[0, b.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def detect(series=None, out=None):
    series, out = series or cfg.SERIES_DIR, out or cfg.EVENTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    G, t, profile, tr, crs, long_pairs = load(series)
    n, rows_, cols_ = G.shape
    m = banana_mask((rows_, cols_), tr, crs)
    floor = (float(np.nanmedian(long_pairs[:, m])) if long_pairs is not None
             else float(np.nanpercentile(np.nanmedian(G[:, m], axis=0), 25)))
    k = int(round(cfg.SPATIAL_FILTER_M / abs(tr.a)))
    k = k if k >= 2 else 1
    Gs = ndimage.median_filter(np.nan_to_num(G, nan=floor), size=(3, k, k), mode="nearest")
    stable = m & (np.abs(np.median(Gs, axis=0) - floor) < 0.02)
    sigma = float(np.std(Gs[:, stable] - floor))
    threshold = floor + cfg.K_SIGMA * sigma
    log.info(f"{n} pairs, grid {rows_}x{cols_}, floor {floor:.3f}, sigma {sigma:.3f}, threshold {threshold:.3f}")

    high = Gs > threshold
    frac = high.mean(axis=0)
    high = ndimage.binary_closing(high, structure=np.ones((cfg.GAP_PAIRS + 1, 1, 1), bool), border_value=0) | high
    cls = np.zeros((rows_, cols_), "uint8")
    start = np.full((rows_, cols_), np.nan, "float32")
    duration = np.full((rows_, cols_), np.nan, "float32")
    excess = np.full((rows_, cols_), np.nan, "float32")
    cls[m & (frac > cfg.MAX_EVENT_FRACTION)] = 2
    for i, j in zip(*np.where(m & (frac <= cfg.MAX_EVENT_FRACTION) & (high.sum(0) >= cfg.MIN_PAIRS))):
        env = []
        for a, b in runs(high[:, i, j]):
            if env and a - env[-1][1] - 1 <= cfg.MERGE_PAIRS and \
                    high[env[-1][0]:b + 1, i, j].mean() >= cfg.ENVELOPE_FRACTION:
                env[-1] = (env[-1][0], b)
            else:
                env.append((a, b))
        env = [(a, b) for a, b in env if high[a:b + 1, i, j].sum() >= cfg.MIN_PAIRS]
        if not env:
            continue
        a, b = max(env, key=lambda x: high[x[0]:x[1] + 1, i, j].sum())
        cls[i, j] = 1
        start[i, j] = t[a]
        duration[i, j] = t[b] - t[a] + 6
        excess[i, j] = float(np.max(Gs[a:b + 1, i, j]) - floor)

    pix_ha = abs(tr.a * tr.e) / 1e4
    lab, nl = ndimage.label(cls == 1, structure=np.ones((3, 3)))
    ids, nid = np.zeros((rows_, cols_), "int32"), 0
    for lbl in range(1, nl + 1):
        mm = lab == lbl
        if mm.sum() * pix_ha >= cfg.MIN_AREA_HA:
            nid += 1
            ids[mm] = nid
    records, geoms = [], []
    for e in range(1, nid + 1):
        mm = ids == e
        geoms.append(unary_union([shape(s) for s, _ in shapes(mm.astype("uint8"), mask=mm, transform=tr)]))
        s0, d0 = float(np.nanmedian(start[mm])), float(np.nanmedian(duration[mm]))
        q1, q3 = np.nanpercentile(start[mm], (25, 75))
        end = from_days(s0 + d0)
        records.append({"id": e, "start": str(from_days(s0)), "end": str(end), "duration_d": round(d0),
                        "start_spread_d": round(float(q3 - q1)), "area_ha": round(mm.sum() * pix_ha, 2),
                        "coherence_excess": round(float(np.nanmedian(excess[mm])), 3),
                        "open_at_end": bool(end >= from_days(t[-1] - 6))})
    if records:
        gdf = gpd.GeoDataFrame(records, geometry=geoms, crs=crs).sort_values("area_ha", ascending=False)
        gdf.to_file(out / "events.gpkg", driver="GPKG")
        gdf.to_crs(4326).to_file(out / "events.geojson", driver="GeoJSON")
    else:
        gdf = gpd.GeoDataFrame(columns=["id"], geometry=[], crs=crs)
    p = profile.copy()
    p.update(count=4, dtype="float32", nodata=np.nan, compress="deflate")
    with rasterio.open(out / "pixels.tif", "w", **p) as d:
        d.write(np.stack([cls.astype("float32"), start, duration, excess]))
        for band, name in enumerate(["class (0 stable, 1 event, 2 persistent)",
                                     f"start (days since {cfg.TIME_ORIGIN})", "duration (days)",
                                     "maximum coherence excess"], 1):
            d.set_band_description(band, name)
    summary = {"pairs": int(n), "noise_floor": floor, "sigma": sigma, "threshold": threshold, "pixel_ha": pix_ha,
               "stable_pct": float(100 * ((cls == 0) & m).sum() / m.sum()),
               "event_pct": float(100 * (cls == 1).sum() / m.sum()),
               "persistent_pct": float(100 * (cls == 2).sum() / m.sum()),
               "n_events": len(records), "event_area_ha": float(sum(r["area_ha"] for r in records))}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log.info(f"{len(records)} events of at least {cfg.MIN_AREA_HA} ha, {summary['event_area_ha']:.0f} ha in total")
    return gdf, summary
