import json
from dataclasses import dataclass, asdict
from datetime import date, timedelta

import numpy as np
from scipy import ndimage

from . import config as cfg
from .common import banana_mask, logger, read_coherence
from .hyp3 import pair_list

LOG = logger("events")
ORIGIN = date(2025, 1, 1)


@dataclass
class Parameters:
    k_sigma: float = 3.0
    min_pairs: int = 3
    gap: int = 2
    merge_pairs: int = 10
    envelope_fraction: float = 0.4
    max_event_fraction: float = 0.5
    min_area_ha: float = 1.0
    spatial_filter_m: float = 60.0
    stable_tolerance: float = 0.02


def load(looks=None, orbit=None):
    stack, times, transform, crs, profile = [], [], None, None, None
    for p in pair_list(looks, orbit, skip=1, dt_range=(5, 12)):
        import rasterio
        with rasterio.open(p["path"] / "coherence.tif") as d:
            transform, crs, profile = d.transform, d.crs, d.profile
        g = read_coherence(p["path"] / "coherence.tif")[0].astype("float32")
        stack.append(g)
        r, s = date.fromisoformat(p["ref"]), date.fromisoformat(p["sec"])
        times.append((r - ORIGIN).days + (s - r).days / 2)
    long_pairs = [read_coherence(p["path"] / "coherence.tif")[0].astype("float32")
                  for p in pair_list(looks, orbit, dt_range=(18, 10 ** 6))]
    return (np.array(stack), np.array(times), transform, crs, profile,
            np.array(long_pairs) if long_pairs else None)


def runs(b):
    d = np.diff(np.r_[0, b.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def noise_floor(stack, mask, long_pairs=None):
    if long_pairs is not None:
        return float(np.nanmedian(long_pairs[:, mask]))
    return float(np.nanpercentile(np.nanmedian(stack[:, mask], axis=0), 25))


def classify(stack, times, mask, pixel_size_m, floor, params=Parameters()):
    n, rows, cols = stack.shape
    k = int(round(params.spatial_filter_m / pixel_size_m))
    k = k if k >= 2 else 1
    smooth = ndimage.median_filter(np.nan_to_num(stack, nan=floor), size=(3, k, k), mode="nearest")
    stable = mask & (np.abs(np.median(smooth, axis=0) - floor) < params.stable_tolerance)
    sigma = float(np.std(smooth[:, stable] - floor))
    threshold = floor + params.k_sigma * sigma
    above = smooth > threshold
    fraction = above.mean(axis=0)
    above = ndimage.binary_closing(above, structure=np.ones((params.gap + 1, 1, 1), bool), border_value=0) | above
    label = np.zeros((rows, cols), "uint8")
    start = np.full((rows, cols), np.nan, "float32")
    duration = np.full((rows, cols), np.nan, "float32")
    excess = np.full((rows, cols), np.nan, "float32")
    label[mask & (fraction > params.max_event_fraction)] = 2
    candidates = mask & (fraction <= params.max_event_fraction) & (above.sum(0) >= params.min_pairs)
    for i, j in zip(*np.where(candidates)):
        envelopes = []
        for a, b in runs(above[:, i, j]):
            if envelopes and a - envelopes[-1][1] - 1 <= params.merge_pairs and \
                    above[envelopes[-1][0]:b + 1, i, j].mean() >= params.envelope_fraction:
                envelopes[-1] = (envelopes[-1][0], b)
            else:
                envelopes.append((a, b))
        envelopes = [(a, b) for a, b in envelopes if above[a:b + 1, i, j].sum() >= params.min_pairs]
        if not envelopes:
            continue
        a, b = max(envelopes, key=lambda e: above[e[0]:e[1] + 1, i, j].sum())
        label[i, j] = 1
        start[i, j] = times[a]
        duration[i, j] = times[b] - times[a] + 6
        excess[i, j] = float(np.max(smooth[a:b + 1, i, j]) - floor)
    return {"label": label, "start": start, "duration": duration, "excess": excess, "smooth": smooth,
            "floor": floor, "sigma": sigma, "threshold": threshold, "stable": stable}


def objects(result, times, transform, min_area_ha):
    pixel_ha = abs(transform.a * transform.e) / 1e4
    lab, count = ndimage.label(result["label"] == 1, structure=np.ones((3, 3)))
    ids, n = np.zeros(lab.shape, "int32"), 0
    for value in range(1, count + 1):
        m = lab == value
        if m.sum() * pixel_ha >= min_area_ha:
            n += 1
            ids[m] = n
    out = []
    last = ORIGIN + timedelta(days=int(times[-1]) - 6)
    for e in range(1, n + 1):
        m = ids == e
        s = float(np.nanmedian(result["start"][m]))
        d = float(np.nanmedian(result["duration"][m]))
        begin, end = ORIGIN + timedelta(days=int(s)), ORIGIN + timedelta(days=int(s + d))
        q1, q3 = np.nanpercentile(result["start"][m], (25, 75))
        out.append({"id": e, "start": str(begin), "end": str(end), "duration_d": round(d),
                    "start_iqr_d": round(float(q3 - q1)), "area_ha": round(m.sum() * pixel_ha, 2),
                    "excess_coherence": round(float(np.nanmedian(result["excess"][m])), 3),
                    "open_at_end": bool(end >= last), "mask": m})
    return out


def detect(looks=None, orbit=None, params=Parameters(), out_dir=None):
    import geopandas as gpd
    import rasterio
    from rasterio.features import shapes
    from shapely.geometry import shape
    from shapely.ops import unary_union
    out_dir = out_dir or cfg.events_dir(looks, orbit)
    out_dir.mkdir(parents=True, exist_ok=True)
    stack, times, transform, crs, profile, long_pairs = load(looks, orbit)
    mask = banana_mask(stack.shape[1:], transform, crs)
    floor = noise_floor(stack, mask, long_pairs)
    result = classify(stack, times, mask, abs(transform.a), floor, params)
    LOG.info(f"{len(stack)} pairs, floor {floor:.3f}, sigma {result['sigma']:.3f}, threshold {result['threshold']:.3f}")
    found = objects(result, times, transform, params.min_area_ha)
    rows, geoms = [], []
    for f in found:
        m = f.pop("mask")
        geoms.append(unary_union([shape(s) for s, _ in shapes(m.astype("uint8"), mask=m, transform=transform)]))
        rows.append(f)
    if rows:
        gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs=crs).sort_values("area_ha", ascending=False)
        gdf.to_crs(4326).to_file(out_dir / "events.geojson", driver="GeoJSON")
        gdf.to_file(out_dir / "events.gpkg", driver="GPKG")
    p = profile.copy()
    p.update(count=4, dtype="float32", nodata=np.nan, compress="deflate")
    with rasterio.open(out_dir / "pixels.tif", "w", **p) as d:
        d.write(np.stack([result["label"].astype("float32"), result["start"], result["duration"], result["excess"]]))
        for b, name in enumerate(["class (0 stable, 1 event, 2 persistent)", "start (days since 2025-01-01)",
                                  "duration (days)", "maximum coherence excess"], 1):
            d.set_band_description(b, name)
    label = result["label"]
    summary = {"pairs": int(len(stack)), "floor": floor, "sigma": result["sigma"], "threshold": result["threshold"],
               "pixel_ha": abs(transform.a * transform.e) / 1e4, "mask_pixels": int(mask.sum()),
               "stable_percent": float(100 * ((label == 0) & mask).sum() / mask.sum()),
               "event_percent": float(100 * (label == 1).sum() / mask.sum()),
               "persistent_percent": float(100 * (label == 2).sum() / mask.sum()),
               "events": len(rows), "event_area_ha": float(sum(r["area_ha"] for r in rows)),
               "parameters": asdict(params)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    LOG.info(f"{len(rows)} events of at least {params.min_area_ha} ha, {summary['event_area_ha']:.0f} ha in total")
    return rows, summary


if __name__ == "__main__":
    detect()
