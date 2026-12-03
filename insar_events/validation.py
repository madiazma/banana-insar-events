"""Independent optical check of the main event with Sentinel-2 L2A (Earth Search STAC).

For each date with at least half of the event cloud-free (SCL mask), the median NDVI of the event is
compared with that of the surrounding stable banana. The share of pixels with a lime-like signature
(bright, spectrally flat visible reflectance and low NDVI) is also reported. Optical data are not used
by the detector.
"""
import collections
import csv
import json
import urllib.request

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

import config as cfg
from insar_events.common import banana_mask, get_logger

log = get_logger("validation")
EVENTS = cfg.events_dir(142, "5x1")
BAD_SCL = [0, 1, 3, 8, 9, 10]
BANDS = ("blue", "green", "red", "nir")


def _search(geometry, start, end):
    q = {"collections": ["sentinel-2-l2a"], "intersects": geometry, "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
         "limit": 300, "query": {"eo:cloud_cover": {"lt": 70}}}
    req = urllib.request.Request(f"{cfg.S2_STAC}/search", data=json.dumps(q).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": cfg.USER_AGENT})
    by_date = collections.defaultdict(list)
    for f in json.load(urllib.request.urlopen(req, timeout=120))["features"]:
        by_date[f["properties"]["datetime"][:10]].append(f)
    return by_date


def _read(item, band, shape_, tr, resampling):
    with rasterio.Env(GDAL_HTTP_USERAGENT=cfg.USER_AGENT, AWS_NO_SIGN_REQUEST="YES"), \
            rasterio.open(item["assets"][band]["href"]) as d:
        out = np.zeros(shape_, "float32")
        reproject(rasterio.band(d, 1), out, dst_transform=tr, dst_crs=cfg.WORK_CRS, resampling=resampling, dst_nodata=0)
    return out


def run(pad=800.0, ring=(80.0, 400.0)):
    cfg.VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    ev = gpd.read_file(EVENTS / "events.gpkg").to_crs(cfg.WORK_CRS).sort_values("area_ha", ascending=False)
    main, others = ev.geometry.iloc[0], ev.geometry.iloc[1:]
    x0, y0, x1, y1 = main.bounds
    tr = from_origin(np.floor(x0 - pad), np.ceil(y1 + pad), 10, 10)
    shape_ = (int((y1 - y0 + 2 * pad) / 10) + 1, int((x1 - x0 + 2 * pad) / 10) + 1)
    m_event = rasterize([(main, 1)], out_shape=shape_, transform=tr) == 1
    m_ring = rasterize([(main.buffer(ring[1]).difference(main.buffer(ring[0])), 1)], out_shape=shape_, transform=tr) == 1
    m_other = (rasterize([(g, 1) for g in others], out_shape=shape_, transform=tr) == 1) if len(others) else False
    m_stable = m_ring & banana_mask(shape_, tr, cfg.WORK_CRS) & ~m_other
    geometry = json.loads(gpd.GeoSeries([main], crs=cfg.WORK_CRS).to_crs(4326).to_json())["features"][0]["geometry"]
    rows = []
    for day, items in sorted(_search(geometry, cfg.SERIES_START, cfg.SERIES_END).items()):
        B, clear = {b: np.full(shape_, np.nan, "float32") for b in BANDS}, np.zeros(shape_, bool)
        for it in items:
            try:
                scl = _read(it, "scl", shape_, tr, Resampling.nearest)
                ok = ~np.isin(scl, BAD_SCL) & (scl > 0) & ~clear
                raw = {b: _read(it, b, shape_, tr, Resampling.bilinear) for b in BANDS}
            except Exception as e:
                log.warning(f"{it['id']}: {type(e).__name__}")
                continue
            if not ok.any():
                continue
            offset = 1000.0 if np.percentile(raw["red"][ok], 0.5) > 900 else 0.0
            for b in BANDS:
                B[b][ok] = (raw[b][ok] - offset) / 1e4
            clear |= ok
        if clear[m_event].mean() < cfg.S2_MIN_CLEAR:
            continue
        ndvi = (B["nir"] - B["red"]) / (B["nir"] + B["red"] + 1e-6)
        bright = (B["blue"] + B["green"] + B["red"]) / 3
        lime = (B["blue"] > 0.15) & (bright > 0.18) & (ndvi < 0.3) & (np.abs(B["red"] - B["blue"]) < 0.06)
        e, s = m_event & clear, m_stable & clear
        rows.append({"date": day, "clear_fraction": round(float(clear[m_event].mean()), 2),
                     "ndvi_event": float(np.nanmedian(ndvi[e])),
                     "ndvi_stable": float(np.nanmedian(ndvi[s])) if s.any() else np.nan,
                     "blue_event": float(np.nanmedian(B["blue"][e])),
                     "lime_pct_event": float(100 * lime[e].mean()),
                     "lime_pct_stable": float(100 * lime[s].mean()) if s.any() else np.nan})
        log.info(f"{day}: NDVI event {rows[-1]['ndvi_event']:.2f}, stable {rows[-1]['ndvi_stable']:.2f}")
    with open(cfg.VALIDATION_DIR / "sentinel2_main_event.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows
