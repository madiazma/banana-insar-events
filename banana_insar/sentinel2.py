import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin
from rasterio.windows import from_bounds

from . import config as cfg
from .common import logger

LOG = logger("sentinel2")
CACHE = cfg.SENTINEL2_DIR / "scenes"
STAC = "https://earth-search.aws.element84.com/v1"
AGENT = {"User-Agent": "banana-insar-events"}
_T = Transformer.from_crs(4326, cfg.CRS, always_xy=True)
_x0, _y0 = _T.transform(cfg.AOI_BBOX[0], cfg.AOI_BBOX[1])
_x1, _y1 = _T.transform(cfg.AOI_BBOX[2], cfg.AOI_BBOX[3])
X0, Y0 = np.floor(_x0 / 20) * 20, np.floor(_y0 / 20) * 20
X1, Y1 = np.ceil(_x1 / 20) * 20, np.ceil(_y1 / 20) * 20
SHAPE = (int((Y1 - Y0) / 10), int((X1 - X0) / 10))
TRANSFORM = from_origin(X0, Y1, 10, 10)
BAD_SCL = {0, 1, 3, 8, 9, 10, 11}
BANDS = ("blue", "green", "red", "nir")


def _json(url, body=None):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={**AGENT, "Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))


def items():
    url = f"{STAC}/search"
    body = {"collections": ["sentinel-2-l2a"], "bbox": list(cfg.AOI_BBOX),
            "datetime": f"{cfg.SENTINEL2_START}T00:00:00Z/{cfg.SENTINEL2_END}T23:59:59Z",
            "query": {"eo:cloud_cover": {"lt": 90}}, "limit": 200}
    found = []
    while url:
        r = _json(url, body)
        found += r["features"]
        nxt = [link for link in r.get("links", []) if link.get("rel") == "next"]
        url, body = (nxt[0]["href"], nxt[0].get("body", body)) if nxt else (None, None)
    latest = {}
    for it in sorted(found, key=lambda i: i["id"]):
        latest[it["id"].rsplit("_", 2)[0]] = it
    return sorted(latest.values(), key=lambda i: i["properties"]["datetime"])


def _read(href):
    with rasterio.Env(GDAL_HTTP_USERAGENT=AGENT["User-Agent"], AWS_NO_SIGN_REQUEST="YES"), rasterio.open(href) as d:
        if str(d.crs) != cfg.CRS:
            return None
        return d.read(1, window=from_bounds(X0, Y0, X1, Y1, d.transform), out_shape=SHAPE, boundless=True,
                      fill_value=0, resampling=rasterio.enums.Resampling.nearest)


def _scene(item):
    target = CACHE / f"{item['id']}.npz"
    assets = item["assets"]
    try:
        scl = _read(assets["scl"]["href"])
        if scl is None:
            return
        ok = ~np.isin(scl, list(BAD_SCL)) & (scl > 0)
        if ok.mean() < 0.05:
            np.savez_compressed(target, empty=1)
            return
        bands = {b: _read(assets[b]["href"]).astype("float32") for b in BANDS}
        offset = 1000.0 if np.percentile(bands["red"][ok & (bands["red"] > 0)], 0.5) > 900 else 0.0
        out = {}
        for b, v in bands.items():
            v = (v - offset) / 1e4
            out[b] = np.where(ok & (v > -0.1), np.round(v * 1e4), -32768).astype("int16")
        np.savez_compressed(target, **out, scl=scl.astype("uint8"), date=item["properties"]["datetime"][:10])
        LOG.info(f"{item['id']}: {ok.mean():.0%} clear")
    except Exception as e:
        LOG.warning(f"{item['id']}: {e}")


def download(workers=12):
    CACHE.mkdir(parents=True, exist_ok=True)
    found = items()
    LOG.info(f"{len(found)} L2A scenes, window {SHAPE[1]} x {SHAPE[0]} px at 10 m")
    pending = [it for it in found if not (CACHE / f"{it['id']}.npz").exists()]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(_scene, pending))


def load(min_clear=0.0):
    by_date = {}
    for f in sorted(CACHE.glob("*.npz")):
        z = np.load(f)
        if "red" not in z:
            continue
        d = str(z["date"])
        cube = np.stack([z[b] for b in BANDS]).astype("float32")
        cube[cube == -32768] = np.nan
        cube /= 1e4
        by_date[d] = cube if d not in by_date else np.where(np.isfinite(by_date[d]), by_date[d], cube)
    dates = [d for d in sorted(by_date) if np.isfinite(by_date[d][2]).mean() >= min_clear]
    return dates, np.stack([by_date[d] for d in dates])


def ndvi(cube):
    return (cube[:, 3] - cube[:, 2]) / (cube[:, 3] + cube[:, 2] + 1e-6)


def study_area_rgb(margin=1200.0):
    from .common import aoi_geometry
    target = cfg.SENTINEL2_DIR / "study_area_rgb.npz"
    if target.exists():
        z = np.load(target)
        return z["rgb"], tuple(z["extent"])
    x0, y0, x1, y1 = aoi_geometry().bounds
    x0, y0 = np.floor((x0 - margin) / 10) * 10, np.floor((y0 - margin) / 10) * 10
    x1, y1 = np.ceil((x1 + margin) / 10) * 10, np.ceil((y1 + margin) / 10) * 10
    shape_ = (int((y1 - y0) / 10), int((x1 - x0) / 10))
    bands = [np.zeros(shape_, "float32") for _ in range(3)]
    for n, scene in enumerate(cfg.STUDY_AREA_SCENES):
        item = _json(f"{STAC}/collections/sentinel-2-l2a/items/{scene}")
        for k, b in enumerate(("red", "green", "blue")):
            with rasterio.open(item["assets"][b]["href"]) as d:
                a = d.read(1, window=from_bounds(x0, y0, x1, y1, d.transform), out_shape=shape_, boundless=True,
                           fill_value=0).astype("float32")
            if n > 0:
                overlap = (bands[k] > 0) & (a > 0)
                if overlap.sum() > 1000:
                    ref, new = bands[k][overlap], a[overlap]
                    a = np.where(a > 0, (a - new.mean()) / (new.std() + 1e-6) * ref.std() + ref.mean(), 0)
            bands[k] = np.where(bands[k] > 0, bands[k], a)
    rgb = np.dstack(bands)
    extent = (x0, x0 + rgb.shape[1] * 10, y1 - rgb.shape[0] * 10, y1)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, rgb=rgb, extent=np.array(extent))
    return rgb, extent


def stretch(rgb):
    out = np.zeros_like(rgb)
    for k in range(3):
        lo, hi = np.percentile(rgb[..., k][rgb[..., k] > 0], (1.5, 98.5))
        out[..., k] = np.clip((rgb[..., k] - lo) / (hi - lo), 0, 1)
    return out ** 0.85


if __name__ == "__main__":
    download()
