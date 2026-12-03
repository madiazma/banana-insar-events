"""Shared helpers: logging, raster reading, land-cover masks and coherence statistics."""
import csv
import json
import logging
from datetime import date

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from shapely.geometry import box, shape
from shapely.ops import transform

import config as cfg


def get_logger(name):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
    return logging.getLogger(name)


def read_band(path):
    with rasterio.open(path) as d:
        a = d.read(1).astype("float32")
        if d.nodata is not None and not np.isnan(d.nodata):
            a[a == d.nodata] = np.nan
        return a, d.transform, d.crs, d.profile.copy()


def read_pairs(series):
    with open(series / "pairs.csv", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def to_crs(crs):
    return Transformer.from_crs(4326, crs, always_xy=True).transform


def land_cover(crs):
    """Land-cover polygons in the given CRS, grouped by class."""
    t = to_crs(crs)
    gj = json.loads(cfg.LAND_COVER_GEOJSON.read_text(encoding="utf-8"))
    out = {}
    for f in gj["features"]:
        out.setdefault(f["properties"][cfg.CLASS_FIELD], []).append(transform(t, shape(f["geometry"])))
    return out


def aoi(crs):
    return transform(to_crs(crs), box(*cfg.AOI_BBOX))


def class_masks(shape_, tr, crs):
    masks = {c: rasterize([(g, 1) for g in gs], out_shape=shape_, transform=tr) == 1
             for c, gs in land_cover(crs).items()}
    masks["AOI"] = rasterize([(aoi(crs), 1)], out_shape=shape_, transform=tr) == 1
    return masks


def banana_mask(shape_, tr, crs):
    """AOI minus the non-banana reference classes, with a safety buffer."""
    lc = land_cover(crs)
    excl = [g.buffer(cfg.EXCLUSION_BUFFER_M) for c in cfg.EXCLUDED_CLASSES for g in lc.get(c, [])]
    m_excl = rasterize([(g, 1) for g in excl], out_shape=shape_, transform=tr) == 1
    m_aoi = rasterize([(aoi(crs), 1)], out_shape=shape_, transform=tr) == 1
    return m_aoi & ~m_excl


def multilook(x, looks):
    """Non-overlapping block average (rows, columns), cropped to a multiple of the window."""
    la, lr = looks
    f, c = (x.shape[0] // la) * la, (x.shape[1] // lr) * lr
    return x[:f, :c].reshape(f // la, la, c // lr, lr).mean(axis=(1, 3))


def effective_looks(floor):
    """Effective number of looks from the mean coherence of a fully decorrelated surface."""
    return np.pi / (4 * floor ** 2)


def debias(g, looks):
    """Approximate bias correction of the coherence estimator: gamma^2 = (L g^2 - 1) / (L - 1)."""
    g = np.asarray(g, float)
    return np.sqrt(np.clip((looks * g ** 2 - 1) / (looks - 1), 0, None))


def days(d):
    return (date.fromisoformat(d) - date.fromisoformat(cfg.TIME_ORIGIN)).days


def from_days(n):
    o = date.fromisoformat(cfg.TIME_ORIGIN)
    return date.fromordinal(o.toordinal() + int(n))
