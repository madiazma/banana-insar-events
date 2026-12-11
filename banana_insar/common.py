import json
import logging
import sys

import numpy as np
from pyproj import Transformer
from shapely.geometry import box, shape
from shapely.ops import transform as shapely_transform

from . import config as cfg

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")


def logger(name):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
    return logging.getLogger(name)


def aoi_wkt(buffer=0.0):
    x0, y0, x1, y1 = cfg.AOI_BBOX
    return box(x0 - buffer, y0 - buffer, x1 + buffer, y1 + buffer).wkt


def projector(crs=cfg.CRS):
    return Transformer.from_crs(4326, crs, always_xy=True).transform


def aoi_geometry(crs=cfg.CRS):
    return shapely_transform(projector(crs), box(*cfg.AOI_BBOX))


def zones(crs=cfg.CRS):
    t = projector(crs)
    out = {}
    for feature in json.loads(cfg.ZONES_GEOJSON.read_text(encoding="utf-8"))["features"]:
        out.setdefault(feature["properties"]["class"], []).append(shapely_transform(t, shape(feature["geometry"])))
    return out


def rasterize_geoms(geoms, shape_, transform, all_touched=False):
    from rasterio.features import rasterize
    geoms = [g for g in geoms if not g.is_empty]
    if not geoms:
        return np.zeros(shape_, bool)
    return rasterize([(g, 1) for g in geoms], out_shape=shape_, transform=transform, all_touched=all_touched) == 1


def class_masks(shape_, transform, crs=cfg.CRS):
    out = {c: rasterize_geoms(g, shape_, transform) for c, g in zones(crs).items()}
    out["aoi"] = rasterize_geoms([aoi_geometry(crs)], shape_, transform)
    return out


def banana_mask(shape_, transform, crs=cfg.CRS):
    z = zones(crs)
    excluded = [g.buffer(cfg.EXCLUSION_BUFFER_M) for c in cfg.EXCLUDED_CLASSES for g in z.get(c, [])]
    return rasterize_geoms([aoi_geometry(crs)], shape_, transform) & ~rasterize_geoms(excluded, shape_, transform)


def multilook(x, looks):
    la, lr = looks
    rows, cols = (x.shape[0] // la) * la, (x.shape[1] // lr) * lr
    return x[:rows, :cols].reshape(rows // la, la, cols // lr, lr).mean(axis=(1, 3))


def bias_corrected_floor(gamma, floor):
    gamma = np.asarray(gamma, float)
    return np.sqrt(np.clip(gamma ** 2 - floor ** 2, 0, None))


def bias_corrected_looks(gamma, n_looks):
    gamma = np.asarray(gamma, float)
    return np.sqrt(np.clip((n_looks * gamma ** 2 - 1) / (n_looks - 1), 0, None))


def effective_looks(floor):
    return float(np.pi / (4 * floor ** 2))


def read_raster(path, band=1):
    import rasterio
    with rasterio.open(path) as d:
        a = d.read(band).astype(float)
        if d.nodata is not None and not np.isnan(d.nodata):
            a[a == d.nodata] = np.nan
        b = d.bounds
        return a, (b.left, b.right, b.bottom, b.top), d.transform, d.crs


def read_coherence(path):
    a, extent, transform, crs = read_raster(path)
    a[(a <= 0) | ~np.isfinite(a)] = np.nan
    return a, extent, transform, crs


def write_csv(path, rows):
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    import csv
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Geocoder:
    def __init__(self, lat, lon, crs, bbox_lonlat, resolution):
        from rasterio.transform import from_origin
        from scipy.spatial import Delaunay
        t = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        ok = np.isfinite(lat) & np.isfinite(lon) & (lat != 0) & (lon != 0)
        x, y = t.transform(lon[ok], lat[ok])
        self.ok = ok
        self.triangulation = Delaunay(np.column_stack([x, y]))
        bx, by = t.transform([bbox_lonlat[0], bbox_lonlat[2]], [bbox_lonlat[1], bbox_lonlat[3]])
        x0, y0, x1, y1 = min(bx), min(by), max(bx), max(by)
        width, height = int(np.ceil((x1 - x0) / resolution)), int(np.ceil((y1 - y0) / resolution))
        self.transform = from_origin(x0, y1, resolution, resolution)
        self.profile = {"driver": "GTiff", "crs": crs, "transform": self.transform, "width": width,
                        "height": height, "count": 1, "dtype": "float32"}
        cx = x0 + (np.arange(width) + 0.5) * resolution
        cy = y1 - (np.arange(height) + 0.5) * resolution
        gx, gy = np.meshgrid(cx, cy)
        self.shape = (height, width)
        self.query = np.column_stack([gx.ravel(), gy.ravel()])

    def __call__(self, field):
        from scipy.interpolate import LinearNDInterpolator
        f = LinearNDInterpolator(self.triangulation, field[self.ok].astype("float64"), fill_value=np.nan)
        return f(self.query).reshape(self.shape)
