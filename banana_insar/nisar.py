import json
import os
import sys
import time
from datetime import date

import numpy as np

from . import config as cfg
from .common import bias_corrected_looks, class_masks, effective_looks, logger, multilook, write_csv

LOG = logger("nisar")
CACHE = cfg.NISAR_DIR / "gslc"
STEP = cfg.NISAR_STEP_M
AZIMUTH_LOOKS = 12
MODES = {5.0: "A 40 MHz", 10.0: "B 20 MHz"}
CLASSES = ("airport", "runway", "urban", "pasture", "banana", "aoi")


def _login():
    os.environ.setdefault("EARTHDATA_USERNAME", cfg.EARTHDATA_USER)
    os.environ.setdefault("EARTHDATA_PASSWORD", cfg.EARTHDATA_PASS)
    import earthaccess
    for attempt in range(5):
        try:
            earthaccess.login(strategy="environment")
            return earthaccess.get_fsspec_https_session()
        except Exception as e:
            LOG.warning(f"Earthdata login failed ({type(e).__name__}), retry {attempt + 1}/5")
            time.sleep(15 * (attempt + 1))
    raise RuntimeError("Earthdata login failed")


def search():
    import asf_search as asf
    from shapely.geometry import box, shape
    aoi = box(*cfg.AOI_BBOX)
    results = asf.geo_search(intersectsWith=aoi.wkt, dataset=asf.DATASET.NISAR, processingLevel="GSLC",
                             relativeOrbit=cfg.NISAR_ORBIT, maxResults=500)
    results = [p for p in results if shape(p.geometry).contains(aoi)]
    by_date = {}
    for p in sorted(results, key=lambda p: ("_PR_" not in p.properties["sceneName"], p.properties["sceneName"])):
        by_date.setdefault(p.properties["startTime"][:10], p)
    LOG.info(f"{len(by_date)} GSLC dates on orbit {cfg.NISAR_ORBIT} cover the study area")
    return [(d, by_date[d].properties["url"], by_date[d].properties["sceneName"]) for d in sorted(by_date)]


def _utm_bounds():
    from pyproj import Transformer
    t = Transformer.from_crs(4326, cfg.CRS, always_xy=True)
    x0, y0, x1, y1 = cfg.AOI_BBOX
    xs, ys = t.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    return (np.floor(min(xs) / STEP) * STEP, np.floor(min(ys) / STEP) * STEP,
            np.ceil(max(xs) / STEP) * STEP, np.ceil(max(ys) / STEP) * STEP)


def _read_one(fs, url, name, target, x_min, y_min, x_max, y_max):
    import h5py
    with fs.open(url, "rb", block_size=4 * 2 ** 20, cache_type="blockcache") as fo:
        g = h5py.File(fo, "r")["science/LSAR/GSLC/grids/frequencyA"]
        x, y = g["xCoordinates"][:], g["yCoordinates"][:]
        epsg = int(g["projection"][()])
        if f"EPSG:{epsg}" != cfg.CRS:
            raise RuntimeError(f"{name}: EPSG {epsg} differs from {cfg.CRS}")
        dx, dy = x[1] - x[0], y[1] - y[0]
        c0 = int(round((x_min + STEP / 2 - x[0]) / dx))
        c1 = int(round((x_max - STEP / 2 - x[0]) / dx)) + 1
        r0 = int(round((y_max - STEP / 2 - y[0]) / dy))
        r1 = int(round((y_min + STEP / 2 - y[0]) / dy)) + 1
        slc = g[cfg.NISAR_POLARIZATION][r0:r1, c0:c1]
    np.savez_compressed(target, slc=slc.astype(np.complex64), x=x[c0:c1], y=y[r0:r1], name=name)


def read():
    CACHE.mkdir(parents=True, exist_ok=True)
    fs = _login()
    bounds = _utm_bounds()
    failed = []
    granules = []
    for d, url, name in search():
        granules.append({"date": d, "granule": name})
        target = CACHE / f"{d}.npz"
        if target.exists():
            continue
        for attempt in range(4):
            try:
                _read_one(fs, url, name, target, *bounds)
                LOG.info(f"{d}: cropped")
                break
            except Exception as e:
                LOG.warning(f"{d}: read failed ({type(e).__name__}), retry {attempt + 1}/4")
                time.sleep(20 * (attempt + 1))
        else:
            failed.append(d)
    write_csv(cfg.NISAR_DIR / "granules.csv", granules)
    LOG.info(f"Cached crops: {len(list(CACHE.glob('*.npz')))}, failed: {failed}")


def load_stacks():
    data = {a.stem: np.load(a) for a in sorted(CACHE.glob("*.npz"))}
    groups = {}
    for d, z in data.items():
        groups.setdefault(round(float(z["x"][1] - z["x"][0]), 3), []).append(d)
    stacks = {}
    for dx, dates in groups.items():
        ref = (float(data[dates[0]]["x"][0]), float(data[dates[0]]["y"][0]), data[dates[0]]["slc"].shape)
        for d in dates:
            if (float(data[d]["x"][0]), float(data[d]["y"][0]), data[d]["slc"].shape) != ref:
                raise RuntimeError(f"{d}: different grid within mode dx={dx}")
        s = np.stack([data[d]["slc"] for d in dates])
        s[~np.isfinite(s)] = 0
        stacks[MODES.get(dx, f"dx {dx}")] = {"dates": dates, "S": s, "x": data[dates[0]]["x"],
                                             "y": data[dates[0]]["y"], "dx": dx}
    return stacks


def looks_for(dx):
    return AZIMUTH_LOOKS, int(round(60 / dx))


def grid_transform(x, y, dx, looks):
    from rasterio.transform import from_origin
    return from_origin(float(x[0]) - dx / 2, float(y[0]) + STEP / 2, dx * looks[1], STEP * looks[0])


def pair_coherence(s1, s2, looks):
    p1, p2 = multilook(np.abs(s1) ** 2, looks), multilook(np.abs(s2) ** 2, looks)
    g = multilook(s1 * np.conj(s2), looks) / np.sqrt(p1 * p2)
    g[~((p1 > 0) & (p2 > 0))] = np.nan
    return g


def valid_mask(stack, looks):
    return np.all([multilook(np.abs(s) ** 2, looks) > 0 for s in stack], axis=0)


def mode_floor(stack, looks, valid):
    s1, s2 = stack[0], np.roll(stack[0], (97, 67), axis=(0, 1))
    p1, p2 = multilook(np.abs(s1) ** 2, looks), multilook(np.abs(s2) ** 2, looks)
    g = np.abs(multilook(s1 * np.conj(s2), looks)) / np.sqrt(p1 * p2)
    return float(np.nanmean(g[valid]))


def analyse():
    stacks = load_stacks()
    rows, summary = [], {}
    for mode, st in stacks.items():
        looks = looks_for(st["dx"])
        valid = valid_mask(st["S"], looks)
        floor = mode_floor(st["S"], looks, valid)
        n_eff = effective_looks(floor)
        summary[mode] = {"floor": floor, "effective_looks": n_eff, "looks": looks}
        LOG.info(f"{mode}: window {looks} (60 m), floor {floor:.3f}, effective looks {n_eff:.0f}")
        dates = st["dates"]
        masks = None
        for i in range(len(dates)):
            for j in range(i + 1, len(dates)):
                g = np.abs(pair_coherence(st["S"][i], st["S"][j], looks))
                if masks is None:
                    masks = class_masks(g.shape, grid_transform(st["x"], st["y"], st["dx"], looks))
                dt = (date.fromisoformat(dates[j]) - date.fromisoformat(dates[i])).days
                for c in CLASSES:
                    v = g[masks[c] & valid & np.isfinite(g)]
                    med = float(np.median(v)) if v.size else np.nan
                    rows.append({"mode": mode, "ref": dates[i], "sec": dates[j], "dt": dt, "class": c, "n": int(v.size),
                                 "median_coherence": med, "bias_corrected": float(bias_corrected_looks(med, n_eff)),
                                 "floor": floor, "effective_looks": n_eff})
    summary["dates"] = sorted(d for st in stacks.values() for d in st["dates"])
    write_csv(cfg.NISAR_DIR / "coherence_by_class.csv", rows)
    (cfg.NISAR_DIR / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return rows, summary


if __name__ == "__main__":
    {"read": read, "analyse": analyse}[sys.argv[1]]()
