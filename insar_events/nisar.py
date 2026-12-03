"""NISAR L-band GSLC: remote reading of AOI subsets and coherence by class and temporal baseline.

GSLCs are geocoded to a fixed UTM grid with the geometric phase compensated, so an interferogram is
s_i * conj(s_j) on the same grid. NISAR alternates two acquisition modes on orbit 112 (40 and 20 MHz,
5 and 10 m pixels), so pairs are formed only within the same mode.
"""
import csv
import json
import os
import time
from datetime import date

import numpy as np
from rasterio.features import rasterize
from rasterio.transform import from_origin

import config as cfg
from insar_events.common import aoi, debias, effective_looks, get_logger, land_cover, multilook

log = get_logger("nisar")
CACHE = cfg.NISAR_DIR / "gslc"
MODES = {5.0: "A 40 MHz", 10.0: "B 20 MHz"}


def _session():
    os.environ.setdefault("EARTHDATA_USERNAME", cfg.EARTHDATA_USER)
    os.environ.setdefault("EARTHDATA_PASSWORD", cfg.EARTHDATA_PASS)
    import earthaccess
    for attempt in range(5):
        try:
            earthaccess.login(strategy="environment")
            return earthaccess.get_fsspec_https_session()
        except Exception as e:
            log.warning(f"Earthdata login failed ({type(e).__name__}), retry {attempt + 1}/5")
            time.sleep(15 * (attempt + 1))
    raise RuntimeError("Earthdata login failed")


def search():
    """One GSLC per date that contains the AOI, production (PR) granules preferred."""
    import asf_search as asf
    from shapely.geometry import box, shape
    area = box(*cfg.AOI_BBOX)
    r = asf.geo_search(intersectsWith=area.wkt, dataset=asf.DATASET.NISAR, processingLevel="GSLC",
                       relativeOrbit=cfg.NISAR_ORBIT, maxResults=500)
    r = [p for p in r if shape(p.geometry).contains(area)]
    by_date = {}
    for p in sorted(r, key=lambda p: ("_PR_" not in p.properties["sceneName"], p.properties["sceneName"])):
        by_date.setdefault(p.properties["startTime"][:10], p)
    log.info(f"{len(by_date)} GSLC dates on orbit {cfg.NISAR_ORBIT} covering the AOI")
    return [(d, by_date[d].properties["url"], by_date[d].properties["sceneName"]) for d in sorted(by_date)]


def _bounds():
    from pyproj import Transformer
    t = Transformer.from_crs(4326, cfg.WORK_CRS, always_xy=True)
    x0, y0, x1, y1 = cfg.AOI_BBOX
    xs, ys = t.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    s = cfg.NISAR_PIXEL
    return (np.floor(min(xs) / s) * s, np.floor(min(ys) / s) * s, np.ceil(max(xs) / s) * s, np.ceil(max(ys) / s) * s)


def _read_one(fs, url, name, target, X0, Y0, X1, Y1):
    import h5py
    s = cfg.NISAR_PIXEL
    with fs.open(url, "rb", block_size=4 * 2 ** 20, cache_type="blockcache") as fo:
        g = h5py.File(fo, "r")["science/LSAR/GSLC/grids/frequencyA"]
        x, y = g["xCoordinates"][:], g["yCoordinates"][:]
        epsg = int(g["projection"][()])
        if f"EPSG:{epsg}" != cfg.WORK_CRS:
            raise RuntimeError(f"{name}: EPSG {epsg} differs from {cfg.WORK_CRS}")
        dx, dy = x[1] - x[0], y[1] - y[0]
        c0, c1 = int(round((X0 + s / 2 - x[0]) / dx)), int(round((X1 - s / 2 - x[0]) / dx)) + 1
        r0, r1 = int(round((Y1 - s / 2 - y[0]) / dy)), int(round((Y0 + s / 2 - y[0]) / dy)) + 1
        slc = g[cfg.NISAR_POL][r0:r1, c0:c1]
        np.savez_compressed(target, slc=slc.astype(np.complex64), x=x[c0:c1], y=y[r0:r1], name=name)


def read():
    CACHE.mkdir(parents=True, exist_ok=True)
    fs = _session()
    bounds = _bounds()
    failed = []
    for d, url, name in search():
        target = CACHE / f"{d}.npz"
        if target.exists():
            continue
        for attempt in range(4):
            try:
                _read_one(fs, url, name, target, *bounds)
                log.info(f"{d}: subset cached")
                break
            except Exception as e:
                log.warning(f"{d}: read failed ({type(e).__name__}), retry {attempt + 1}/4")
                time.sleep(20 * (attempt + 1))
        else:
            failed.append(d)
    log.info(f"{len(list(CACHE.glob('*.npz')))} subsets cached, failed: {failed}")


def stacks():
    """Cached subsets grouped by acquisition mode."""
    data = {f.stem: np.load(f) for f in sorted(CACHE.glob("*.npz"))}
    groups = {}
    for d, z in data.items():
        groups.setdefault(round(float(z["x"][1] - z["x"][0]), 3), []).append(d)
    out = {}
    for dx, dates in groups.items():
        ref = (float(data[dates[0]]["x"][0]), float(data[dates[0]]["y"][0]), data[dates[0]]["slc"].shape)
        for d in dates:
            if (float(data[d]["x"][0]), float(data[d]["y"][0]), data[d]["slc"].shape) != ref:
                raise RuntimeError(f"{d}: grid differs within mode dx={dx}")
        S = np.stack([data[d]["slc"] for d in dates])
        S[~np.isfinite(S)] = 0
        out[MODES.get(dx, f"dx {dx}")] = {"dates": dates, "S": S, "x": data[dates[0]]["x"],
                                          "y": data[dates[0]]["y"], "dx": dx}
    return out


def window(dx):
    return int(round(cfg.NISAR_WINDOW_M / cfg.NISAR_PIXEL)), int(round(cfg.NISAR_WINDOW_M / dx))


def grid_transform(x, y, dx, looks):
    return from_origin(x[0] - dx / 2, y[0] + cfg.NISAR_PIXEL / 2, dx * looks[1], cfg.NISAR_PIXEL * looks[0])


def coherence(stack):
    """Coherence of every pair within one mode, plus the noise floor measured on an unrelated pair."""
    S, dates, looks = stack["S"], stack["dates"], window(stack["dx"])
    P = np.stack([multilook(np.abs(s) ** 2, looks) for s in S])
    valid = (P > 0).all(axis=0)
    shifted = np.roll(S[0], (97, 67), axis=(0, 1))
    noise = np.abs(multilook(S[0] * np.conj(shifted), looks)) / np.sqrt(P[0] * multilook(np.abs(shifted) ** 2, looks))
    floor = float(np.nanmean(noise[valid]))
    C = {(dates[i], dates[j]): multilook(S[i] * np.conj(S[j]), looks) / np.sqrt(P[i] * P[j])
         for i in range(len(dates)) for j in range(i + 1, len(dates))}
    return {"C": C, "valid": valid, "floor": floor, "looks_eff": float(effective_looks(floor)), "looks": looks}


def masks(shape_, stack):
    tr = grid_transform(stack["x"], stack["y"], stack["dx"], window(stack["dx"]))
    out = {c: rasterize([(g, 1) for g in gs], out_shape=shape_, transform=tr) == 1
           for c, gs in land_cover(cfg.WORK_CRS).items()}
    out["AOI"] = rasterize([(aoi(cfg.WORK_CRS), 1)], out_shape=shape_, transform=tr) == 1
    return out


def analyze():
    rows, summary = [], {}
    for mode, st in stacks().items():
        r = coherence(st)
        Z = masks(r["valid"].shape, st)
        log.info(f"{mode}: {len(st['dates'])} dates, window {r['looks']}, floor {r['floor']:.3f}, "
                 f"effective looks {r['looks_eff']:.0f}")
        summary[mode] = {"noise_floor": r["floor"], "effective_looks": r["looks_eff"], "looks": r["looks"],
                         "dates": st["dates"]}
        for (di, dj), c in r["C"].items():
            dt = (date.fromisoformat(dj) - date.fromisoformat(di)).days
            for cl, mk in Z.items():
                v = np.abs(c[mk & r["valid"]])
                v = v[np.isfinite(v)]
                med = float(np.median(v)) if v.size else np.nan
                rows.append({"mode": mode, "ref": di, "sec": dj, "dt": dt, "class": cl, "n": int(v.size),
                             "median_coherence": med, "debiased_coherence": float(debias(med, r["looks_eff"]))})
    cfg.NISAR_DIR.mkdir(parents=True, exist_ok=True)
    with open(cfg.NISAR_DIR / "coherence_by_class.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (cfg.NISAR_DIR / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return rows
