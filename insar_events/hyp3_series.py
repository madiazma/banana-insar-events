"""Sentinel-1 burst interferogram time series with ASF HyP3.

Pairs are formed between consecutive acquisitions and with a one-date skip. Coherence and wrapped phase
are clipped to the AOI and indexed in pairs.csv.
"""
import csv
import json
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import config as cfg
from insar_events.common import get_logger

log = get_logger("hyp3")
JOBS = cfg.SERIES_DIR / "jobs.json"
JOB_NAME = f"uraba_banana_o{cfg.ORBIT}_{cfg.LOOKS}"


def _client():
    import hyp3_sdk
    if not (cfg.EARTHDATA_USER and cfg.EARTHDATA_PASS):
        raise RuntimeError("Set EARTHDATA_USER and EARTHDATA_PASS as environment variables")
    return hyp3_sdk.HyP3(username=cfg.EARTHDATA_USER, password=cfg.EARTHDATA_PASS)


def bursts():
    """VV burst granules covering the AOI, one entry per date."""
    import asf_search as asf
    from shapely.geometry import box, shape
    from shapely.ops import unary_union
    aoi = box(*cfg.AOI_BBOX)
    r = asf.geo_search(platform=[asf.PLATFORM.SENTINEL1], processingLevel=asf.PRODUCT_TYPE.BURST,
                       intersectsWith=aoi.wkt, relativeOrbit=cfg.ORBIT, polarization="VV",
                       start=cfg.SERIES_START, end=cfg.SERIES_END)
    containing = [p for p in r if shape(p.geometry).contains(aoi)]
    if containing:
        r = containing
    ids = sorted({p.properties["burst"]["fullBurstID"] for p in r})
    if not containing:
        geom = {}
        for p in r:
            geom.setdefault(p.properties["burst"]["fullBurstID"], shape(p.geometry))
        ids = [i for i in ids if geom[i].intersection(aoi).area / aoi.area > 0.02]
        if unary_union([geom[i] for i in ids]).intersection(aoi).area / aoi.area < 0.99:
            raise RuntimeError(f"Bursts {ids} do not cover the AOI")
        r = [p for p in r if p.properties["burst"]["fullBurstID"] in ids]
    by_date = {}
    for p in r:
        d = datetime.fromisoformat(p.properties["startTime"].replace("Z", "")).date()
        by_date.setdefault(d, {}).setdefault(p.properties["burst"]["fullBurstID"], p.properties["sceneName"])
    full = {d: v for d, v in by_date.items() if len(v) == len(ids)}
    log.info(f"Bursts {ids}: {len(full)} complete dates, {min(full)} to {max(full)}")
    if len(ids) == 1:
        return [(d, full[d][ids[0]]) for d in sorted(full)]
    return [(d, [full[d][i] for i in ids]) for d in sorted(full)]


def pairs(series):
    out = []
    for i in range(len(series)):
        for step in (1, 2):
            if i + step < len(series):
                (d1, g1), (d2, g2) = series[i], series[i + step]
                out.append({"ref": str(d1), "sec": str(d2), "dt": (d2 - d1).days, "step": step,
                            "g_ref": g1, "g_sec": g2})
    return out


def submit():
    h = _client()
    todo = pairs(bursts())
    jobs = json.loads(JOBS.read_text(encoding="utf-8")) if JOBS.exists() else {}
    existing = {}
    for j in h.find_jobs(name=JOB_NAME):
        jp = j.job_parameters or {}
        if "granules" in jp:
            existing[tuple(jp["granules"])] = j.job_id
        elif "reference" in jp:
            existing[(tuple(jp["reference"]), tuple(jp["secondary"]))] = j.job_id
    cfg.SERIES_DIR.mkdir(parents=True, exist_ok=True)
    new = 0
    for p in todo:
        key = f"{p['ref']}_{p['sec']}"
        if key in jobs:
            continue
        multi = isinstance(p["g_ref"], list)
        granules = (tuple(p["g_ref"]), tuple(p["g_sec"])) if multi else (p["g_ref"], p["g_sec"])
        job_id = existing.get(granules)
        if job_id is None:
            submit_job = h.submit_insar_isce_multi_burst_job if multi else h.submit_insar_isce_burst_job
            job_id = submit_job(p["g_ref"], p["g_sec"], name=JOB_NAME, apply_water_mask=False,
                                looks=cfg.LOOKS).jobs[0].job_id
            new += 1
        jobs[key] = {**p, "job_id": job_id}
        JOBS.write_text(json.dumps(jobs, indent=1), encoding="utf-8")
    log.info(f"{len(todo)} pairs, {new} submitted now, {len(existing)} already in the account")
    log.info(f"Remaining credits: {h.check_credits()}")


def status():
    h = _client()
    ids = {v["job_id"] for v in json.loads(JOBS.read_text(encoding="utf-8")).values()}
    c = Counter(j.status_code for j in h.find_jobs(name=JOB_NAME) if j.job_id in ids)
    log.info(f"Job status: {dict(c)}")
    return c


def _clip(src, dst):
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import from_bounds
    with rasterio.open(src) as d:
        t = Transformer.from_crs("EPSG:4326", d.crs, always_xy=True)
        x0, y0, x1, y1 = cfg.AOI_BBOX
        xs, ys = t.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
        w = from_bounds(min(xs) - 300, min(ys) - 300, max(xs) + 300, max(ys) + 300, d.transform)
        w = w.round_offsets().round_lengths()
        a = d.read(window=w)
        p = d.profile.copy()
        p.update(width=a.shape[2], height=a.shape[1], transform=d.window_transform(w), compress="deflate")
    with rasterio.open(dst, "w", **p) as o:
        o.write(a)


def download():
    h = _client()
    jobs = json.loads(JOBS.read_text(encoding="utf-8"))
    tmp = cfg.SERIES_DIR / "_zip"
    tmp.mkdir(parents=True, exist_ok=True)
    by_id = {v["job_id"]: k for k, v in jobs.items()}
    done = 0
    for j in h.find_jobs(name=JOB_NAME):
        key = by_id.get(j.job_id)
        if key is None or not j.succeeded():
            continue
        d = cfg.SERIES_DIR / "pairs" / key
        if (d / "coherence.tif").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        for z in j.download_files(tmp):
            with zipfile.ZipFile(z) as zf:
                for n in zf.namelist():
                    low = n.lower()
                    target = ("coherence.tif" if low.endswith("_corr.tif") else
                              "wrapped_phase.tif" if low.endswith("_wrapped_phase.tif") else None)
                    if target:
                        zf.extract(n, tmp)
                        _clip(tmp / n, d / target)
            Path(z).unlink()
        done += 1
    rows = [v | {"dir": str(cfg.SERIES_DIR / "pairs" / k)} for k, v in sorted(jobs.items())
            if (cfg.SERIES_DIR / "pairs" / k / "coherence.tif").exists()]
    fields = ["ref", "sec", "dt", "step", "job_id", "dir"]
    with open(cfg.SERIES_DIR / "pairs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows({c: r[c] for c in fields} for r in rows)
    log.info(f"{done} new pairs downloaded, {len(rows)}/{len(jobs)} available")
