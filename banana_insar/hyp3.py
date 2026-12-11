import json
import sys
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

from . import config as cfg
from .common import logger, write_csv

LOG = logger("hyp3")
SERIES = cfg.series_dir()
JOBS = SERIES / "jobs.json"
JOB_NAME = f"uraba_banana_o{cfg.ORBIT}_{cfg.LOOKS}"


def _client():
    import hyp3_sdk as sdk
    if not (cfg.EARTHDATA_USER and cfg.EARTHDATA_PASS):
        raise RuntimeError("Set EARTHDATA_USER and EARTHDATA_PASS")
    return sdk.HyP3(username=cfg.EARTHDATA_USER, password=cfg.EARTHDATA_PASS)


def bursts():
    import asf_search as asf
    from shapely.geometry import box, shape
    from shapely.ops import unary_union
    aoi = box(*cfg.AOI_BBOX)
    results = asf.geo_search(platform=[asf.PLATFORM.SENTINEL1], processingLevel=asf.PRODUCT_TYPE.BURST,
                             intersectsWith=aoi.wkt, relativeOrbit=cfg.ORBIT, polarization="VV",
                             start=cfg.SERIES_START, end=cfg.SERIES_END)
    containing = [p for p in results if shape(p.geometry).contains(aoi)]
    if containing:
        results = containing
    ids = sorted({p.properties["burst"]["fullBurstID"] for p in results})
    if not containing:
        footprint = {}
        for p in results:
            footprint.setdefault(p.properties["burst"]["fullBurstID"], shape(p.geometry))
        ids = [i for i in ids if footprint[i].intersection(aoi).area / aoi.area > 0.02]
        if unary_union([footprint[i] for i in ids]).intersection(aoi).area / aoi.area < 0.99:
            raise RuntimeError(f"Bursts {ids} do not cover the study area")
        results = [p for p in results if p.properties["burst"]["fullBurstID"] in ids]
    by_date = {}
    for p in results:
        d = datetime.fromisoformat(p.properties["startTime"].replace("Z", "")).date()
        by_date.setdefault(d, {}).setdefault(p.properties["burst"]["fullBurstID"], p.properties["sceneName"])
    complete = {d: v for d, v in by_date.items() if len(v) == len(ids)}
    LOG.info(f"Bursts {ids}: {len(complete)} complete dates {min(complete)} to {max(complete)}")
    if len(ids) == 1:
        return [(d, complete[d][ids[0]]) for d in sorted(complete)]
    return [(d, [complete[d][i] for i in ids]) for d in sorted(complete)]


def pairs(series):
    out = []
    for i in range(len(series)):
        for skip in (1, 2):
            if i + skip < len(series):
                (d1, g1), (d2, g2) = series[i], series[i + skip]
                out.append({"ref": str(d1), "sec": str(d2), "dt": (d2 - d1).days, "skip": skip,
                            "g_ref": g1, "g_sec": g2})
    return out


def submit():
    client = _client()
    todo = pairs(bursts())
    previous = json.loads(JOBS.read_text(encoding="utf-8")) if JOBS.exists() else {}
    existing = {}
    for job in client.find_jobs(name=JOB_NAME):
        p = job.job_parameters or {}
        if "granules" in p:
            existing[tuple(p["granules"])] = job.job_id
        elif "reference" in p:
            existing[(tuple(p["reference"]), tuple(p["secondary"]))] = job.job_id
    SERIES.mkdir(parents=True, exist_ok=True)
    new = 0
    for p in todo:
        key = f"{p['ref']}_{p['sec']}"
        if key in previous:
            continue
        multi = isinstance(p["g_ref"], list)
        granules = (tuple(p["g_ref"]), tuple(p["g_sec"])) if multi else (p["g_ref"], p["g_sec"])
        job_id = existing.get(granules)
        if job_id is None:
            if multi:
                batch = client.submit_insar_isce_multi_burst_job(p["g_ref"], p["g_sec"], name=JOB_NAME,
                                                                 apply_water_mask=False, looks=cfg.LOOKS)
            else:
                batch = client.submit_insar_isce_burst_job(p["g_ref"], p["g_sec"], name=JOB_NAME,
                                                           apply_water_mask=False, looks=cfg.LOOKS)
            job_id = batch.jobs[0].job_id
            new += 1
        previous[key] = {**p, "job_id": job_id}
        JOBS.write_text(json.dumps(previous, indent=1), encoding="utf-8")
    LOG.info(f"{len(todo)} pairs, {new} submitted now, {len(existing)} already existed")
    LOG.info(f"Remaining credits {client.check_credits()}")


def status():
    client = _client()
    jobs = json.loads(JOBS.read_text(encoding="utf-8"))
    ids = {v["job_id"] for v in jobs.values()}
    counts = Counter(j.status_code for j in client.find_jobs(name=JOB_NAME) if j.job_id in ids)
    LOG.info(f"Status: {dict(counts)}")
    return counts


def crop(src, dst):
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
        profile = d.profile.copy()
        profile.update(width=a.shape[2], height=a.shape[1], transform=d.window_transform(w), compress="deflate")
    with rasterio.open(dst, "w", **profile) as o:
        o.write(a)


def download():
    client = _client()
    jobs = json.loads(JOBS.read_text(encoding="utf-8"))
    tmp = SERIES / "_zip"
    tmp.mkdir(parents=True, exist_ok=True)
    by_id = {v["job_id"]: k for k, v in jobs.items()}
    done = 0
    for job in client.find_jobs(name=JOB_NAME):
        key = by_id.get(job.job_id)
        if key is None or not job.succeeded():
            continue
        folder = SERIES / "pairs" / key
        if (folder / "coherence.tif").exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        for z in job.download_files(tmp):
            with zipfile.ZipFile(z) as zf:
                for name in zf.namelist():
                    low = name.lower()
                    target = ("coherence.tif" if low.endswith("_corr.tif") else
                              "wrapped_phase.tif" if low.endswith("_wrapped_phase.tif") else
                              "README.md.txt" if low.endswith("readme.md.txt") else None)
                    if target:
                        zf.extract(name, tmp)
                        if target.endswith(".tif"):
                            crop(tmp / name, folder / target)
                        else:
                            (folder / target).write_bytes((tmp / name).read_bytes())
            Path(z).unlink()
        done += 1
    rows = [{k: v[k] for k in ("ref", "sec", "dt", "skip", "g_ref", "g_sec", "job_id")} | {"dir": key}
            for key, v in sorted(jobs.items()) if (SERIES / "pairs" / key / "coherence.tif").exists()]
    write_csv(SERIES / "pairs.csv", rows)
    LOG.info(f"Downloaded {done} new, {len(rows)}/{len(jobs)} pairs available")


def pair_list(looks=None, orbit=None, skip=None, dt_range=None):
    from .common import read_csv
    folder = cfg.series_dir(looks, orbit)
    rows = read_csv(folder / "pairs.csv")
    out = []
    for r in rows:
        r["dt"], r["skip"] = int(r["dt"]), int(r["skip"])
        r["path"] = folder / "pairs" / r["dir"]
        if skip is not None and r["skip"] != skip:
            continue
        if dt_range is not None and not dt_range[0] <= r["dt"] <= dt_range[1]:
            continue
        out.append(r)
    return sorted(out, key=lambda r: (r["ref"], r["sec"]))


if __name__ == "__main__":
    {"submit": submit, "status": status, "download": download}[sys.argv[1]]()
