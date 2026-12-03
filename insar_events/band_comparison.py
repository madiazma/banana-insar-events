"""C-band (Sentinel-1) versus L-band (NISAR) contrast of the detected events.

For each same-mode NISAR pair, the coherence contrast of every event of at least 5 ha is
z = (median_event - median_stable) / sigma_stable, which is comparable across bands with different
noise floors. The C-band value is the mean contrast of the 5–12 day Sentinel-1 pairs within the
same interval.
"""
import csv
from datetime import date

import geopandas as gpd
import numpy as np
from rasterio.features import rasterize

import config as cfg
from insar_events import nisar
from insar_events.common import aoi, get_logger, land_cover, read_band, read_pairs

log = get_logger("bands")
C_SERIES = cfg.series_dir(142, "5x1")
C_EVENTS = cfg.events_dir(142, "5x1")


def polygons():
    ev = gpd.read_file(C_EVENTS / "events.gpkg").to_crs(cfg.WORK_CRS).sort_values("area_ha", ascending=False)
    lc = land_cover(cfg.WORK_CRS)
    excl = [g.buffer(cfg.EXCLUSION_BUFFER_M) for c in cfg.EXCLUDED_CLASSES for g in lc.get(c, [])]
    excl += [g.buffer(cfg.EXCLUSION_BUFFER_M) for g in ev.geometry]
    out = {"stable": aoi(cfg.WORK_CRS).difference(gpd.GeoSeries(excl).union_all())}
    for _, r in ev.iterrows():
        if r["area_ha"] >= cfg.MIN_EVENT_HA_BANDS:
            out[f"event {r['id']} ({r['area_ha']:.0f} ha, {r['start']} to {r['end']})"] = r.geometry
    out["urban"] = gpd.GeoSeries(lc["urban"]).union_all()
    return out


def contrast(g, M):
    ref = g[M["stable"] & np.isfinite(g)]
    med, sd = np.median(ref), np.std(ref)
    row = {"stable_median": float(med), "stable_sigma": float(sd)}
    for k, m in M.items():
        if k == "stable":
            continue
        v = g[m & np.isfinite(g)]
        row[k] = float((np.median(v) - med) / sd) if v.size >= 5 else np.nan
    return row


def _masks(P, shape_, tr):
    return {k: rasterize([(g, 1)], out_shape=shape_, transform=tr) == 1 for k, g in P.items()}


def run():
    cfg.BANDS_DIR.mkdir(parents=True, exist_ok=True)
    P = polygons()
    c_pairs = [p for p in read_pairs(C_SERIES) if p["step"] == "1" and cfg.MIN_DT <= int(p["dt"]) <= cfg.MAX_DT]
    rows = []
    for mode, st in nisar.stacks().items():
        looks = nisar.window(st["dx"])
        S, dates = st["S"], st["dates"]
        for a, b in zip(dates, dates[1:]):
            i, j = dates.index(a), dates.index(b)
            P1, P2 = (nisar.multilook(np.abs(S[k]) ** 2, looks) for k in (i, j))
            g = np.abs(nisar.multilook(S[i] * np.conj(S[j]), looks)) / np.sqrt(P1 * P2)
            g[~((P1 > 0) & (P2 > 0))] = np.nan
            tr = nisar.grid_transform(st["x"], st["y"], st["dx"], looks)
            dt = (date.fromisoformat(b) - date.fromisoformat(a)).days
            rows.append({"band": "L", "mode": mode, "ref": a, "sec": b, "dt": dt, "n_c_pairs": "",
                         **contrast(g, _masks(P, g.shape, tr))})
            cs = []
            for p in c_pairs:
                if p["ref"] >= a and p["sec"] <= b:
                    gc, trc, _, _ = read_band(p["dir"] + "/coherence.tif")
                    gc[gc <= 0] = np.nan
                    cs.append(contrast(gc, _masks(P, gc.shape, trc)))
            row = {"band": "C", "mode": "", "ref": a, "sec": b, "dt": dt, "n_c_pairs": len(cs)}
            for k in rows[-1]:
                if k not in row and cs:
                    vals = [c[k] for c in cs if np.isfinite(c[k])]
                    row[k] = float(np.mean(vals)) if vals else np.nan
            rows.append(row)
            log.info(f"{a} to {b} ({dt} d, mode {mode}): {len(cs)} C-band pairs")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(cfg.BANDS_DIR / "contrast.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return rows
