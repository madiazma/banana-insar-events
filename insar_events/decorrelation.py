"""Median coherence by land-cover class and temporal baseline, and the estimator noise floor."""
import csv
import json

import numpy as np

import config as cfg
from insar_events.common import class_masks, get_logger, read_band, read_pairs

log = get_logger("decorrelation")
CLASSES = ["airport", "runway", "urban", "pasture", "banana", "AOI"]


def noise_floor(rows):
    """Median coherence of banana and pasture in pairs of 18 days or more, when both are fully decorrelated."""
    v = [r["median_coherence"] for r in rows
         if r["class"] in ("banana", "pasture") and r["dt"] >= cfg.LONG_DT and np.isfinite(r["median_coherence"])]
    return float(np.median(v)) if v else np.nan


def run():
    out = cfg.SERIES_DIR / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    rows, masks, grid = [], None, None
    for p in read_pairs(cfg.SERIES_DIR):
        g, tr, crs, _ = read_band(f"{p['dir']}/coherence.tif")
        if masks is None:
            masks, grid = class_masks(g.shape, tr, crs), (g.shape, tr)
        elif (g.shape, tr) != grid:
            log.warning(f"{p['ref']}_{p['sec']}: different grid, skipped")
            continue
        g[(g <= 0) | (g > 1)] = np.nan
        for c in CLASSES:
            v = g[masks[c]]
            v = v[np.isfinite(v)]
            rows.append({"ref": p["ref"], "sec": p["sec"], "dt": int(p["dt"]), "step": int(p["step"]), "class": c,
                         "n": int(v.size), "median_coherence": float(np.median(v)) if v.size else np.nan})
    with open(out / "coherence_by_class.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    floor = noise_floor(rows)
    (out / "noise_floor.json").write_text(json.dumps({"noise_floor": floor}, indent=1), encoding="utf-8")
    log.info(f"{len(rows) // len(CLASSES)} pairs, noise floor {floor:.3f}")
    return rows, floor
