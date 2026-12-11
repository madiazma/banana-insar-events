import numpy as np

from . import config as cfg
from .common import class_masks, logger, read_coherence, write_csv
from .hyp3 import pair_list

LOG = logger("decorrelation")
CLASSES = ("airport", "runway", "urban", "pasture", "banana", "aoi")


def output_file(looks=None, orbit=None):
    return cfg.series_dir(looks, orbit) / "coherence_by_class.csv"


def run(looks=None, orbit=None):
    rows, masks, grid = [], None, None
    for p in pair_list(looks, orbit):
        g, _, transform, crs = read_coherence(p["path"] / "coherence.tif")
        g[g > 1] = np.nan
        if masks is None:
            masks, grid = class_masks(g.shape, transform, crs), (g.shape, transform)
        elif (g.shape, transform) != grid:
            LOG.warning(f"{p['ref']}_{p['sec']}: different grid, skipped")
            continue
        for c in CLASSES:
            v = g[masks[c]]
            v = v[np.isfinite(v)]
            rows.append({"ref": p["ref"], "sec": p["sec"], "dt": p["dt"], "skip": p["skip"], "class": c,
                         "n": int(v.size), "median_coherence": float(np.median(v)) if v.size else np.nan})
    write_csv(output_file(looks, orbit), rows)
    LOG.info(f"{len(rows) // len(CLASSES)} pairs written to {output_file(looks, orbit)}")
    return rows


def noise_floor(rows):
    v = [float(r["median_coherence"]) for r in rows
         if r["class"] in ("banana", "pasture") and int(r["dt"]) >= 18 and np.isfinite(float(r["median_coherence"]))]
    return float(np.median(v))


if __name__ == "__main__":
    run()
