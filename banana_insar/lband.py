from datetime import date

import numpy as np

from . import config as cfg
from .common import aoi_geometry, logger, rasterize_geoms, read_coherence, write_csv, zones
from .hyp3 import pair_list
from .nisar import grid_transform, load_stacks, looks_for, pair_coherence

LOG = logger("lband")
OUT = cfg.OUTPUT / "band_contrast"


def polygons():
    import geopandas as gpd
    events = gpd.read_file(cfg.events_dir(**cfg.MAIN_SERIES) / "events.gpkg").to_crs(cfg.CRS)
    events = events.sort_values("area_ha", ascending=False)
    z = zones()
    excluded = [g.buffer(cfg.EXCLUSION_BUFFER_M) for c in cfg.EXCLUDED_CLASSES for g in z[c]]
    excluded += [g.buffer(cfg.EXCLUSION_BUFFER_M) for g in events.geometry]
    from shapely.ops import unary_union
    out = {"stable": aoi_geometry().difference(unary_union(excluded))}
    for _, r in events.iterrows():
        if r["area_ha"] >= 5:
            out[f"event {r['id']} ({r['area_ha']:.0f} ha, {r['start']} to {r['end']})"] = r.geometry
    out["urban"] = unary_union(z["urban"])
    return out


def contrast(g, masks):
    stable = g[masks["stable"] & np.isfinite(g)]
    median, sd = np.median(stable), np.std(stable)
    row = {"stable_median": float(median), "stable_sigma": float(sd)}
    for k, m in masks.items():
        if k == "stable":
            continue
        v = g[m & np.isfinite(g)]
        row[k] = float((np.median(v) - median) / sd) if v.size >= 5 else np.nan
        row[k + " | coherence"] = float(np.median(v)) if v.size >= 5 else np.nan
    return row


def _masks(polys, shape_, transform):
    return {k: rasterize_geoms([g], shape_, transform) for k, g in polys.items()}


def run():
    polys = polygons()
    rows = []
    for mode, st in load_stacks().items():
        looks = looks_for(st["dx"])
        transform = grid_transform(st["x"], st["y"], st["dx"], looks)
        for a, b in zip(range(len(st["dates"])), range(1, len(st["dates"]))):
            ref, sec = st["dates"][a], st["dates"][b]
            g = np.abs(pair_coherence(st["S"][a].astype(np.complex64), st["S"][b].astype(np.complex64), looks))
            dt = (date.fromisoformat(sec) - date.fromisoformat(ref)).days
            lrow = {"band": "L (NISAR HH)", "mode": mode[0], "ref": ref, "sec": sec, "dt": dt,
                    **contrast(g, _masks(polys, g.shape, transform))}
            c_rows = []
            for p in pair_list(**cfg.MAIN_SERIES, skip=1, dt_range=(5, 12)):
                if p["ref"] >= ref and p["sec"] <= sec:
                    gc, _, tc, _ = read_coherence(p["path"] / "coherence.tif")
                    c_rows.append(contrast(gc, _masks(polys, gc.shape, tc)))
            crow = {"band": "C (S1 VV, mean of 5-12 d pairs in the interval)", "mode": "", "ref": ref, "sec": sec,
                    "dt": dt, "c_pairs": len(c_rows)}
            for k in lrow:
                if k not in crow and c_rows:
                    vals = [c[k] for c in c_rows if k in c and np.isfinite(c[k])]
                    crow[k] = float(np.mean(vals)) if vals else np.nan
            rows += [lrow, crow]
            LOG.info(f"{ref} to {sec} ({dt} d, mode {mode[0]}): {len(c_rows)} C-band pairs")
    write_csv(OUT / "contrast.csv", rows)
    return rows


if __name__ == "__main__":
    run()
