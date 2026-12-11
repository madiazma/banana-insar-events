import numpy as np
from scipy.stats import pearsonr, spearmanr

from . import config as cfg
from .common import Geocoder, logger, multilook, rasterize_geoms, write_csv, zones
from .hyp3 import pair_list
from .slc import PAIRS, boxcar_coherence, flattened_stack, noise_floor

LOG = logger("estimators")
OUT = cfg.OUTPUT / "estimators"
WINDOWS = [(4, 16), (8, 32), (16, 64), (32, 128)]
RESOLUTION = 40.0


def _hyp3_path(series, ref, sec):
    for p in pair_list(**series):
        if p["ref"] == ref and p["sec"] == sec:
            return p["path"] / "coherence.tif"


def _resample(path, transform, shape_, crs, resampling):
    import rasterio
    from rasterio.warp import reproject
    with rasterio.open(path) as d:
        dst = np.full(shape_, np.nan, "float32")
        src = d.read(1).astype("float32")
        src[src <= 0] = np.nan
        reproject(src, dst, src_transform=d.transform, src_crs=d.crs, dst_transform=transform, dst_crs=crs,
                  resampling=resampling, src_nodata=np.nan, dst_nodata=np.nan)
    return dst


def land_cover(transform, shape_):
    import rasterio
    from rasterio.warp import Resampling, reproject
    z = zones()
    out = {c: rasterize_geoms(z[c], shape_, transform) for c in ("urban", "pasture", "banana")}
    label = np.full(shape_, np.nan, "float32")
    with rasterio.open(cfg.events_dir(**cfg.COARSE_SERIES) / "pixels.tif") as d:
        reproject(d.read(1), label, src_transform=d.transform, src_crs=d.crs, dst_transform=transform,
                  dst_crs=cfg.CRS, resampling=Resampling.nearest)
    out["banana"] &= label == 0
    return out


def compare():
    from rasterio.warp import Resampling
    OUT.mkdir(parents=True, exist_ok=True)
    class_rows, pixel_rows, clouds = [], [], {}
    for season in cfg.SEASONS:
        stack, flat, valid, lat, lon, dates = flattened_stack(season)
        for looks in WINDOWS:
            floor, n_eff = noise_floor(stack, looks)
            gamma = boxcar_coherence(flat, looks)
            geo = Geocoder(multilook(lat, looks), multilook(lon, looks), cfg.CRS, cfg.AOI_BBOX, RESOLUTION)
            cover = land_cover(geo.transform, geo.shape)
            ok_grid = geo(multilook(valid.astype("float32"), looks)) > 0.9
            for key, (a, b) in PAIRS.items():
                ref, sec = dates[a], dates[b]
                dt = int((np.datetime64(sec) - np.datetime64(ref)).astype(int))
                products = {"boxcar": np.where(ok_grid, geo(gamma[key]), np.nan)}
                if looks == WINDOWS[0]:
                    for series, name in ((cfg.COARSE_SERIES, "hyp3_40m"), (cfg.MAIN_SERIES, "hyp3_20m")):
                        products[name] = _resample(_hyp3_path(series, ref, sec), geo.transform, geo.shape, cfg.CRS,
                                                   Resampling.average)
                    ok = np.isfinite(products["boxcar"]) & np.isfinite(products["hyp3_40m"]) & \
                        (cover["banana"] | cover["urban"] | cover["pasture"])
                    rho = spearmanr(products["boxcar"][ok], products["hyp3_40m"][ok]).statistic
                    pixel_rows.append({"season": season, "pair": f"{ref}_{sec}", "dt": dt, "n": int(ok.sum()),
                                       "spearman": round(float(rho), 3)})
                    np.savez_compressed(OUT / f"grid_{season}_{key}.npz",
                                        transform=np.array(list(geo.transform)[:6]), **products)
                    clouds[(season, key)] = (products["boxcar"][ok], products["hyp3_40m"][ok],
                                             np.where(cover["urban"][ok], 2, np.where(cover["pasture"][ok], 1, 0)))
                for name, g in products.items():
                    for c, m in cover.items():
                        v = g[m & np.isfinite(g)]
                        q1, q2, q3 = np.percentile(v, (25, 50, 75))
                        box = name == "boxcar"
                        class_rows.append({"season": season, "pair": f"{ref}_{sec}", "dt": dt, "product": name,
                                           "window": f"{looks[0]}x{looks[1]}" if box else "",
                                           "boxcar_floor": round(floor, 3) if box else "",
                                           "effective_looks": round(n_eff) if box else "", "class": c,
                                           "n": int(v.size), "p25": round(q1, 3), "median": round(q2, 3),
                                           "p75": round(q3, 3),
                                           "median_bias_corrected": round(float(np.sqrt(max(q2 ** 2 - floor ** 2, 0))), 3)
                                           if box else ""})
            LOG.info(f"{season} {looks}: floor {floor:.3f}, effective looks {n_eff:.0f}")
    write_csv(OUT / "classes.csv", class_rows)
    write_csv(OUT / "pixels.csv", pixel_rows)
    figure(clouds, pixel_rows)


def figure(clouds, pixel_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(10, 6.6), sharex=True, sharey=True)
    colors = {0: "#2a9d8f", 1: "#e9c46a", 2: "#6d597a"}
    names = {0: "Banana", 1: "Pasture", 2: "Urban"}
    for i, season in enumerate(cfg.SEASONS):
        rows = [r for r in pixel_rows if r["season"] == season]
        for j, key in enumerate(PAIRS):
            x, y, c = clouds[(season, key)]
            a = ax[i, j]
            for k in (0, 1, 2):
                a.scatter(x[c == k], y[c == k], s=3, alpha=0.35 if k == 0 else 0.8, color=colors[k], label=names[k],
                          rasterized=True)
            a.plot([0, 1], [0, 1], "k--", lw=0.7)
            r = rows[j]
            a.set_title(f"{r['pair'].replace('_', ' / ')} ({r['dt']} d), ρ = {r['spearman']:.2f}", fontsize=8.5)
            a.set_xlim(0, 1)
            a.set_ylim(0, 1)
    for a in ax[-1]:
        a.set_xlabel("Boxcar coherence (SNAP stack, 4 × 16 looks)")
    for a in ax[:, 0]:
        a.set_ylabel("HyP3 coherence (10 × 2 looks)")
    ax[0, 0].legend(markerscale=4, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "figure_S1_estimators.png", dpi=300)
    plt.close(fig)


def events():
    import geopandas as gpd
    from affine import Affine
    ev = gpd.read_file(cfg.events_dir(**cfg.MAIN_SERIES) / "events.gpkg")
    rows = []
    for f in sorted(OUT.glob("grid_*.npz")):
        z = np.load(f)
        transform, shape_ = Affine(*z["transform"]), z["boxcar"].shape
        _, season, key = f.stem.split("_")
        all_events = rasterize_geoms(list(ev.geometry.buffer(40)), shape_, transform)
        for _, e in ev.iterrows():
            m = rasterize_geoms([e.geometry], shape_, transform)
            if m.sum() < 3:
                continue
            row = {"season": season, "pair": key, "event": int(e["id"]), "start": e["start"], "end": e["end"],
                   "pixels_40m": int(m.sum())}
            for p in ("boxcar", "hyp3_40m", "hyp3_20m"):
                row[p] = round(float(np.nanmedian(z[p][m])), 3)
                row[p + "_stable"] = round(float(np.nanmedian(z[p][~all_events])), 3)
                row[p + "_stable_sd"] = round(float(np.nanstd(z[p][~all_events])), 3)
                row["z_" + p] = round((row[p] - row[p + "_stable"]) / row[p + "_stable_sd"], 2)
            rows.append(row)
    write_csv(OUT / "events.csv", rows)
    x = np.array([r["z_boxcar"] for r in rows])
    y = np.array([r["z_hyp3_40m"] for r in rows])
    LOG.info(f"{len(rows)} event-pair combinations, r = {pearsonr(x, y)[0]:.2f}, rho = {spearmanr(x, y).statistic:.2f}")
    return rows


if __name__ == "__main__":
    compare()
    events()
