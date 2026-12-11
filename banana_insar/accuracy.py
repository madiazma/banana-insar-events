import json
import sys
from datetime import date

import numpy as np

from . import config as cfg
from .common import banana_mask, logger, read_csv, write_csv

LOG = logger("accuracy")
OUT = cfg.OUTPUT / "accuracy"
SAMPLE_SIZE = {1: 100, 0: 200}
MIN_DISTANCE_M = 100
SEED = 20261210
SHEET_FIELDS = ["id", "lon", "lat", "cover (banana/other)", "canopy_removal (yes/no/uncertain)",
                "start_month (YYYY-MM)", "end_month (YYYY-MM)", "confidence (high/medium/low)", "notes"]


def sample():
    import rasterio
    from pyproj import Transformer
    rng = np.random.default_rng(SEED)
    with rasterio.open(cfg.events_dir(**cfg.MAIN_SERIES) / "pixels.tif") as d:
        label, start = d.read(1), d.read(2)
        transform, crs = d.transform, d.crs
    mask = banana_mask(label.shape, transform, crs)
    counts = {s: int(((label == s) & mask).sum()) for s in SAMPLE_SIZE}
    to_lonlat = Transformer.from_crs(crs, 4326, always_xy=True)
    rows = []
    for stratum, n in SAMPLE_SIZE.items():
        ii, jj = np.where((label == stratum) & mask)
        chosen = []
        for k in rng.permutation(len(ii)):
            x, y = transform * (jj[k] + 0.5, ii[k] + 0.5)
            if all((x - a) ** 2 + (y - b) ** 2 >= MIN_DISTANCE_M ** 2 for a, b, _ in chosen):
                chosen.append((x, y, k))
            if len(chosen) == n:
                break
        for x, y, k in chosen:
            lon, lat = to_lonlat.transform(x, y)
            rows.append({"x": round(x, 1), "y": round(y, 1), "lon": round(lon, 6), "lat": round(lat, 6),
                         "stratum": stratum,
                         "radar_start": str(np.datetime64("2025-01-01") + int(start[ii[k], jj[k]])) if stratum == 1 else ""})
    order = rng.permutation(len(rows))
    rows = [dict(id=f"P{n + 1:03d}", **rows[k]) for n, k in enumerate(order)]
    write_csv(OUT / "sample_key.csv", rows)
    write_csv(OUT / "interpretation_sheet.csv", [dict(zip(SHEET_FIELDS, [r["id"], r["lon"], r["lat"]] + [""] * 6))
                                                for r in rows])
    (OUT / "design.json").write_text(json.dumps({"stratum_pixels": counts, "sample_size": SAMPLE_SIZE,
                                                 "min_distance_m": MIN_DISTANCE_M, "seed": SEED}, indent=1),
                                     encoding="utf-8")
    LOG.info(f"{counts}, {len(rows)} points")


def chips(radius=30):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from .sentinel2 import TRANSFORM, load, ndvi
    folder = OUT / "chips"
    folder.mkdir(parents=True, exist_ok=True)
    dates, cube = load()
    dates = np.array([date.fromisoformat(d) for d in dates])
    nd = ndvi(cube)
    rows_, cols_ = cube.shape[2:]
    months = [(y, m) for y in (2025, 2026) for m in range(1, 13) if (y, m) <= (2026, 11)]
    inverse = ~TRANSFORM

    def window(i, j):
        i0 = min(max(i - radius, 0), rows_ - 2 * radius)
        j0 = min(max(j - radius, 0), cols_ - 2 * radius)
        return slice(i0, i0 + 2 * radius), slice(j0, j0 + 2 * radius), i - i0, j - j0

    html = ["<html><head><meta charset='utf-8'><title>Chips</title></head><body style='font-family:sans-serif'>",
            "<h2>Blind interpretation of banana canopy removal, 2025-2026</h2>",
            "<p>For each point (red cross, 20 m pixel) record in interpretation_sheet.csv the cover at the start, "
            "whether the canopy was removed, the start and end months and the confidence.</p>"]
    for p in read_csv(OUT / "interpretation_sheet.csv"):
        jf, if_ = inverse * (float(read_point(p["id"])["x"]), float(read_point(p["id"])["y"]))
        i, j = int(if_), int(jf)
        a, b, mi, mj = window(i, j)
        selected = []
        for y, m in months:
            ks = [k for k in range(len(dates)) if dates[k].year == y and dates[k].month == m]
            best = max(ks, key=lambda k: np.isfinite(cube[k, 2, a, b]).mean(), default=None)
            if best is not None and np.isfinite(cube[best, 2, a, b]).mean() >= 0.6:
                selected.append(best)
        ncols = 6
        nrows = int(np.ceil(max(len(selected), 1) / ncols))
        fig = plt.figure(figsize=(12, 2.05 * nrows + 2.4))
        for q, k in enumerate(selected):
            ax = fig.add_subplot(nrows + 1, ncols, q + 1)
            rgb = np.clip(cube[k, [2, 1, 0], a, b] / 0.15, 0, 1) ** 0.8
            ax.imshow(np.nan_to_num(np.moveaxis(rgb, 0, -1), nan=1.0))
            ax.plot(mj, mi, "r+", ms=10, mew=1.2)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(str(dates[k]), fontsize=8)
        ax = fig.add_subplot(nrows + 1, 1, nrows + 1)
        v = np.nanmedian(nd[:, i - 1:i + 2, j - 1:j + 2].reshape(len(dates), -1), axis=1)
        ok = np.isfinite(v) & (dates >= date(2024, 10, 1))
        ax.plot(dates[ok], v[ok], "o-", ms=3, lw=0.8, color="#1b7837")
        ax.set_ylim(-0.1, 1)
        ax.set_ylabel("NDVI")
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        fig.suptitle(f"{p['id']}   ({p['lat']}, {p['lon']})", fontsize=11)
        fig.tight_layout()
        fig.savefig(folder / f"{p['id']}.png", dpi=90)
        plt.close(fig)
        html.append(f"<h3 id='{p['id']}'>{p['id']}</h3><img src='chips/{p['id']}.png' style='max-width:100%'><hr>")
    html.append("</body></html>")
    (OUT / "index.html").write_text("\n".join(html), encoding="utf-8")


def read_point(point_id, _cache={}):
    if not _cache:
        _cache.update({r["id"]: r for r in read_csv(OUT / "sample_key.csv")})
    return _cache[point_id]


def assess():
    design = json.loads((OUT / "design.json").read_text(encoding="utf-8"))
    strata = {int(k): v for k, v in design["stratum_pixels"].items()}
    import csv
    with open(OUT / "interpretation_sheet.csv", encoding="utf-8-sig") as f:
        sheet = list(csv.DictReader(f))
    field = lambda r, prefix: next(v for k, v in r.items() if k.startswith(prefix)).strip().lower()
    used, uncertain = [], 0
    interpreted = {0: 0, 1: 0}
    other = {0: 0, 1: 0}
    for r in sheet:
        removal = field(r, "canopy_removal")
        if not removal:
            continue
        key = read_point(r["id"])
        s = int(key["stratum"])
        interpreted[s] += 1
        if field(r, "cover").startswith("other"):
            other[s] += 1
        if removal.startswith("unc"):
            uncertain += 1
            continue
        used.append((s, 1 if removal.startswith("y") else 0, r, key))
    total = sum(strata.values())
    w = {h: strata[h] / total for h in strata}
    n = {h: sum(1 for s, *_ in used if s == h) for h in strata}
    p = {(h, j): sum(1 for s, y, *_ in used if s == h and y == j) / n[h] for h in strata for j in (0, 1)}
    area = {(i, j): w[i] * p[(i, j)] for i in strata for j in (0, 1)}
    overall = area[(0, 0)] + area[(1, 1)]
    users = area[(1, 1)] / (area[(1, 0)] + area[(1, 1)])
    producers = area[(1, 1)] / (area[(0, 1)] + area[(1, 1)])
    errors = []
    for s, y, r, key in used:
        month = r.get("start_month (YYYY-MM)", "").strip()
        if s == 1 and y == 1 and month and key["radar_start"]:
            errors.append((date.fromisoformat(key["radar_start"]) - date.fromisoformat(month + "-15")).days)
    result = {"interpreted": sum(interpreted.values()), "uncertain": uncertain, "used": n,
              "area_proportions": {f"map{i}_ref{j}": round(area[(i, j)], 4) for i in strata for j in (0, 1)},
              "overall_accuracy": round(overall, 3), "users_accuracy_event": round(users, 3),
              "producers_accuracy_event": round(producers, 3),
              "f1_event": round(2 * users * producers / (users + producers), 3),
              "reference_event_area_ha": round((area[(0, 1)] + area[(1, 1)]) * total * 0.04, 1),
              "map_event_area_ha": round(strata[1] * 0.04, 1),
              "timing_error_median_d": float(np.median(errors)) if errors else None,
              "timing_error_median_abs_d": float(np.median(np.abs(errors))) if errors else None,
              "timing_points": len(errors),
              "mask_fraction_other_cover": round(sum(w[h] * other[h] / interpreted[h] for h in strata
                                                     if interpreted[h]), 3)}
    (OUT / "results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    LOG.info(result)
    return result


if __name__ == "__main__":
    {"sample": sample, "chips": chips, "assess": assess}[sys.argv[1]]()
