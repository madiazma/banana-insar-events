import collections
import json
import sys
from datetime import date

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
from pyproj import Transformer

from . import config as cfg
from .common import (aoi_geometry, banana_mask, bias_corrected_looks, effective_looks, projector, rasterize_geoms,
                     read_coherence, read_csv, read_raster, zones)
from .decorrelation import noise_floor, output_file
from .hyp3 import pair_list
from .sentinel2 import stretch, study_area_rgb

OUT = cfg.FIGURES_DIR
MM = 1 / 25.4
DOUBLE, SINGLE = 174 * MM, 84 * MM
plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.1, "savefig.dpi": 600})
C_BANANA, C_URBAN, C_PASTURE, C_STABLE = "#1f6fd1", "#6a4fc9", "#9a9890", "0.45"
C_CBAND, C_LBAND = "#d95f02", "#1f6fd1"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
CLASS_STYLE = {"airport": ("#e8496a", "Airport (apron)"), "runway": ("#f4f4f4", "Runway 15/33"),
               "urban": ("#8f7bff", "Urban"), "pasture": ("#f2b600", "Airfield grass")}
HALO = [pe.withStroke(linewidth=1.8, foreground="black")]
ORIGIN = date(2025, 1, 1)
DECORRELATION_PAIRS = [("2026-05-15", "2026-05-16"), ("2026-05-15", "2026-05-21"), ("2026-05-21", "2026-06-02")]
BAND_CONTRAST_EVENTS = (10, 5, 6, 14)
NDVI_EVENTS = ("E7", "E14", "E13")


def _aoi_bounds():
    return aoi_geometry().bounds


def _decimal(fmt="{:.1f}"):
    return matplotlib.ticker.FuncFormatter(lambda v, _: fmt.format(v))


def _date_axis(ax, every=3):
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=range(1, 13, every)))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda x, _: (lambda d: f"{MONTHS[d.month - 1]}\n{d.year}" if d.month <= every else MONTHS[d.month - 1])(
            mdates.num2date(x))))


def _clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="0.92", lw=0.5)
    ax.set_axisbelow(True)


def _letter(ax, text, x=0.012, y=0.985, box=True):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=10, weight="bold", va="top", ha="left", zorder=10,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none") if box else None)


def _map(ax, extent=None):
    x0, y0, x1, y1 = _aoi_bounds() if extent is None else extent
    ax.set_xlim(x0 / 1e3, x1 / 1e3)
    ax.set_ylim(y0 / 1e3, y1 / 1e3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("0.2")
        s.set_linewidth(0.6)


def _north(ax, fs=7):
    fig = ax.figure
    pos = ax.get_position()
    w_in, h_in = pos.width * fig.get_figwidth(), pos.height * fig.get_figheight()
    d = min(0.36, 0.24 * h_in)
    wf, hf = d / w_in, 1.3 * d / h_in
    s = ax.inset_axes([1 - wf - 0.025 * h_in / w_in, 1 - hf - 0.02, wf, hf])
    s.set_xlim(-1, 1)
    s.set_ylim(-1, 1.6)
    s.axis("off")
    s.set_zorder(12)
    s.add_patch(Polygon([(0, 0.85), (-0.5, -0.75), (0.5, -0.75)], closed=True, fc="black", ec="black", lw=0.4,
                        joinstyle="miter"))
    s.text(0, 0.98, "N", ha="center", va="bottom", fontsize=fs + 1, weight="bold", color="black")


def _scale_north(ax, km=2, frac=(0.04, 0.06), fs=7, north=True):
    xl, yl = ax.get_xlim(), ax.get_ylim()
    w, h = xl[1] - xl[0], yl[1] - yl[0]
    sx, sy = xl[0] + frac[0] * w, yl[0] + frac[1] * h
    height = 0.018 * h
    for k in range(4):
        ax.add_patch(Rectangle((sx + k * km / 4, sy), km / 4, height, facecolor="black" if k % 2 == 0 else "white",
                               edgecolor="black", lw=0.4, zorder=9))
    for k, t in ((0, "0"), (2, f"{km / 2:g}"), (4, f"{km:g} km")):
        ax.text(sx + k * km / 4, sy + height * 1.6, t, ha="center", va="bottom", fontsize=fs, color="white",
                path_effects=HALO, zorder=9)
    if north:
        _north(ax, fs)


def _class_outlines(ax, color="white", lw=0.5, classes=("airport", "runway", "urban", "pasture")):
    for c, geoms in zones().items():
        if c in classes:
            for g in geoms:
                for p in getattr(g, "geoms", [g]):
                    x, y = p.exterior.xy
                    ax.plot(np.array(x) / 1e3, np.array(y) / 1e3, color=color, lw=lw)


def _gray_background(ax):
    rgb, extent = study_area_rgb()
    ax.imshow(stretch(rgb).mean(axis=2), cmap="gray", vmin=0, vmax=1, extent=tuple(v / 1e3 for v in extent),
              interpolation="bilinear")


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("  ", OUT / f"{name}.png")


def figure1():
    import geopandas as gpd
    import rasterio
    rgb, extent = study_area_rgb()
    to_lonlat = Transformer.from_crs(cfg.CRS, 4326, always_xy=True)
    project = projector()
    width = 0.915
    map_height = DOUBLE * width * (extent[3] - extent[2]) / (extent[1] - extent[0])
    height = map_height + 0.62
    fig = plt.figure(figsize=(DOUBLE, height))
    ax = fig.add_axes([0.065, 0.56 / height, width, map_height / height])
    ax.imshow(stretch(rgb), extent=tuple(v / 1e3 for v in extent), interpolation="bilinear")
    _map(ax, (extent[0], extent[2], extent[1], extent[3]))
    with rasterio.open(cfg.events_dir(**cfg.MAIN_SERIES) / "pixels.tif") as d:
        shape_, transform, crs = (d.height, d.width), d.transform, d.crs
    m = banana_mask(shape_, transform, crs).astype(float)
    m[m == 0] = np.nan
    ext = (transform.c / 1e3, (transform.c + transform.a * shape_[1]) / 1e3,
           (transform.f + transform.e * shape_[0]) / 1e3, transform.f / 1e3)
    ax.imshow(m, extent=ext, cmap="Blues", vmin=0, vmax=1.6, alpha=0.18, interpolation="nearest", zorder=1)
    ax.contour(np.isfinite(m), levels=[0.5], extent=ext, colors="#08519c", linewidths=0.5, origin="upper")
    for c, geoms in zones().items():
        if c in CLASS_STYLE:
            for g in geoms:
                for p in getattr(g, "geoms", [g]):
                    x, y = p.exterior.xy
                    ax.fill(np.array(x) / 1e3, np.array(y) / 1e3, facecolor=CLASS_STYLE[c][0], alpha=0.6,
                            edgecolor="black", lw=0.4)
    bx0, by0, bx1, by1 = _aoi_bounds()
    ax.add_patch(Rectangle((bx0 / 1e3, by0 / 1e3), (bx1 - bx0) / 1e3, (by1 - by0) / 1e3, fill=False,
                           edgecolor="white", lw=1.2, ls=(0, (5, 2.5))))
    ymid, xmid = (extent[2] + extent[3]) / 2, (extent[0] + extent[1]) / 2
    lon0, _ = to_lonlat.transform(extent[0], ymid)
    lon1, _ = to_lonlat.transform(extent[1], ymid)
    _, lat0 = to_lonlat.transform(xmid, extent[2])
    _, lat1 = to_lonlat.transform(xmid, extent[3])
    lons = np.arange(np.ceil(lon0 * 50) / 50, lon1, 0.02)
    lats = np.arange(np.ceil(lat0 * 50) / 50, lat1, 0.02)
    lat_c, lon_c = (lat0 + lat1) / 2, (lon0 + lon1) / 2
    ax.set_xticks([project(v, lat_c)[0] / 1e3 for v in lons], [f"{abs(v):.2f}° W" for v in lons])
    ax.set_yticks([project(lon_c, v)[1] / 1e3 for v in lats], [f"{v:.2f}° N" for v in lats], rotation=90,
                  va="center")
    _scale_north(ax, km=2, frac=(0.03, 0.045), fs=7.5)
    countries = gpd.read_file("zip://" + str(cfg.COUNTRIES_ZIP))
    inset = fig.add_axes([0.07, 0.62, 0.17, 0.33])
    countries.plot(ax=inset, color="0.85", edgecolor="0.4", lw=0.3)
    countries[countries["ADMIN"] == "Colombia"].plot(ax=inset, color="0.65", edgecolor="0.2", lw=0.4)
    x0, y0, x1, y1 = cfg.AOI_BBOX
    inset.plot((x0 + x1) / 2, (y0 + y1) / 2, marker="s", ms=5, mfc="red", mec="black", mew=0.5)
    inset.add_patch(Rectangle((-77.5, 7.0), 1.5, 1.6, fill=False, ec="red", lw=0.6))
    inset.text(-76.0, 8.8, "Urabá", fontsize=6.5, ha="left")
    inset.set_xlim(-80, -66)
    inset.set_ylim(-4.5, 13)
    inset.set_xticks([])
    inset.set_yticks([])
    inset.set_facecolor("#dfeaf5")
    for s in inset.spines.values():
        s.set_linewidth(0.6)
    handles = [Patch(facecolor=CLASS_STYLE[c][0], edgecolor="black", lw=0.4, alpha=0.8, label=CLASS_STYLE[c][1])
               for c in ("airport", "runway", "urban", "pasture")]
    handles.append(Patch(facecolor="none", edgecolor="black", lw=0.9, ls=(0, (3, 1.5)), label="Study area (banana)"))
    handles.append(Patch(facecolor="#9ecae1", edgecolor="#08519c", lw=0.5, alpha=0.6,
                         label="Banana mask (detection domain)"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=7.5)
    _save(fig, "figure_1_study_area")


def figure2():
    pairs = list(DECORRELATION_PAIRS)
    pairs.append(sorted((p["ref"], p["sec"]) for p in pair_list(**cfg.COARSE_SERIES) if p["dt"] == 24)[0])
    folder = cfg.series_dir(**cfg.COARSE_SERIES) / "pairs"
    x0, y0, x1, y1 = _aoi_bounds()
    aspect = (y1 - y0) / (x1 - x0)
    panel = (DOUBLE - 0.78) / 4
    height = 2 * panel * aspect + 0.47
    fig = plt.figure(figsize=(DOUBLE, height))
    left = 0.2 / DOUBLE
    images = []
    for j, (r, s) in enumerate(pairs):
        phase, extent, _, _ = read_raster(folder / f"{r}_{s}" / "wrapped_phase.tif")
        g, _, _, _ = read_coherence(folder / f"{r}_{s}" / "coherence.tif")
        phase[~np.isfinite(g)] = np.nan
        dt = (np.datetime64(s) - np.datetime64(r)).astype(int)
        for i, (a, cmap, lim) in enumerate(((phase, "twilight", (-np.pi, np.pi)), (g, "gray", (0, 1)))):
            ax = fig.add_axes([left + j * panel / DOUBLE, (0.06 + (1 - i) * panel * aspect + 0.04 * (1 - i)) / height,
                               (panel - 0.04) / DOUBLE, panel * aspect / height])
            im = ax.imshow(a, extent=tuple(v / 1e3 for v in extent), cmap=cmap, vmin=lim[0], vmax=lim[1],
                           interpolation="nearest")
            _map(ax)
            _class_outlines(ax, color="black" if i == 0 else "#ffd23f", lw=0.4)
            _letter(ax, "abcdefgh"[i * 4 + j])
            if i == 0:
                ax.set_title(f"Δt = {dt} d\n{r[8:10]}-{r[5:7]}-{r[:4]} / {s[8:10]}-{s[5:7]}-{s[:4]}", fontsize=7.5,
                             pad=3)
            if j == 0:
                ax.set_ylabel(["Wrapped phase", "Coherence |γ|"][i], fontsize=8)
            if i == 1 and j == 0:
                _scale_north(ax, km=2, frac=(0.05, 0.07), fs=6)
            if j == 3:
                images.append((im, ax))
    for k, (im, ax) in enumerate(images):
        pos = ax.get_position()
        cax = fig.add_axes([pos.x1 + 0.012, pos.y0 + 0.08 * pos.height, 0.012, 0.84 * pos.height])
        cb = fig.colorbar(im, cax=cax)
        if k == 0:
            cb.set_ticks([-np.pi, 0, np.pi])
            cb.set_ticklabels(["−π", "0", "π"])
            cb.set_label("rad", fontsize=7.5, labelpad=1)
        else:
            cb.set_ticks([0, 0.5, 1])
            cb.ax.yaxis.set_major_formatter(_decimal())
        cb.ax.tick_params(labelsize=7, width=0.5, length=2)
        cb.outline.set_linewidth(0.5)
    _save(fig, "figure_2_decorrelation_maps")


def figure3():
    rows = read_csv(output_file(**cfg.COARSE_SERIES))
    n_eff = effective_looks(noise_floor(rows))
    fig, ax = plt.subplots(figsize=(SINGLE, 2.35))
    fig.subplots_adjust(left=0.15, right=0.8, bottom=0.17, top=0.97)
    style = {"urban": (C_URBAN, "s", "Urban"), "pasture": (C_PASTURE, "^", "Pasture"),
             "banana": (C_BANANA, "o", "Banana")}
    for c in ("urban", "pasture", "banana"):
        d = collections.defaultdict(list)
        for r in rows:
            if r["class"] == c and int(r["dt"]) in (1, 5, 6, 7, 12, 18, 24):
                d[int(r["dt"])].append(float(r["median_coherence"]))
        x = sorted(d)
        y = [float(bias_corrected_looks(np.median(d[k]), n_eff)) for k in x]
        color, marker, name = style[c]
        ax.plot(x, y, "-", marker=marker, ms=3.6, color=color, lw=1.6 if c == "banana" else 1.0, mec="white",
                mew=0.4, zorder=3 if c == "banana" else 2)
        if c == "pasture":
            ax.annotate(name, (x[0], y[0]), xytext=(5, 5), textcoords="offset points", ha="left", va="bottom",
                        color=color, fontsize=7.5)
        else:
            ax.annotate(name, (x[-1], y[-1]), xytext=(5, 3), textcoords="offset points", va="center", color=color,
                        fontsize=7.5, weight="bold" if c == "banana" else None)
    ax.set_xlim(0, 25.5)
    ax.set_xticks([1, 6, 12, 18, 24])
    ax.set_ylim(-0.02, 0.7)
    ax.set_xlabel("Temporal baseline, Δt (d)")
    ax.set_ylabel("Bias-corrected coherence, γ$_c$")
    ax.yaxis.set_major_formatter(_decimal())
    _clean(ax)
    _save(fig, "figure_3_decorrelation_curve")


def _event_ndvi(geometry, stable_label):
    import rasterio
    from rasterio.warp import Resampling, reproject
    from .sentinel2 import SHAPE, TRANSFORM, load, ndvi
    dates, cube = load()
    nd = ndvi(cube)
    with rasterio.open(cfg.events_dir(**cfg.MAIN_SERIES) / "pixels.tif") as d:
        label = np.full(SHAPE, np.nan, "float32")
        reproject(d.read(1), label, src_transform=d.transform, src_crs=d.crs, dst_transform=TRANSFORM,
                  dst_crs=d.crs, resampling=Resampling.nearest)
        crs = d.crs
    inside = rasterize_geoms([geometry], SHAPE, TRANSFORM)
    stable = banana_mask(SHAPE, TRANSFORM, crs) & (label == stable_label)
    out = []
    for k, d in enumerate(dates):
        v, s = nd[k][inside], nd[k][stable]
        if np.isfinite(v).mean() >= 0.5 and np.isfinite(s).mean() >= 0.5:
            out.append((date.fromisoformat(d), float(np.nanmedian(v)), float(np.nanmedian(s))))
    return out


def figure4():
    import geopandas as gpd
    import rasterio
    from .events import load
    folder = cfg.events_dir(**cfg.MAIN_SERIES)
    events = gpd.read_file(folder / "events.gpkg").to_crs(cfg.CRS)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    stack, times, transform, crs, _, _ = load(**cfg.MAIN_SERIES)
    dates = [date.fromordinal(ORIGIN.toordinal() + int(v)) for v in times]
    with rasterio.open(folder / "pixels.tif") as d:
        label = d.read(1)
    stable = banana_mask(stack.shape[1:], transform, crs) & (label == 0)
    main = events.sort_values("area_ha", ascending=False).iloc[0]
    inside = rasterize_geoms([main.geometry], stack.shape[1:], transform)
    start, end = date.fromisoformat(main["start"]), date.fromisoformat(main["end"])
    x0, y0, x1, y1 = _aoi_bounds()
    aspect = (y1 - y0) / (x1 - x0)
    width = DOUBLE * 0.8
    height = width * aspect + 2 * 1.35 + 0.55
    fig = plt.figure(figsize=(DOUBLE, height))
    ax = fig.add_axes([0.03, (2 * 1.35 + 0.5) / height, 0.8, width * aspect / height])
    _gray_background(ax)
    _map(ax)
    vmax = (date(2026, 11, 18) - ORIGIN).days
    cmap = plt.get_cmap("viridis")
    norm = matplotlib.colors.Normalize(0, vmax)
    for _, r in events.iterrows():
        d0 = (date.fromisoformat(r["start"]) - ORIGIN).days
        for p in getattr(r.geometry, "geoms", [r.geometry]):
            xs, ys = p.exterior.xy
            ax.fill(np.array(xs) / 1e3, np.array(ys) / 1e3, facecolor=cmap(norm(d0)), edgecolor="black", lw=0.4,
                    alpha=0.85)
    cx, cy = main.geometry.representative_point().coords[0]
    ax.annotate(f"Main event ({main['area_ha']:.0f} ha)", (cx / 1e3, cy / 1e3), xytext=(40, 40),
                textcoords="offset points", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9),
                arrowprops=dict(arrowstyle="-", color="black", lw=0.6))
    _scale_north(ax, km=1, frac=(0.03, 0.05), fs=7)
    _letter(ax, "a")
    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + 0.015, pos.y0 + 0.06 * pos.height, 0.018, 0.88 * pos.height])
    marks = ((2025, 1), (2025, 4), (2025, 7), (2025, 10), (2026, 1), (2026, 4), (2026, 7), (2026, 10))
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm, cmap), cax=cax,
                      ticks=[(date(y, m, 1) - ORIGIN).days for y, m in marks])
    cb.ax.set_yticklabels([f"{MONTHS[m - 1]} {y}" for y, m in marks])
    cb.set_label("Event start")
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=7)
    hb = 1.35 / height
    b = fig.add_axes([0.085, (1.35 + 0.42) / height, 0.9, hb * 0.82])
    c = fig.add_axes([0.085, 0.38 / height, 0.9, hb * 0.82], sharex=b)
    for a in (b, c):
        a.axvspan(start, end, color=C_BANANA, alpha=0.08, lw=0)
    b.plot(dates, [np.nanmedian(g[inside]) for g in stack], "-o", ms=2.2, color=C_BANANA, label="Main event")
    b.plot(dates, [np.nanmedian(g[stable]) for g in stack], "-", color=C_STABLE, label="Stable banana")
    b.axhline(summary["threshold"], color="black", ls=(0, (4, 2)), lw=0.7)
    b.text(dates[2], summary["threshold"] + 0.012, f"Event threshold ({summary['threshold']:.2f})", fontsize=7)
    b.set_ylabel("Coherence |γ|")
    b.set_ylim(0.25, 0.75)
    b.yaxis.set_major_formatter(_decimal())
    b.legend(frameon=False, loc="upper left", ncol=2)
    series = _event_ndvi(main.geometry, 0)
    c.plot([s[0] for s in series], [s[2] for s in series], "-o", ms=2.0, color=C_STABLE)
    c.plot([s[0] for s in series], [s[1] for s in series], "-o", ms=2.4, color=C_BANANA)
    c.set_ylabel("NDVI (Sentinel-2)")
    c.set_ylim(0.3, 0.9)
    c.yaxis.set_major_formatter(_decimal())
    _date_axis(c)
    plt.setp(b.get_xticklabels(), visible=False)
    for a, t in ((b, "b"), (c, "c")):
        _clean(a)
        _letter(a, t, x=-0.075, y=1.05, box=False)
    _save(fig, "figure_4_events")


def figure5():
    from scipy.stats import spearmanr
    nd = {r["id"]: r for r in read_csv(cfg.OUTPUT / "ndvi" / "ndvi_events.csv")}
    table = read_csv(cfg.OUTPUT / "event_table" / "events_20m.csv")
    series = json.loads((cfg.OUTPUT / "ndvi" / "series.json").read_text(encoding="utf-8"))
    x, y, area, names = [], [], [], []
    for e in table:
        r = nd[e["detector_id"]]
        if r["dndvi_minimum"] in ("", "nan"):
            continue
        x.append(float(e["excess_median"]))
        y.append(float(r["dndvi_minimum"]))
        area.append(float(e["area_ha"]))
        names.append(e["event"])
    x, y, area = map(np.array, (x, y, area))
    rho = spearmanr(x, y)
    fig, ax = plt.subplots(1, 2, figsize=(DOUBLE, 70 * MM), gridspec_kw={"width_ratios": [1, 1.5]})
    ax[0].axhline(-0.10, color="k", ls="--", lw=0.6)
    ax[0].scatter(x, y, s=12 + 2.2 * area, c=np.where(y <= -0.10, "#d95f02", "#7570b3"), alpha=0.75, edgecolor="k",
                  lw=0.4)
    for xi, yi, t in zip(x, y, names):
        ax[0].annotate(t, (xi, yi), xytext=(3, 3), textcoords="offset points", fontsize=6.5)
    ax[0].set_xlabel("Coherence excess above the noise floor")
    ax[0].set_ylabel("ΔNDVI (event − stable ring)")
    ax[0].text(0.03, 0.04, f"Spearman ρ = {rho.statistic:.2f}".replace("-", "−")
               + f" (p = {rho.pvalue:.2f}), n = {len(x)}", transform=ax[0].transAxes, fontsize=7)
    ax[0].text(0.01, 0.98, "a", transform=ax[0].transAxes, weight="bold", va="top", fontsize=10)
    colors = dict(zip(NDVI_EVENTS, ("#1b9e77", "#d95f02", "#7570b3")))
    by_name = {e["event"]: e for e in table}
    for name, color in colors.items():
        e = by_name[name]
        s = series[e["detector_id"]]
        ax[1].plot([date.fromisoformat(v[0]) for v in s], [v[1] - v[2] for v in s], "o-", ms=2.5, lw=0.9,
                   color=color, label=f"{name} ({float(e['area_ha']):.0f} ha)")
        ax[1].axvspan(date.fromisoformat(e["start"]), date.fromisoformat(e["end"]), color=color, alpha=0.12, lw=0)
    ax[1].axhline(0, color="0.5", lw=0.5)
    ax[1].set_ylabel("NDVI event − NDVI stable ring")
    ax[1].legend(frameon=False, fontsize=7, loc="lower left")
    ax[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax[1].set_xlim(date(2024, 12, 1), date(2026, 11, 30))
    ax[1].text(0.01, 0.98, "b", transform=ax[1].transAxes, weight="bold", va="top", fontsize=10)
    fig.tight_layout()
    _save(fig, "figure_5_ndvi_response")


def figure6():
    import geopandas as gpd
    import rasterio
    with rasterio.open(cfg.events_dir(**cfg.COARSE_SERIES) / "pixels.tif") as d:
        transform, shape_ = d.transform, (d.height, d.width)

    def raster(series):
        g = gpd.read_file(cfg.events_dir(**series) / "events.gpkg").to_crs(cfg.CRS)
        return rasterize_geoms(list(g.geometry), shape_, transform)
    desc, asc = raster(cfg.COARSE_SERIES), raster(cfg.ASCENDING_SERIES)
    ha = (transform.a ** 2) / 1e4
    cat = np.zeros(shape_, "uint8")
    cat[desc & asc] = 1
    cat[desc & ~asc] = 2
    cat[asc & ~desc] = 3
    areas = [round(float((cat == k).sum() * ha)) for k in (1, 2, 3)]
    iou = (desc & asc).sum() / (desc | asc).sum()
    colors = ["#1b9e77", "#d95f02", "#386cb0"]
    x0, y0, x1, y1 = _aoi_bounds()
    aspect = (y1 - y0) / (x1 - x0)
    height = DOUBLE * 0.99 * aspect + 0.42
    fig = plt.figure(figsize=(DOUBLE, height))
    ax = fig.add_axes([0.005, 0.4 / height, 0.99, DOUBLE * 0.99 * aspect / height])
    _gray_background(ax)
    rgba = np.zeros(shape_ + (4,))
    for k, color in enumerate(colors, 1):
        rgba[cat == k] = (*matplotlib.colors.to_rgb(color), 0.8)
    extent = (transform.c, transform.c + shape_[1] * transform.a, transform.f + shape_[0] * transform.e, transform.f)
    ax.imshow(rgba, extent=tuple(v / 1e3 for v in extent), interpolation="nearest")
    _map(ax)
    _scale_north(ax, km=2, frac=(0.03, 0.05), fs=7)
    handles = [Patch(fc=colors[0], ec="none", label=f"Both geometries ({areas[0]} ha)"),
               Patch(fc=colors[1], ec="none", label=f"Descending only, orbit 142 ({areas[1]} ha)"),
               Patch(fc=colors[2], ec="none", label=f"Ascending only, orbit 48 ({areas[2]} ha)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.4)
    print(f"   IoU {iou:.2f}, areas {areas}")
    _save(fig, "figure_6_geometry_agreement")


def figure7():
    rows = read_csv(cfg.OUTPUT / "band_contrast" / "contrast.csv")
    columns = [k for k in rows[0] if k.startswith("event") and "|" not in k]
    order = [next(k for k in columns if k.startswith(f"event {i} (")) for i in BAND_CONTRAST_EVENTS] + ["urban"]
    label = lambda k: "Urban (control)" if k == "urban" else f"{k.split('(')[1].split(' ha')[0]} ha event"
    fig, axs = plt.subplots(2, 3, figsize=(DOUBLE, 3.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.95, bottom=0.11, wspace=0.08, hspace=0.25)
    for a, k, t in zip(axs.flat, order, "abcde"):
        for band, color, marker, name in (("C", C_CBAND, "s", "C-band (Sentinel-1 VV)"),
                                          ("L", C_LBAND, "o", "L-band (NISAR HH)")):
            sel = [r for r in rows if r["band"].startswith(band) and r.get(k, "") not in ("", "nan")]
            x = [date.fromisoformat(r["ref"]) + (date.fromisoformat(r["sec"]) - date.fromisoformat(r["ref"])) / 2
                 for r in sel]
            o = np.argsort(x)
            a.plot(np.array(x)[o], np.array([float(r[k]) for r in sel])[o], "-", marker=marker, ms=3, color=color,
                   mec="white", mew=0.3, label=name)
        a.axhline(0, color="0.3", lw=0.5)
        a.axhline(3, color="black", ls=(0, (4, 2)), lw=0.6)
        a.set_title(label(k), fontsize=8, pad=3, loc="left", x=0.09)
        _clean(a)
        _letter(a, t, x=0.0, y=1.08, box=False)
        a.xaxis.set_major_locator(mdates.MonthLocator())
        a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: MONTHS[mdates.num2date(v).month - 1]))
    for a in axs[:, 0]:
        a.set_ylabel("Contrast z")
    axs[0, 2].xaxis.set_tick_params(labelbottom=True)
    legend_ax = axs[1, 2]
    legend_ax.axis("off")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    handles.append(Line2D([], [], color="black", ls=(0, (4, 2)), lw=0.6))
    labels.append("z = 3")
    legend_ax.legend(handles, labels, loc="center", frameon=False, fontsize=8, title="June to October 2026",
                     title_fontsize=8)
    _save(fig, "figure_7_band_contrast")


FIGURES = {"1": figure1, "2": figure2, "3": figure3, "4": figure4, "5": figure5, "6": figure6, "7": figure7}

if __name__ == "__main__":
    for key in sys.argv[1:] or FIGURES:
        print("Figure", key)
        FIGURES[key]()
