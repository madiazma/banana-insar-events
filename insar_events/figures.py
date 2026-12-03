"""Manuscript figures (174 mm double column, 84 mm single column, Times New Roman 8 pt, PNG 600 dpi and PDF)."""
import collections
import csv
import json
import urllib.request
from datetime import date

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as md
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from shapely.geometry import shape
from shapely.ops import transform as stransform

import config as cfg
from insar_events import events as ev
from insar_events.common import aoi, banana_mask, days, effective_looks, land_cover, read_pairs

OUT = cfg.FIGURES_DIR
MM = 1 / 25.4
DOUBLE, SINGLE = 174 * MM, 84 * MM
plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.1, "savefig.dpi": 600})
C_BANANA, C_URBAN, C_PASTURE, C_STABLE = "#1f6fd1", "#6a4fc9", "#9a9890", "0.45"
C_BAND_C, C_BAND_L = "#d95f02", "#1f6fd1"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
HALO = [pe.withStroke(linewidth=1.8, foreground="black")]
CLASS_STYLE = {"airport": ("#e8496a", "Airport (apron)"), "runway": ("#f4f4f4", "Runway 15/33"),
               "urban": ("#8f7bff", "Urban"), "pasture": ("#f2b600", "Airfield grass")}
T4326 = Transformer.from_crs(4326, cfg.WORK_CRS, always_xy=True).transform
AOI_UTM = aoi(cfg.WORK_CRS)
LC = land_cover(cfg.WORK_CRS)
MARGIN = 1200.0


def _decimal(fmt="{:.1f}"):
    return matplotlib.ticker.FuncFormatter(lambda v, _: fmt.format(v))


def _date_axis(ax, every=3):
    ax.xaxis.set_major_locator(md.MonthLocator(bymonth=range(1, 13, every)))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda x, _: (lambda d: f"{MONTHS[d.month - 1]}\n{d.year}" if d.month <= every else MONTHS[d.month - 1])(
            md.num2date(x))))


def _clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="0.92", lw=0.5)
    ax.set_axisbelow(True)


def _letter(ax, t, x=0.012, y=0.985, box=True):
    ax.text(x, y, t, transform=ax.transAxes, fontsize=10, weight="bold", va="top", ha="left", zorder=10,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none") if box else None)


def _map(ax, ext=None):
    x0, y0, x1, y1 = AOI_UTM.bounds if ext is None else ext
    ax.set_xlim(x0 / 1e3, x1 / 1e3)
    ax.set_ylim(y0 / 1e3, y1 / 1e3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("0.2")
        s.set_linewidth(0.6)


def _north(ax, fs=7):
    fig, pos = ax.figure, ax.get_position()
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


def _scale_north(ax, km=2, frac=(0.04, 0.06), fs=7, north=True, color="white"):
    xl, yl = ax.get_xlim(), ax.get_ylim()
    w, h = xl[1] - xl[0], yl[1] - yl[0]
    sx, sy, height = xl[0] + frac[0] * w, yl[0] + frac[1] * h, 0.018 * h
    for k in range(4):
        ax.add_patch(Rectangle((sx + k * km / 4, sy), km / 4, height, facecolor="black" if k % 2 == 0 else "white",
                               edgecolor="black", lw=0.4, zorder=9))
    for k, t in ((0, "0"), (2, f"{km / 2:g}"), (4, f"{km:g} km")):
        ax.text(sx + k * km / 4, sy + height * 1.6, t, ha="center", va="bottom", fontsize=fs, color=color,
                path_effects=HALO if color == "white" else None, zorder=9)
    if north:
        _north(ax, fs)


def _outlines(ax, color="white", lw=0.5):
    for c in ("airport", "runway", "urban", "pasture"):
        for g in LC.get(c, []):
            for p in getattr(g, "geoms", [g]):
                x, y = p.exterior.xy
                ax.plot(np.array(x) / 1e3, np.array(y) / 1e3, color=color, lw=lw)


def _s2_rgb():
    """True-colour Sentinel-2 mosaic of the AOI with a context margin (cached)."""
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "s2_rgb.npz"
    if cache.exists():
        d = np.load(cache)
        return d["rgb"], tuple(d["ext"])
    x0, y0, x1, y1 = AOI_UTM.bounds
    x0, y0 = np.floor((x0 - MARGIN) / 10) * 10, np.floor((y0 - MARGIN) / 10) * 10
    x1, y1 = np.ceil((x1 + MARGIN) / 10) * 10, np.ceil((y1 + MARGIN) / 10) * 10
    shape_ = (int((y1 - y0) / 10), int((x1 - x0) / 10))
    bands = [np.zeros(shape_, "float32") for _ in range(3)]
    for n, scene in enumerate(cfg.S2_RGB_SCENES):
        item = json.load(urllib.request.urlopen(urllib.request.Request(
            f"{cfg.S2_STAC}/collections/sentinel-2-l2a/items/{scene}", headers={"User-Agent": cfg.USER_AGENT}),
            timeout=120))
        for k, b in enumerate(("red", "green", "blue")):
            with rasterio.open(item["assets"][b]["href"]) as d:
                w = from_bounds(x0, y0, x1, y1, d.transform)
                a = d.read(1, window=w, out_shape=shape_, boundless=True, fill_value=0).astype("float32")
            if n > 0:
                overlap = (bands[k] > 0) & (a > 0)
                if overlap.sum() > 1000:
                    ref, new = bands[k][overlap], a[overlap]
                    a = np.where(a > 0, (a - new.mean()) / (new.std() + 1e-6) * ref.std() + ref.mean(), 0)
            bands[k] = np.where(bands[k] > 0, bands[k], a)
    tr = from_origin(x0, y1, 10, 10)
    rgb = np.dstack(bands)
    ext = (tr.c, tr.c + rgb.shape[1] * tr.a, tr.f + rgb.shape[0] * tr.e, tr.f)
    np.savez_compressed(cache, rgb=rgb, ext=np.array(ext))
    return rgb, ext


def _stretch(rgb):
    out = np.zeros_like(rgb)
    for k in range(3):
        lo, hi = np.percentile(rgb[..., k][rgb[..., k] > 0], (1.5, 98.5))
        out[..., k] = np.clip((rgb[..., k] - lo) / (hi - lo), 0, 1)
    return out ** 0.85


def _grey_background(ax):
    rgb, ext = _s2_rgb()
    ax.imshow(_stretch(rgb).mean(axis=2), cmap="gray", vmin=0, vmax=1, extent=tuple(v / 1e3 for v in ext),
              interpolation="bilinear")


def _read(path):
    with rasterio.open(path) as d:
        a = d.read(1).astype(float)
        if d.nodata is not None and not np.isnan(d.nodata):
            a[a == d.nodata] = np.nan
        b = d.bounds
        return a, (b.left, b.right, b.bottom, b.top)


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def figure1():
    rgb, ext = _s2_rgb()
    inv = Transformer.from_crs(cfg.WORK_CRS, 4326, always_xy=True)
    fm = 0.915
    h_map = DOUBLE * fm * (ext[3] - ext[2]) / (ext[1] - ext[0])
    height = h_map + 0.62
    fig = plt.figure(figsize=(DOUBLE, height))
    ax = fig.add_axes([0.065, 0.56 / height, fm, h_map / height])
    ax.imshow(_stretch(rgb), extent=tuple(v / 1e3 for v in ext), interpolation="bilinear")
    _map(ax, (ext[0], ext[2], ext[1], ext[3]))
    for c, (col, _) in CLASS_STYLE.items():
        for g in LC.get(c, []):
            for p in getattr(g, "geoms", [g]):
                x, y = p.exterior.xy
                ax.fill(np.array(x) / 1e3, np.array(y) / 1e3, facecolor=col, alpha=0.6, edgecolor="black", lw=0.4)
    bx0, by0, bx1, by1 = AOI_UTM.bounds
    ax.add_patch(Rectangle((bx0 / 1e3, by0 / 1e3), (bx1 - bx0) / 1e3, (by1 - by0) / 1e3, fill=False,
                           edgecolor="white", lw=1.2, ls=(0, (5, 2.5))))
    ymid, xmid = (ext[2] + ext[3]) / 2, (ext[0] + ext[1]) / 2
    lon0, _ = inv.transform(ext[0], ymid)
    lon1, _ = inv.transform(ext[1], ymid)
    _, la0 = inv.transform(xmid, ext[2])
    _, la1 = inv.transform(xmid, ext[3])
    lons = np.arange(np.ceil(lon0 * 50) / 50, lon1, 0.02)
    lats = np.arange(np.ceil(la0 * 50) / 50, la1, 0.02)
    lat_c, lon_c = (la0 + la1) / 2, (lon0 + lon1) / 2
    ax.set_xticks([T4326(v, lat_c)[0] / 1e3 for v in lons], [f"{abs(v):.2f}° W" for v in lons])
    ax.set_yticks([T4326(lon_c, v)[1] / 1e3 for v in lats], [f"{v:.2f}° N" for v in lats], rotation=90, va="center")
    _scale_north(ax, km=2, frac=(0.03, 0.045), fs=7.5)
    h = [Patch(facecolor=col, edgecolor="black", lw=0.4, alpha=0.8, label=lab) for col, lab in CLASS_STYLE.values()]
    h.append(Patch(facecolor="none", edgecolor="black", lw=0.9, ls=(0, (3, 1.5)), label="Study area (banana)"))
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.065 + fm / 2, 0.0), ncol=3, frameon=False,
               handlelength=1.8, fontsize=7.5, columnspacing=2.0)
    _save(fig, "figure_1_study_area")


def figure2():
    series = cfg.series_dir(142, "10x2")
    P = read_pairs(series)
    pairs = [("2026-05-15", "2026-05-16"), ("2026-05-15", "2026-05-21"), ("2026-05-21", "2026-06-02"),
             sorted((p["ref"], p["sec"]) for p in P if p["dt"] == "24")[0]]
    x0, y0, x1, y1 = AOI_UTM.bounds
    asp = (y1 - y0) / (x1 - x0)
    w_pan = (DOUBLE - 0.78) / 4
    H = 2 * w_pan * asp + 0.47
    fig = plt.figure(figsize=(DOUBLE, H))
    left, sep = 0.2 / DOUBLE, 0.02
    ims = []
    for j, (r, s) in enumerate(pairs):
        phase, ext = _read(series / "pairs" / f"{r}_{s}" / "wrapped_phase.tif")
        g, _ = _read(series / "pairs" / f"{r}_{s}" / "coherence.tif")
        phase[(g <= 0) | ~np.isfinite(g)] = np.nan
        g[g <= 0] = np.nan
        dt = (np.datetime64(s) - np.datetime64(r)).astype(int)
        for i, (a, cmap, lim) in enumerate(((phase, "twilight", (-np.pi, np.pi)), (g, "gray", (0, 1)))):
            ax = fig.add_axes([left + j * w_pan / DOUBLE, (0.06 + (1 - i) * w_pan * asp + 0.04 * (1 - i)) / H,
                               (w_pan - 0.04) / DOUBLE, w_pan * asp / H])
            im = ax.imshow(a, extent=tuple(v / 1e3 for v in ext), cmap=cmap, vmin=lim[0], vmax=lim[1],
                           interpolation="nearest")
            _map(ax)
            _outlines(ax, color="black" if i == 0 else "#ffd23f", lw=0.4)
            _letter(ax, "abcdefgh"[i * 4 + j])
            if i == 0:
                ax.set_title(f"Δt = {dt} d\n{r} / {s}", fontsize=7.5, pad=3)
            if j == 0:
                ax.set_ylabel(["Wrapped phase", "Coherence |γ|"][i], fontsize=8)
            if i == 1 and j == 0:
                _scale_north(ax, km=2, frac=(0.05, 0.07), fs=6)
            if j == 3:
                ims.append((im, ax))
    for k, (im, ax) in enumerate(ims):
        pos = ax.get_position()
        cb = fig.colorbar(im, cax=fig.add_axes([pos.x1 + 0.012, pos.y0 + 0.08 * pos.height, 0.012, 0.84 * pos.height]))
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
    path = cfg.series_dir(142, "10x2") / "analysis" / "coherence_by_class.csv"
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    floor = np.median([float(r["median_coherence"]) for r in rows
                       if r["class"] in ("banana", "pasture") and int(r["dt"]) >= cfg.LONG_DT])
    L = effective_looks(floor)
    debias = lambda g: float(np.sqrt(max((L * g * g - 1) / (L - 1), 0)))
    fig, ax = plt.subplots(figsize=(SINGLE, 2.35))
    fig.subplots_adjust(left=0.15, right=0.8, bottom=0.17, top=0.97)
    style = {"urban": (C_URBAN, "s", "Urban"), "pasture": (C_PASTURE, "^", "Pasture"), "banana": (C_BANANA, "o", "Banana")}
    for c in ("urban", "pasture", "banana"):
        d = collections.defaultdict(list)
        for r in rows:
            if r["class"] == c and int(r["dt"]) in (1, 5, 6, 7, 12, 18, 24):
                d[int(r["dt"])].append(float(r["median_coherence"]))
        x = sorted(d)
        y = [debias(np.median(d[k])) for k in x]
        col, mk, lab = style[c]
        ax.plot(x, y, "-", marker=mk, ms=3.6, color=col, lw=1.6 if c == "banana" else 1.0, mec="white", mew=0.4,
                zorder=3 if c == "banana" else 2)
        if c == "pasture":
            ax.annotate(lab, (x[0], y[0]), xytext=(5, 5), textcoords="offset points", ha="left", va="bottom",
                        color=col, fontsize=7.5)
        else:
            ax.annotate(lab, (x[-1], y[-1]), xytext=(5, 3), textcoords="offset points", va="center", color=col,
                        fontsize=7.5, weight="bold" if c == "banana" else None)
    ax.set_xlim(0, 25.5)
    ax.set_xticks([1, 6, 12, 18, 24])
    ax.set_ylim(-0.02, 0.7)
    ax.set_xlabel("Temporal baseline, Δt (d)")
    ax.set_ylabel("Bias-corrected coherence, γ$_c$")
    ax.yaxis.set_major_formatter(_decimal())
    _clean(ax)
    _save(fig, "figure_3_decorrelation_curve")


def figure4():
    series, out = cfg.series_dir(142, "5x1"), cfg.events_dir(142, "5x1")
    gdf = gpd.read_file(out / "events.gpkg").to_crs(cfg.WORK_CRS)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    G, t, _, tr, crs, _ = ev.load(series)
    dates = [date.fromordinal(date.fromisoformat(cfg.TIME_ORIGIN).toordinal() + int(v)) for v in t]
    with rasterio.open(out / "pixels.tif") as d:
        cls = d.read(1)
    stable = banana_mask(G.shape[1:], tr, crs) & (cls == 0)
    main = gdf.sort_values("area_ha", ascending=False).iloc[0]
    m_main = rasterize([(main.geometry, 1)], out_shape=G.shape[1:], transform=tr) == 1
    t0, t1 = date.fromisoformat(main["start"]), date.fromisoformat(main["end"])

    x0, y0, x1, y1 = AOI_UTM.bounds
    asp = (y1 - y0) / (x1 - x0)
    wm = DOUBLE * 0.8
    height = wm * asp + 2 * 1.35 + 0.55
    fig = plt.figure(figsize=(DOUBLE, height))
    ax = fig.add_axes([0.03, (2 * 1.35 + 0.5) / height, 0.8, wm * asp / height])
    _grey_background(ax)
    _map(ax)
    vmax = days(cfg.SERIES_END)
    cmap, norm = plt.get_cmap("viridis"), matplotlib.colors.Normalize(0, vmax)
    for _, r in gdf.iterrows():
        for p in getattr(r.geometry, "geoms", [r.geometry]):
            xs, ys = p.exterior.xy
            ax.fill(np.array(xs) / 1e3, np.array(ys) / 1e3, facecolor=cmap(norm(days(r["start"]))), edgecolor="black",
                    lw=0.4, alpha=0.85)
    cx, cy = main.geometry.representative_point().coords[0]
    ax.annotate(f"Main event ({main['area_ha']:.0f} ha)", (cx / 1e3, cy / 1e3), xytext=(40, 40),
                textcoords="offset points", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9),
                arrowprops=dict(arrowstyle="-", color="black", lw=0.6))
    _scale_north(ax, km=1, frac=(0.03, 0.05), fs=7)
    _letter(ax, "a")
    pos = ax.get_position()
    ticks = [(2025, 1), (2025, 4), (2025, 7), (2025, 10), (2026, 1), (2026, 4), (2026, 7), (2026, 10)]
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm, cmap),
                      cax=fig.add_axes([pos.x1 + 0.015, pos.y0 + 0.06 * pos.height, 0.018, 0.88 * pos.height]),
                      ticks=[days(f"{a}-{m:02d}-01") for a, m in ticks])
    cb.ax.set_yticklabels([f"{MONTHS[m - 1]} {a}" for a, m in ticks])
    cb.set_label("Event start")
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=7)

    hb = 1.35 / height
    b = fig.add_axes([0.085, (1.35 + 0.42) / height, 0.9, hb * 0.82])
    c = fig.add_axes([0.085, 0.38 / height, 0.9, hb * 0.82], sharex=b)
    for a in (b, c):
        a.axvspan(t0, t1, color=C_BANANA, alpha=0.08, lw=0)
    b.plot(dates, [np.nanmedian(g[m_main]) for g in G], "-o", ms=2.2, color=C_BANANA, label="Main event")
    b.plot(dates, [np.nanmedian(g[stable]) for g in G], "-", color=C_STABLE, label="Stable banana")
    b.axhline(summary["threshold"], color="black", ls=(0, (4, 2)), lw=0.7)
    b.text(dates[2], summary["threshold"] + 0.012, f"Event threshold ({summary['threshold']:.2f})", fontsize=7)
    b.set_ylabel("Coherence |γ|")
    b.set_ylim(0.25, 0.75)
    b.yaxis.set_major_formatter(_decimal())
    b.legend(frameon=False, loc="upper left", ncol=2)
    nd = list(csv.DictReader(open(cfg.VALIDATION_DIR / "sentinel2_main_event.csv", encoding="utf-8")))
    for key, col, ms in (("ndvi_stable", C_STABLE, 2.0), ("ndvi_event", C_BANANA, 2.4)):
        v = [(date.fromisoformat(r["date"]), float(r[key])) for r in nd if r[key] not in ("", "nan")]
        c.plot([x for x, _ in v], [y for _, y in v], "-o", ms=ms, color=col)
    c.set_ylabel("NDVI (Sentinel-2)")
    c.set_ylim(0.3, 0.9)
    c.yaxis.set_major_formatter(_decimal())
    _date_axis(c)
    plt.setp(b.get_xticklabels(), visible=False)
    for a, lab in ((b, "b"), (c, "c")):
        _clean(a)
        _letter(a, lab, x=-0.075, y=1.05, box=False)
    _save(fig, "figure_4_events")


def figure5():
    desc, asc = cfg.events_dir(142, "10x2"), cfg.events_dir(48, "10x2")
    with rasterio.open(desc / "pixels.tif") as d:
        tr, shape_ = d.transform, (d.height, d.width)
    raster = lambda p: rasterize([(x, 1) for x in gpd.read_file(p / "events.gpkg").to_crs(cfg.WORK_CRS).geometry],
                                 out_shape=shape_, transform=tr) == 1
    de, asc_ = raster(desc), raster(asc)
    ha = tr.a ** 2 / 1e4
    cat = np.zeros(shape_, "uint8")
    cat[de & asc_], cat[de & ~asc_], cat[asc_ & ~de] = 1, 2, 3
    n = [round(float((cat == k).sum() * ha)) for k in (1, 2, 3)]
    cols = ["#1b9e77", "#d95f02", "#386cb0"]
    x0, y0, x1, y1 = AOI_UTM.bounds
    asp = (y1 - y0) / (x1 - x0)
    height = DOUBLE * 0.99 * asp + 0.42
    fig = plt.figure(figsize=(DOUBLE, height))
    ax = fig.add_axes([0.005, 0.4 / height, 0.99, DOUBLE * 0.99 * asp / height])
    _grey_background(ax)
    rgba = np.zeros(shape_ + (4,))
    for k, col in enumerate(cols, 1):
        rgba[cat == k] = (*matplotlib.colors.to_rgb(col), 0.8)
    ext = (tr.c, tr.c + shape_[1] * tr.a, tr.f + shape_[0] * tr.e, tr.f)
    ax.imshow(rgba, extent=tuple(v / 1e3 for v in ext), interpolation="nearest")
    _map(ax)
    _scale_north(ax, km=2, frac=(0.03, 0.05), fs=7)
    h = [Patch(fc=cols[0], ec="none", label=f"Both geometries ({n[0]} ha)"),
         Patch(fc=cols[1], ec="none", label=f"Descending only, orbit 142 ({n[1]} ha)"),
         Patch(fc=cols[2], ec="none", label=f"Ascending only, orbit 48 ({n[2]} ha)")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=1.4)
    _save(fig, "figure_5_geometry_agreement")


def figure6(event_ids=(10, 5, 6, 14)):
    F = list(csv.DictReader(open(cfg.BANDS_DIR / "contrast.csv", encoding="utf-8")))
    cols = [k for k in F[0] if k.startswith("event ")]
    order = [next(k for k in cols if k.startswith(f"event {i} (")) for i in event_ids] + ["urban"]
    label = lambda k: "Urban (control)" if k == "urban" else f"{k.split('(')[1].split(' ha')[0]} ha event"
    fig, axs = plt.subplots(2, 3, figsize=(DOUBLE, 3.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.95, bottom=0.11, wspace=0.08, hspace=0.25)
    for a, k, lab in zip(axs.flat, order, "abcde"):
        for band, col, mk, name in (("C", C_BAND_C, "s", "C-band (Sentinel-1 VV)"),
                                    ("L", C_BAND_L, "o", "L-band (NISAR HH)")):
            rows = [r for r in F if r["band"] == band and r[k] not in ("", "nan")]
            x = [date.fromisoformat(r["ref"]) + (date.fromisoformat(r["sec"]) - date.fromisoformat(r["ref"])) / 2
                 for r in rows]
            o = np.argsort(x)
            a.plot(np.array(x)[o], np.array([float(r[k]) for r in rows])[o], "-", marker=mk, ms=3, color=col,
                   mec="white", mew=0.3, label=name)
        a.axhline(0, color="0.3", lw=0.5)
        a.axhline(3, color="black", ls=(0, (4, 2)), lw=0.6)
        a.set_title(label(k), fontsize=8, pad=3, loc="left", x=0.09)
        _clean(a)
        _letter(a, lab, x=0.0, y=1.08, box=False)
        a.xaxis.set_major_locator(md.MonthLocator())
        a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: MONTHS[md.num2date(x).month - 1]))
    for a in axs[:, 0]:
        a.set_ylabel("Contrast z")
    axs[0, 2].xaxis.set_tick_params(labelbottom=True)
    legend_ax = axs[1, 2]
    legend_ax.axis("off")
    h, labels = axs[0, 0].get_legend_handles_labels()
    h.append(Line2D([], [], color="black", ls=(0, (4, 2)), lw=0.6))
    labels.append("z = 3")
    legend_ax.legend(h, labels, loc="center", frameon=False, fontsize=8, title="June to October 2026", title_fontsize=8)
    _save(fig, "figure_6_band_contrast")


def run(which=None):
    figs = {"1": figure1, "2": figure2, "3": figure3, "4": figure4, "5": figure5, "6": figure6}
    for k in (which or figs):
        figs[k]()
