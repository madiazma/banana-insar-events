import json
import re
import subprocess
import sys
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from . import config as cfg
from .common import aoi_wkt, logger, multilook

LOG = logger("slc")
MONTHS = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT",
                                      "NOV", "DEC"], 1)}
DATE = r"(\d{2}[A-Za-z]{3}\d{4})"
PAIRS = {"12": (0, 1), "23": (1, 2), "13": (0, 2)}


def _date(p):
    return datetime.fromisoformat(p.properties["startTime"].replace("Z", "")).date()


def select_triplet(season):
    import asf_search as asf
    from shapely import wkt
    from shapely.geometry import shape
    aoi = wkt.loads(aoi_wkt())
    scenes = asf.geo_search(platform=[asf.PLATFORM.SENTINEL1], processingLevel=asf.PRODUCT_TYPE.SLC,
                            beamMode=asf.BEAMMODE.IW, intersectsWith=aoi_wkt(), start=cfg.SLC_START,
                            end=cfg.SLC_END, relativeOrbit=cfg.DESCENDING_ORBIT)
    by_date = {}
    for p in scenes:
        if p.properties.get("platform") in cfg.SLC_PLATFORMS and "VV" in str(p.properties.get("polarization", "")) \
                and shape(p.geometry).contains(aoi):
            by_date.setdefault(_date(p), p)
    series = [by_date[d] for d in sorted(by_date)]
    candidates = []
    for i in range(len(series) - 2):
        t = series[i:i + 3]
        d = [_date(p) for p in t]
        if max((d[1] - d[0]).days, (d[2] - d[1]).days) <= cfg.SLC_MAX_DT_DAYS:
            candidates.append(t)
    target = date.fromisoformat(cfg.SEASONS[season])
    return min(candidates, key=lambda t: abs((_date(t[1]) - target).days))


def subswath(triplet):
    import asf_search as asf
    d = _date(triplet[0])
    found = asf.geo_search(platform=[asf.PLATFORM.SENTINEL1], processingLevel=asf.PRODUCT_TYPE.BURST,
                           intersectsWith=aoi_wkt(), relativeOrbit=cfg.DESCENDING_ORBIT, polarization="VV",
                           start=str(d), end=str(d + timedelta(days=1)))
    counts = Counter(b.properties.get("burst", {}).get("subswath") for b in found)
    counts.pop(None, None)
    return counts.most_common(1)[0][0]


def download(season):
    import asf_search as asf
    if not (cfg.EARTHDATA_USER and cfg.EARTHDATA_PASS):
        raise RuntimeError("Set EARTHDATA_USER and EARTHDATA_PASS")
    triplet = select_triplet(season)
    session = asf.ASFSession().auth_with_creds(cfg.EARTHDATA_USER, cfg.EARTHDATA_PASS)
    folder = cfg.slc_dir(season) / "raw"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for p in triplet:
        target = folder / p.properties["fileName"]
        if not target.exists():
            LOG.info(f"Downloading {target.name}")
            p.download(path=str(folder), session=session)
        paths.append(str(target))
    info = {"scenes": [p.properties["sceneName"] for p in triplet], "dates": [str(_date(p)) for p in triplet],
            "paths": paths, "subswath": subswath(triplet)}
    (cfg.slc_dir(season) / "triplet.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def _params(**kw):
    return "".join(f"<{k}>{escape(str(v))}</{k}>" for k, v in kw.items())


def _node(node_id, operator, sources=(), params=""):
    src = ""
    if sources:
        src = "<sources>" + "".join(f'<sourceProduct{"" if i == 0 else "." + str(i)} refid="{s}"/>'
                                    for i, s in enumerate(sources)) + "</sources>"
    return f'  <node id="{node_id}"><operator>{operator}</operator>{src}<parameters>{params}</parameters></node>\n'


def stack_graph(paths, swath, out_slc, out_ifg):
    xml, ids = "", []
    for i, path in enumerate(paths, 1):
        xml += _node(f"Read{i}", "Read", params=_params(file=path))
        xml += _node(f"Split{i}", "TOPSAR-Split", [f"Read{i}"],
                     _params(subswath=swath, selectedPolarisations=cfg.POLARIZATION,
                             wktAoi=aoi_wkt(cfg.SPLIT_BUFFER_DEG)))
        xml += _node(f"Orbit{i}", "Apply-Orbit-File", [f"Split{i}"],
                     _params(orbitType="Sentinel Precise (Auto Download)", polyDegree=3, continueOnFail="false"))
        xml += _node(f"Cal{i}", "Calibration", [f"Orbit{i}"],
                     _params(selectedPolarisations=cfg.POLARIZATION, outputImageInComplex="true",
                             outputSigmaBand="true", outputBetaBand="false", outputGammaBand="false"))
        ids.append(f"Cal{i}")
    xml += _node("BackGeo", "Back-Geocoding", ids,
                 _params(demName=cfg.DEM, demResamplingMethod="BICUBIC_INTERPOLATION",
                         resamplingType="BISINC_5_POINT_INTERPOLATION", maskOutAreaWithoutElevation="true",
                         outputRangeAzimuthOffset="false", outputDerampDemodPhase="false", disableReramp="false"))
    xml += _node("ESD", "Enhanced-Spectral-Diversity", ["BackGeo"])
    xml += _node("DeburstA", "TOPSAR-Deburst", ["ESD"], _params(selectedPolarisations=cfg.POLARIZATION))
    xml += _node("SubsetA", "Subset", ["DeburstA"], _params(geoRegion=aoi_wkt(), copyMetadata="true"))
    xml += _node("WriteA", "Write", ["SubsetA"], _params(file=out_slc, formatName="BEAM-DIMAP"))
    xml += _node("Ifg", "Interferogram", ["ESD"],
                 _params(subtractFlatEarthPhase="true", srpPolynomialDegree=5, srpNumberPoints=501, orbitDegree=3,
                         includeCoherence="false", cohWinAz=3, cohWinRg=10, squarePixel="true",
                         subtractTopographicPhase="false"))
    xml += _node("DeburstB", "TOPSAR-Deburst", ["Ifg"], _params(selectedPolarisations=cfg.POLARIZATION))
    xml += _node("Topo", "TopoPhaseRemoval", ["DeburstB"],
                 _params(demName=cfg.DEM, tileExtensionPercent=100, outputTopoPhaseBand="false",
                         outputElevationBand="true", outputLatLonBands="true"))
    xml += _node("SubsetB", "Subset", ["Topo"], _params(geoRegion=aoi_wkt(), copyMetadata="true"))
    xml += _node("WriteB", "Write", ["SubsetB"], _params(file=out_ifg, formatName="BEAM-DIMAP"))
    return f'<graph id="slc_stack">\n  <version>1.0</version>\n{xml}</graph>\n'


def coregister(season):
    folder = cfg.slc_dir(season)
    info = json.loads((folder / "triplet.json").read_text(encoding="utf-8"))
    out_slc, out_ifg = folder / "stack_slc.dim", folder / "stack_ifg.dim"
    graph = folder / "stack.xml"
    graph.write_text(stack_graph(info["paths"], info["subswath"], str(out_slc), str(out_ifg)), encoding="utf-8")
    r = subprocess.run([cfg.SNAP_GPT, str(graph), *cfg.SNAP_OPTIONS], capture_output=True, text=True)
    (folder / "stack.log").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
    if r.returncode != 0:
        raise RuntimeError(f"gpt failed, see {folder / 'stack.log'}")


def _snap_date(text):
    return f"{int(text[5:9]):04d}-{MONTHS[text[2:5].upper()]:02d}-{int(text[:2]):02d}"


def _bands(dim):
    folder = Path(dim).with_suffix(".data")
    return {p.stem: p for p in sorted(folder.glob("*.img"))}


def _read_band(path, dtype="float32"):
    import rasterio
    with rasterio.open(path) as d:
        a = d.read(1).astype(dtype)
    a[~np.isfinite(a)] = 0
    return a


def load_stack(dim):
    pattern = re.compile(rf"^([iq])_(?:IW\d_)?{cfg.POLARIZATION}_(?:mst|slv\d+|ref|sec\d+)_{DATE}$")
    parts = {}
    for name, path in _bands(dim).items():
        m = pattern.match(name)
        if m:
            parts.setdefault(_snap_date(m.group(2)), {})[m.group(1)] = path
    dates = sorted(parts)
    if len(dates) != 3:
        raise RuntimeError(f"Expected three dates in {dim}, found {dates}")
    stack = np.stack([_read_band(parts[d]["i"]) + 1j * _read_band(parts[d]["q"]) for d in dates])
    return stack.astype(np.complex64), dates


def load_interferograms(dim, dates):
    bands = _bands(dim)
    pattern = re.compile(rf"^([iq])_ifg_(?:IW\d_)?{cfg.POLARIZATION}_{DATE}_{DATE}$")
    found = {}
    for name, path in bands.items():
        m = pattern.match(name)
        if m:
            found.setdefault((_snap_date(m.group(2)), _snap_date(m.group(3))), {})[m.group(1)] = path
    ifg = {}
    for k in (1, 2):
        parts = found[(dates[0], dates[k])]
        ifg[k] = (_read_band(parts["i"]) + 1j * _read_band(parts["q"])).astype(np.complex64)

    def geo(name):
        for n, p in bands.items():
            if n.lower().endswith(name) or n.lower() == {"lat": "latitude", "lon": "longitude"}[name]:
                return _read_band(p, "float64")
        raise RuntimeError(f"No {name} band in {dim}")
    return ifg, geo("lat"), geo("lon")


def crop_common(*arrays):
    rows = min(a.shape[-2] for a in arrays)
    cols = min(a.shape[-1] for a in arrays)
    return [a[..., :rows, :cols] for a in arrays]


def flatten(s1, sk, ifg_1k):
    phase = np.angle(s1) - np.angle(ifg_1k)
    return np.where(np.abs(ifg_1k) > 0, np.abs(sk) * np.exp(1j * phase), 0).astype(np.complex64)


def flattened_stack(season):
    folder = cfg.slc_dir(season)
    stack, dates = load_stack(folder / "stack_slc.dim")
    ifg, lat, lon = load_interferograms(folder / "stack_ifg.dim", dates)
    stack, i1, i2, lat, lon = crop_common(stack, ifg[1], ifg[2], lat, lon)
    valid = (np.abs(stack) > 0).any(axis=0)
    flat = np.stack([stack[0], flatten(stack[0], stack[1], i1), flatten(stack[0], stack[2], i2)])
    flat[:, ~valid] = 0
    return stack, flat, valid, lat, lon, dates


def boxcar_coherence(flat, looks):
    power = [multilook(np.abs(s) ** 2, looks) for s in flat]
    with np.errstate(invalid="ignore", divide="ignore"):
        return {k: np.abs(multilook(flat[i] * np.conj(flat[j]), looks)) / np.sqrt(power[i] * power[j])
                for k, (i, j) in PAIRS.items()}


def noise_floor(stack, looks):
    s1, s2 = stack[0], np.roll(stack[1], (37, 53), axis=(0, 1))
    g = np.abs(multilook(s1 * np.conj(s2), looks)) / np.sqrt(
        multilook(np.abs(s1) ** 2, looks) * multilook(np.abs(s2) ** 2, looks))
    floor = float(np.nanmean(g))
    return floor, float(np.pi / (4 * floor ** 2))


if __name__ == "__main__":
    step, season = sys.argv[1], sys.argv[2]
    {"download": download, "coregister": coregister}[step](season)
