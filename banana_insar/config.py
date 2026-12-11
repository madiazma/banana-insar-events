import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUTPUT = Path(os.environ.get("BANANA_INSAR_OUTPUT", ROOT / "outputs"))
AOI_GEOJSON = DATA / "aoi.geojson"
ZONES_GEOJSON = DATA / "zones.geojson"
COUNTRIES_ZIP = DATA / "ne_50m_admin_0_countries.zip"


def _bbox(path):
    xs, ys = [], []
    for feature in json.loads(Path(path).read_text(encoding="utf-8"))["features"]:
        for ring in feature["geometry"]["coordinates"]:
            for x, y in ring:
                xs.append(x)
                ys.append(y)
    return min(xs), min(ys), max(xs), max(ys)


AOI_BBOX = _bbox(AOI_GEOJSON)
CRS = "EPSG:32618"
EXCLUDED_CLASSES = ("airport", "runway", "urban", "pasture")
EXCLUSION_BUFFER_M = 60

EARTHDATA_USER = os.environ.get("EARTHDATA_USER", "")
EARTHDATA_PASS = os.environ.get("EARTHDATA_PASS", "")

SERIES_START, SERIES_END = "2025-01-01", "2026-11-19"
LOOKS = os.environ.get("BANANA_INSAR_LOOKS", "10x2")
ORBIT = int(os.environ.get("BANANA_INSAR_ORBIT", "142"))
DESCENDING_ORBIT, ASCENDING_ORBIT = 142, 48


def series_dir(looks=None, orbit=None):
    return OUTPUT / f"hyp3_o{orbit or ORBIT}_{looks or LOOKS}"


def events_dir(looks=None, orbit=None):
    return OUTPUT / f"events_o{orbit or ORBIT}_{looks or LOOKS}"


MAIN_SERIES = {"looks": "5x1", "orbit": DESCENDING_ORBIT}
COARSE_SERIES = {"looks": "10x2", "orbit": DESCENDING_ORBIT}
ASCENDING_SERIES = {"looks": "10x2", "orbit": ASCENDING_ORBIT}

SEASONS = {"dry": "2026-02-26", "rainy": "2025-10-11"}
SLC_START, SLC_END = "2025-09-01", "2026-03-31"
SLC_PLATFORMS = ["Sentinel-1A", "Sentinel-1C"]
SLC_MAX_DT_DAYS = 12
SPLIT_BUFFER_DEG = 0.10
POLARIZATION = "VV"
DEM = "Copernicus 30m Global DEM"
_GPT = Path(r"C:\Program Files\esa-snap\bin\gpt.exe")
SNAP_GPT = os.environ.get("SNAP_GPT", str(_GPT) if _GPT.exists() else "gpt")
SNAP_OPTIONS = ["-q", "16", "-c", "24G"]


def slc_dir(season):
    return OUTPUT / "slc" / season


NISAR_ORBIT = 112
NISAR_POLARIZATION = "HH"
NISAR_STEP_M = 5.0
NISAR_DIR = OUTPUT / "nisar"

SENTINEL2_START, SENTINEL2_END = "2024-07-01", "2026-11-30"
SENTINEL2_DIR = OUTPUT / "sentinel2"
STUDY_AREA_SCENES = ["S2C_18NTP_20260420_0_L2A", "S2C_18NUP_20260420_0_L2A"]
FIGURES_DIR = OUTPUT / "figures"
