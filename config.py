"""Project configuration. All adjustable parameters live here."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUTPUT = Path(os.environ.get("INSAR_OUTPUT", ROOT / "output"))

AOI_GEOJSON = DATA / "aoi.geojson"
LAND_COVER_GEOJSON = DATA / "land_cover.geojson"
CLASS_FIELD = "class"
EXCLUDED_CLASSES = ("airport", "runway", "urban", "pasture")
EXCLUSION_BUFFER_M = 60.0


def _bbox(path):
    xs, ys = [], []
    for f in json.loads(Path(path).read_text(encoding="utf-8"))["features"]:
        for ring in f["geometry"]["coordinates"]:
            for x, y in ring:
                xs.append(x); ys.append(y)
    return min(xs), min(ys), max(xs), max(ys)


AOI_BBOX = _bbox(AOI_GEOJSON)
WORK_CRS = "EPSG:32618"

# Sentinel-1 burst time series (ASF HyP3, INSAR_ISCE_BURST / INSAR_ISCE_MULTI_BURST)
SERIES_START, SERIES_END = "2025-01-01", "2026-11-19"
LOOKS = os.environ.get("INSAR_LOOKS", "10x2")
ORBIT = int(os.environ.get("INSAR_ORBIT", 142))
SERIES_DIR = OUTPUT / f"s1_o{ORBIT}_{LOOKS}"
EVENTS_DIR = OUTPUT / f"events_o{ORBIT}_{LOOKS}"


def series_dir(orbit, looks):
    return OUTPUT / f"s1_o{orbit}_{looks}"


def events_dir(orbit, looks):
    return OUTPUT / f"events_o{orbit}_{looks}"


# Event detector
TIME_ORIGIN = "2025-01-01"
MIN_DT, MAX_DT = 5, 12
LONG_DT = 18
K_SIGMA = 3.0
MIN_PAIRS = 3
MAX_EVENT_FRACTION = 0.5
MIN_AREA_HA = 1.0
GAP_PAIRS = 2
MERGE_PAIRS = 10
ENVELOPE_FRACTION = 0.4
SPATIAL_FILTER_M = 60.0

# NISAR L-band (L2 GSLC)
NISAR_ORBIT = 112
NISAR_POL = "HH"
NISAR_PIXEL = 5.0
NISAR_WINDOW_M = 60.0
NISAR_DIR = OUTPUT / "nisar"

# Band comparison, geometry comparison and optical validation
BANDS_DIR = OUTPUT / "band_comparison"
GEOMETRY_DIR = OUTPUT / "geometry_comparison"
VALIDATION_DIR = OUTPUT / "validation"
FIGURES_DIR = OUTPUT / "figures"
MIN_EVENT_HA_BANDS = 5.0
S2_STAC = "https://earth-search.aws.element84.com/v1"
S2_MIN_CLEAR = 0.5
S2_RGB_SCENES = ["S2C_18NTP_20260420_0_L2A", "S2C_18NUP_20260420_0_L2A"]
USER_AGENT = "banana-insar-events"

# NASA Earthdata credentials are read from the environment only
EARTHDATA_USER = os.environ.get("EARTHDATA_USER", "")
EARTHDATA_PASS = os.environ.get("EARTHDATA_PASS", "")
