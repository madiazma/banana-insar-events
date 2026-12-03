# banana-insar-events

Detection of management events in banana plantations with Sentinel-1 interferometric coherence, with a
comparison between ascending and descending geometries and between C-band (Sentinel-1) and L-band (NISAR).

Study area: a 7.8 × 5.1 km window of the banana-growing zone of Carepa, Urabá (Antioquia, Colombia).

## Method

1. Sentinel-1 IW burst interferograms (VV) are processed with ASF HyP3 (ISCE2) for consecutive and
   one-date-skip pairs at 10 × 2 looks (40 m) and 5 × 1 looks (20 m).
2. Median coherence by land-cover class and temporal baseline gives the decorrelation curve of banana
   and the noise floor of the coherence estimator.
3. The detector smooths the consecutive 5–12 day coherence series (3-pair moving median and, at 20 m, a
   3 × 3 spatial median), sets the threshold at the noise floor plus 3σ of stable banana, flags runs
   of at least three pairs above it with gap tolerance and run merging, and groups event pixels into
   objects of at least 1 ha.
4. Detections from descending orbit 142 and ascending orbit 48 are compared (areas, IoU, per-event overlap).
5. NISAR L2 GSLC subsets (HH) are read remotely and coherence is computed within each acquisition mode.
   The contrast z = (median_event − median_stable) / σ_stable compares the two bands.
6. The NDVI of the main event is checked independently with Sentinel-2 L2A.

## Installation

```bash
pip install -r requirements.txt
```

A NASA Earthdata account is required for HyP3 and NISAR. Credentials are read from the environment:

```bash
export EARTHDATA_USER=...        # Windows: setx EARTHDATA_USER ...
export EARTHDATA_PASS=...
```

## Usage

```bash
# Sentinel-1 series (one run per orbit and resolution)
INSAR_ORBIT=142 INSAR_LOOKS=10x2 python main.py hyp3 submit
INSAR_ORBIT=142 INSAR_LOOKS=10x2 python main.py hyp3 status
INSAR_ORBIT=142 INSAR_LOOKS=10x2 python main.py hyp3 download
# repeat with INSAR_LOOKS=5x1 (orbit 142) and with INSAR_ORBIT=48 INSAR_LOOKS=10x2

INSAR_ORBIT=142 INSAR_LOOKS=10x2 python main.py decorrelation
INSAR_ORBIT=142 INSAR_LOOKS=10x2 python main.py events
INSAR_ORBIT=142 INSAR_LOOKS=5x1  python main.py events
INSAR_ORBIT=48  INSAR_LOOKS=10x2 python main.py events

python main.py nisar read
python main.py nisar analyze
python main.py geometries
python main.py bands
python main.py validation
python main.py figures
```

Each HyP3 pair costs one processing credit. Outputs are written to `output/` (or to `INSAR_OUTPUT`).

## Repository structure

| Path | Content |
|---|---|
| `config.py` | Area of interest, dates, detector parameters and output paths |
| `data/aoi.geojson` | Study area (EPSG:4326) |
| `data/land_cover.geojson` | Reference land covers (airport, runway, urban, pasture) and banana, derived from OpenStreetMap |
| `insar_events/hyp3_series.py` | Burst search, HyP3 job submission and download |
| `insar_events/decorrelation.py` | Coherence by class and temporal baseline, noise floor |
| `insar_events/events.py` | Event detector |
| `insar_events/nisar.py` | NISAR GSLC subsets and coherence |
| `insar_events/geometry_comparison.py` | Descending versus ascending agreement |
| `insar_events/band_comparison.py` | C-band versus L-band contrast |
| `insar_events/validation.py` | Sentinel-2 NDVI and lime-signature check |
| `insar_events/figures.py` | Manuscript figures |

## Data sources

Copernicus Sentinel-1 and Sentinel-2 data (ESA), Sentinel-1 bursts and NISAR products distributed by
the ASF DAAC, HyP3 on-demand processing (ASF), Sentinel-2 L2A through the Earth Search STAC (Element 84),
Copernicus GLO-30 DEM, and land-cover polygons derived from © OpenStreetMap contributors (ODbL).

## License

Code released under the MIT License. Land-cover polygons derived from OpenStreetMap are available under the ODbL.
