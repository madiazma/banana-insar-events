# banana-insar-events

Code and results for *Interferometric coherence increase as an indicator of canopy removal in banana plantations: Sentinel-1 and NISAR evidence from Urabá, Colombia* (Diaz Manjarres and Lizarazo).

The repository detects canopy-removal events in banana plantations from the increase of Sentinel-1 C-band interferometric coherence. It then evaluates the events with Sentinel-2 NDVI, a second orbit geometry, NISAR L-band coherence and a boxcar estimator computed from SLC stacks. All input data are public and are downloaded by the code. The `results/` folder holds the outputs used in the article, produced by this code from the real data.

## Study area and data

| Source | Use | Access |
|---|---|---|
| Sentinel-1 IW bursts, descending orbit 142 and ascending orbit 48, VV | Coherence and wrapped phase from HyP3 `INSAR_ISCE_BURST` (5×1 and 10×2 looks), 1 January 2025 to 19 November 2026 | ASF HyP3, NASA Earthdata login |
| Sentinel-1 IW SLC, orbit 142 | Two triplets (dry and rainy season) for the boxcar estimator, coregistered with ESA SNAP `gpt` | ASF, NASA Earthdata login |
| NISAR L2 GSLC, track 112, HH | L-band coherence, June to October 2026 | NASA Earthdata (`earthaccess`) |
| Sentinel-2 L2A | NDVI response and accuracy-assessment chips | Earth Search STAC (AWS open data) |
| `data/aoi.geojson` | Study area | Drawn by the authors |
| `data/zones.geojson` | Airport, runway, airfield grass, urban and banana zones | Digitised from Sentinel-2 imagery and OpenStreetMap (© OpenStreetMap contributors, ODbL) |
| `data/ne_50m_admin_0_countries.zip` | Location inset of Figure 1 | Natural Earth (public domain) |

## Installation

Python 3.12 or later.

```
pip install -r requirements.txt
```

The SLC step needs ESA SNAP 10 or later (`gpt`). Set the path with `SNAP_GPT` if it is not on the default location.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `EARTHDATA_USER`, `EARTHDATA_PASS` | none | NASA Earthdata credentials for HyP3, ASF and NISAR |
| `BANANA_INSAR_OUTPUT` | `outputs/` | Output folder |
| `BANANA_INSAR_LOOKS` | `10x2` | HyP3 looks (`5x1` or `10x2`) |
| `BANANA_INSAR_ORBIT` | `142` | Sentinel-1 relative orbit (`142` or `48`) |
| `SNAP_GPT` | SNAP default install | Path to SNAP `gpt` |

## Run order

Each step is a module of the `banana_insar` package, run from the repository root.

1. HyP3 coherence series. Repeat for `5x1`/142, `10x2`/142 and `10x2`/48 with `BANANA_INSAR_LOOKS` and `BANANA_INSAR_ORBIT`.
   ```
   python -m banana_insar.hyp3 submit
   python -m banana_insar.hyp3 status
   python -m banana_insar.hyp3 download
   ```
2. Coherence by land-cover class and temporal baseline: `python -m banana_insar.decorrelation`
3. Event detection for each series: `python -m banana_insar.events`
4. Event table and 20 m versus 40 m areas: `python -m banana_insar.event_table`
5. Sensitivity to the threshold factor k and the minimum number of pairs: `python -m banana_insar.sensitivity`
6. Sentinel-2 download and NDVI response:
   ```
   python -m banana_insar.sentinel2
   python -m banana_insar.ndvi
   ```
7. NISAR GSLC coherence and C-band versus L-band contrast:
   ```
   python -m banana_insar.nisar read
   python -m banana_insar.nisar analyse
   python -m banana_insar.lband
   ```
8. Boxcar estimator from SLC triplets (`dry` and `rainy`):
   ```
   python -m banana_insar.slc download dry
   python -m banana_insar.slc coregister dry
   python -m banana_insar.estimators
   ```
9. Accuracy assessment: stratified sample, Sentinel-2 chips for blind visual interpretation, then the area-weighted estimates once `interpretation_sheet.csv` is filled:
   ```
   python -m banana_insar.accuracy sample
   python -m banana_insar.accuracy chips
   python -m banana_insar.accuracy assess
   ```
10. Figures 1 to 7: `python -m banana_insar.figures` (or `python -m banana_insar.figures 4` for one figure).

## Detector

For every pixel in the banana mask, the smoothed coherence of consecutive 5 to 12 day pairs is compared with a threshold equal to the noise floor plus k times the standard deviation of stable pixels (k = 3). An event is a run of at least three pairs above the threshold, allowing gaps of two pairs and merging runs closer than ten pairs. Pixels above the threshold for more than half of the series are labelled persistently coherent and excluded. Connected events of at least 1 ha are reported. The parameters are in `banana_insar/events.py` (`Parameters`).

Two bias corrections of the coherence magnitude are implemented in `banana_insar/common.py`: `bias_corrected_floor`, √max(γ̂² − γ₀², 0), and `bias_corrected_looks`, based on the effective number of looks L = π/(4γ₀²).

## Results

| Folder | Content |
|---|---|
| `results/hyp3_*` | Pair lists and median coherence by class for each HyP3 series |
| `results/events_*` | Event polygons (`events.gpkg`, `events.geojson`), per-pixel rasters (`pixels.tif`: label, start day, duration, excess coherence) and detector summary |
| `results/event_table` | Events E1 to E14 (20 m) and area comparison with the 40 m series |
| `results/sensitivity` | Number and area of events for k ∈ {2, 2.5, 3, 4} and minimum pairs ∈ {2, 3, 4, 5} |
| `results/ndvi` | ΔNDVI per event, NDVI series and NDVI agreement across the sensitivity grid |
| `results/nisar` | NISAR granules, coherence by class and noise floor |
| `results/band_contrast` | C-band and L-band contrast of events and urban control |
| `results/estimators` | Boxcar versus HyP3 coherence by class and per event, Figure S1 |
| `results/accuracy` | Sampling design and the blank interpretation sheet |
| `results/figures` | Figures 1 to 7 |

Dates of events are expressed as days since 1 January 2025 in `pixels.tif`. Coordinates are in WGS 84 / UTM zone 18N (EPSG:32618).

## Tests

```
python -m unittest discover -s tests -v
```

The unit tests check the detector and the coherence functions on simulated coherence stacks. They do not use or replace the satellite data.

## License

MIT. See `LICENSE`. Cite with `CITATION.cff`.
