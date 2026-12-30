# Data Archive, Provenance, and Dictionary

Because the complete 1 km gridded multi-source NetCDF and CSV archive spans ~70 GB (exceeding GitHub's 100 MB per-file and repository size limits), this repository archives:

1. **Study-area boundaries and spatial masks** (`data/boundaries/`): GeoJSON and ESRI Shapefile definitions of Ghana's Guinea Savannah domain (`7.5°N–11.51°N`, `-3.5°E–1.51°E`), agro-ecological zones (`ghana_aez.*`), and the 1 km binary study-area mask (`guinea_study_area_mask.npy`).
2. **Reproducible sample datasets** (`data/sample/`):
   - `sampled_dataset_sample.csv.gz` — 10,000-row stratified sample with all **123 columns** (`fire` target, 5 spatio-temporal coordinates, and all 116 engineered predictors: 16 base variables, 5 derived meteorological indices, 6 Canadian FWI components, and 90 lag/rolling-window features).
   - `ablation_sample_20pct.csv.gz` — 50,000-row gzipped CSV with the 13 core predictors (`t2m`, `precipitation`, `sp`, `swvl1`, `swvl2`, `ndvi`, `elevation`, `slope`, `landcover_mode`, `population_density`, `distance_to_roads`, `distance_to_settlements`, `nighttime_lights`) and `fire_occurrence` target used for spatial transferability and feature-ablation experiments.
   - `time_index.csv` — Complete 288-step monthly calendar (`2001-01-01` to `2024-12-01`).
   - `balanced_dataset_summary.csv`, `spatial_features.csv`, `valid_features.csv`, `gha_admin_boundaries.csv`.
3. **Harmonization validation reports** (`data/validation_reports/`): Grid alignment, missing-value, and temporal coverage diagnostics.

## External Public Data Sources (Full ~70 GB Archive)

All primary inputs used to construct the 1 km (`0.008333°`) 2001–2024 master NetCDF cubes (`ghana_final_ml_ready_with_drought.nc` and `future_master_1km_fixed.nc`) are publicly accessible:

| Domain | Dataset / Product | Native Resolution | Temporal Coverage | Source |
| :--- | :--- | :--- | :--- | :--- |
| **Fire Target** | MODIS Burned Area (`MCD64A1`) & NASA FIRMS Active Fires (`MCD14ML` / VIIRS) | 500 m / 1 km | 2001–2024 | NASA LP DAAC / FIRMS / GEE (`src/gee_export.js`) |
| **Precipitation** | CHIRPS v2.0 | 0.05° (~5 km) | 2001–2024 | UCSB Climate Hazards Center / GEE |
| **Meteorology & Soil Moisture** | ERA5-Land Monthly Reanalysis (`t2m`, `d2m`, `sp`, `u10/v10`, `swvl1`, `swvl2`) | 0.1° (~9 km) | 2001–2024 | Copernicus CDS |
| **Hydrology / Drought** | FLDAS Soil Moisture & TerraClimate (`pdsi`, `vpd`, `tmmx`, `tmmn`) | 0.1° / ~4 km | 2001–2024 | NASA GES DISC / Climatology Lab / GEE |
| **Vegetation** | MODIS `MOD13A2` (NDVI) & `MCD15A3H` (LAI/FPAR) | 500 m / 1 km | 2001–2024 | NASA LP DAAC / GEE |
| **Topography** | SRTM Digital Elevation Model (`elevation`, `slope`) | 30 m | Static | USGS / GEE |
| **Land Cover** | FAO / Global Land Cover (`landcover_mode`) | 1 km | Static | FAO / Copernicus |
| **Human Access** | WorldPop Population Density, GRID3 Ghana Settlement Extents v3.0, OpenStreetMap Roads, VIIRS Nighttime Lights | 100 m – 1 km | Static / Multi-year | WorldPop, GRID3, OSM, NOAA/EOG |
| **Future Climate** | CMIP6 (`MPI-ESM1-2-LR`, `MRI-ESM2-0`) under `SSP2-4.5` & `SSP5-8.5` | Bias-corrected to 1 km | 2040–2059, 2080–2099 | ESGF / NEX-GDDP-CMIP6 |

Use `src/gee_export.js` in the [Google Earth Engine Code Editor](https://code.earthengine.google.com/) to re-export the MODIS, CHIRPS, FLDAS, TerraClimate, and SRTM predictors for northern Ghana.
