## master_thesis

Scripts and notebooks for data preparation, index calculation, forecasting and visualisation as part of the Master thesis: Atmospheric precursors of extreme events in wintertime renewable energy production.

## Prerequisites

- Python 3.10+ (recommended)
- `pip`
- `venv`

## Create a virtual environment

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Domino

`domino` must be installed locally: https://github.com/joshdorrington/domino/

## Overview of Scripts

- `case-study-forecast.py`: Index computation and visualization for specific dates of case-study, for pangu and ifs data
- `compositing_run_coords_from_weatherbench_dailymeans.py`: Computation of composite and bootstrapped precursor patterns
- `coords_workflow_utils.py`: different functions to load event series and precursor candidate data
- `data_prep_climatology_runningmean.ipynb`: Calculate climatological mean year of ERA5 data
- `data_prep_composite_files.ipynb`: Select several time lags from composite patterns for further analysis 
- `data_prep_seasons.py`: Prepare the C3S data for seasonal analysis
- `data_prep_wind.py`: Calculate wind speed from u and v components of wind
- `data_preparation_coords.py`: Bring C3S data to correct input format
- `data_registry.py`: Includes class Bibliography for data organisation in other scripts
- `download_ifs.py`: Download IFS-HRES data from weatherbench2 at specific time and spatial resolution
- `download_pangu.py`: Download Pangu-Weather data from weatherbench2 at specific time and spatial resolution, calculate relative humidity
- `index_computation.py`: Compute index parameters for single variable indices from composite patterns for a specific region and event type
- `index_computation_multivariable.ipynb`: Several Plots from index computation with single and multivariable indices
- `Index_false_positive_events.ipynb`: ERA5 plots for false positive event days after index computation
- `Log_res_model-forwardpredictorselection.py`: Train a FPS LRM and plot time series
- `Log_res_model-plot-alllags.py`: Plot ROC curves for several indices in one plot
- `Log_res_model-plots-alllags_forecastdata.py`: Plot ROC curves for several indices in forecast data
- `Log_res_model-plots-selectedrange_forecastdata.py`: Case study index plots for forecastdata
- `logres_index_scatter_batch.py`: Scatter Plots for Index amplitudes for WON/ SPV CF
- `plot_era5_notebook.ipynb`: Multiple Plots for maps of ERA5, forecastdata, C3S data, NUTS Zones etc.
- `plot_maps_composites_weatherbench_idx1_multivar.py`: Plot composite patterns for several variables for a specific region and event type
- `regionalmeancalculator.py`: Calculate mean CF for a specific region
- `weatherbench_download_era5_copy.py`: Download ERA5 data from weatherbench2 at specific time and spatial resolution

## Data

Download ERA5, IFS and Pangu data from Weatherbench (follow instructions in the scripts). Download C3S data from Copernicus Climate store: https://cds.climate.copernicus.eu/datasets/sis-energy-derived-reanalysis?tab=overview

