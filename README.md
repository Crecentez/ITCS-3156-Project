# Predicting Departure Delays at Charlotte Douglas International Airport (CLT)

ITCS 3156 Machine Learning project.

**Question:** Using only information known the day before a flight, can we predict whether a departure from CLT will leave 15 or more minutes late?

## Data

- **Flights:** U.S. Bureau of Transportation Statistics (BTS), *Reporting Carrier On-Time Performance (1987–present)*, all 12 months of 2025, filtered to departures from CLT. Saved as `data/processed/clt_departures_2025.csv.gz` (195,425 rows, 35 columns).
- **Weather:** Iowa Environmental Mesonet ASOS observations for the CLT station, 2025, aggregated by hour. Saved as `data/processed/clt_weather_hourly_2025.csv` (8,760 rows).
- **Target:** `DepDel15`, which is 1 if the flight left 15+ minutes after its scheduled time and 0 otherwise.

### Leakage columns

These columns are only known after the flight departs. They are used for exploratory analysis only and **never as model features**:

`DepTime`, `DepDelay`, `DepDelayMinutes`, `TaxiOut`, `ArrDelay`, `ArrDel15`, `Cancelled`, `CancellationCode`, `Diverted`, `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay`

## Features

| Group | Features |
|---|---|
| Schedule (12) | `dep_hour`, `arr_hour`, `part_of_day`, `DayOfWeek`, `is_weekend`, `days_to_holiday`, `hour_departures`, `day_departures`, `Reporting_Airline`, `Dest`, `CRSElapsedTime`, `Distance` |
| Recent history (4) | `flight_rate_28d`, `dest_rate_28d`, `clt_rate_prev_day`, `clt_rate_prev_7d`. Each is computed only from days before the flight date. |
| Weather (13, experiment only) | temperature, wind, gusts, visibility, precipitation, low ceiling, rain, snow/ice, thunderstorms near departure, thunderstorm hours so far that day, daily thunderstorm hours, daily precipitation, daily max gust |

Train/test split is by time: **Jan–Sep 2025 for training, Oct–Dec 2025 for testing.** Decision thresholds are chosen on Aug–Sep after refitting on Jan–Jul.

## Models

- Baseline: always predict "on time"
- Logistic regression (`class_weight="balanced"`)
- Random forest (`class_weight="balanced_subsample"`)
- Histogram gradient boosting (`class_weight="balanced"`)

Hyperparameters are tuned with `RandomizedSearchCV` over 4 time-ordered folds (`TimeSeriesSplit`), scored on PR-AUC.

## Repository layout

```
data/raw/            downloaded BTS and ASOS files (not committed)
data/processed/      CLT departures and hourly CLT weather for 2025
notebooks/
  01_eda.ipynb                  exploratory data analysis (figures 01–10)
  02_preprocessing.ipynb        cleaning, features, leakage check, time split
  03_models.ipynb               baseline + tuned models, thresholds, test predictions
  04_results.ipynb              metrics, curves, confusion matrices, error analysis (figures 11–17)
  05_feature_experiments.ipynb  schedule vs + history vs + weather (figures 18–20)
reports/figures/     all figures as PNG
reports/results/     metrics tables, tuned parameters, test predictions, importances
src/
  download_data.py      builds the CLT departures file from BTS
  download_weather.py   builds the hourly CLT weather file from Iowa Environmental Mesonet
  features.py           feature engineering, time split, preprocessing pipelines
  models.py             model definitions, search spaces, threshold and metric helpers
  plot_style.py         shared chart style
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name clt-delays --display-name "Python (CLT delays .venv)"
```

Open the notebooks with the **Python (CLT delays .venv)** kernel and run them in order (01 → 05). Notebook 03 takes about 10 minutes because of the hyperparameter search. Notebooks 04 and 05 read its saved outputs in `reports/results/`.

To rebuild the processed data from the original sources (about 330 MB of downloads):

```bash
python src/download_data.py --year 2025 --origin CLT
python src/download_weather.py --year 2025 --station CLT
```
