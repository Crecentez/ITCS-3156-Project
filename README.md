# Predicting Departure Delays at Charlotte Douglas International Airport (CLT)

ITCS 3156 Machine Learning project.

**Question:** Using only information known the day before a flight, can we predict whether a departure from CLT will leave 15 or more minutes late?

## Data

- **Source:** U.S. Bureau of Transportation Statistics (BTS), *Reporting Carrier On-Time Performance (1987–present)*, all 12 months of 2025.
- **Scope:** every reported departure from CLT in 2025.
- **Target:** `DepDel15`, which is 1 if the flight left 15+ minutes after its scheduled time and 0 otherwise.
- **Processed file:** `data/processed/clt_departures_2025.csv.gz`. This is committed, so the notebooks run without re-downloading.

### Leakage columns

These columns are only known after the flight departs. They are kept for exploratory analysis but **must not be used as model features**:

`DepTime`, `DepDelay`, `DepDelayMinutes`, `TaxiOut`, `ArrDelay`, `ArrDel15`, `Cancelled`, `CancellationCode`, `Diverted`, `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay`

## Repository layout

```
data/raw/          downloaded BTS zip files (not committed)
data/processed/    CLT departures for 2025
notebooks/         EDA, preprocessing, modeling, weather experiment
reports/figures/   charts used in the report
src/               data download script
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To rebuild the dataset from BTS (about 330 MB of downloads):

```bash
python src/download_data.py --year 2025 --origin CLT
```

## Plan

1. Exploratory data analysis
2. Preprocessing and feature engineering (time-based split: Jan–Sep train, Oct–Dec test)
3. Models: logistic regression baseline vs. Random Forest / gradient boosting
4. Evaluation and error analysis
5. Improvement experiment: add hourly CLT weather
