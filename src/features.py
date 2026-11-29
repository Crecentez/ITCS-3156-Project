from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
FLIGHTS_PATH = ROOT / "data" / "processed" / "clt_departures_2025.csv.gz"
WEATHER_PATH = ROOT / "data" / "processed" / "clt_weather_hourly_2025.csv"

TARGET = "DepDel15"
TEST_START_MONTH = 10
VALID_START_MONTH = 8

LEAKAGE_COLUMNS = [
    "DepTime",
    "DepDelay",
    "DepDelayMinutes",
    "TaxiOut",
    "ArrDelay",
    "ArrDel15",
    "Cancelled",
    "CancellationCode",
    "Diverted",
    "CarrierDelay",
    "WeatherDelay",
    "NASDelay",
    "SecurityDelay",
    "LateAircraftDelay",
]

AIRLINE_NAMES = {
    "AA": "American",
    "OH": "PSA (American Eagle)",
    "MQ": "Envoy (American Eagle)",
    "YX": "Republic",
    "OO": "SkyWest",
    "9E": "Endeavor (Delta Connection)",
    "DL": "Delta",
    "UA": "United",
    "WN": "Southwest",
    "B6": "JetBlue",
    "NK": "Spirit",
    "F9": "Frontier",
    "AS": "Alaska",
    "G4": "Allegiant",
    "HA": "Hawaiian",
    "ZW": "Air Wisconsin",
    "QX": "Horizon",
    "C5": "CommuteAir",
    "G7": "GoJet",
    "PT": "Piedmont",
}

PART_OF_DAY_BINS = [-1, 5, 11, 16, 20, 23]
PART_OF_DAY_LABELS = ["early (0-5)", "morning (6-11)", "afternoon (12-16)", "evening (17-20)", "night (21-23)"]

DEST_FEATURE = ["Dest"]
LINEAR_CATEGORICAL = ["Reporting_Airline", "part_of_day", "DayOfWeek", "dep_hour"]
LINEAR_NUMERIC = ["days_to_holiday", "CRSElapsedTime", "Distance", "hour_departures", "day_departures"]
TREE_CATEGORICAL = ["Reporting_Airline", "part_of_day", "DayOfWeek"]
TREE_NUMERIC = [
    "dep_hour",
    "arr_hour",
    "is_weekend",
    "days_to_holiday",
    "CRSElapsedTime",
    "Distance",
    "hour_departures",
    "day_departures",
]
FEATURES = sorted(set(DEST_FEATURE + LINEAR_CATEGORICAL + LINEAR_NUMERIC + TREE_CATEGORICAL + TREE_NUMERIC))
HISTORY_FEATURES = ["flight_rate_28d", "dest_rate_28d", "clt_rate_prev_day", "clt_rate_prev_7d"]
ALL_FEATURES = FEATURES + HISTORY_FEATURES
WEATHER_FEATURES = [
    "temp_f",
    "wind_kt",
    "gust_kt",
    "visibility_mi",
    "precip_in",
    "low_ceiling",
    "rain",
    "snow_ice",
    "thunder_window",
    "thunder_hours_so_far",
    "day_thunder_hours",
    "day_precip_in",
    "day_max_gust_kt",
]


def load_flights(path=FLIGHTS_PATH):
    return pd.read_csv(
        path,
        parse_dates=["FlightDate"],
        dtype={"CancellationCode": "string", "Tail_Number": "string"},
    )


def days_to_nearest_holiday(dates):
    holidays = USFederalHolidayCalendar().holidays(start="2024-10-01", end="2026-03-31").values
    unique_dates = pd.DatetimeIndex(dates.unique())
    gaps = np.abs((unique_dates.values[:, None] - holidays[None, :]).astype("timedelta64[D]").astype(int))
    lookup = pd.Series(gaps.min(axis=1), index=unique_dates)
    return dates.map(lookup).clip(upper=30)


def add_features(df):
    out = df.copy()
    out["dep_hour"] = (out["CRSDepTime"] // 100).clip(0, 23).astype(int)
    out["arr_hour"] = ((out["CRSArrTime"] // 100) % 24).astype(int)
    out["part_of_day"] = pd.cut(out["dep_hour"], bins=PART_OF_DAY_BINS, labels=PART_OF_DAY_LABELS).astype(str)
    out["is_weekend"] = out["DayOfWeek"].isin([6, 7]).astype(int)
    out["days_to_holiday"] = days_to_nearest_holiday(out["FlightDate"])
    out["hour_departures"] = out.groupby(["FlightDate", "dep_hour"])["Origin"].transform("size")
    out["day_departures"] = out.groupby("FlightDate")["Origin"].transform("size")
    out["airline_name"] = out["Reporting_Airline"].map(AIRLINE_NAMES).fillna(out["Reporting_Airline"])
    return out


def flown_only(df):
    flown = df[(df["Cancelled"] == 0) & (df["Diverted"] == 0)].dropna(subset=[TARGET])
    flown = flown.astype({TARGET: int})
    return flown.sort_values(["FlightDate", "CRSDepTime"]).reset_index(drop=True)


def prior_rate(df, keys, days, min_count):
    group = df.groupby(keys, sort=False).ngroup() if keys else pd.Series(0, index=df.index)
    table = df.assign(_key=group).pivot_table(
        index="FlightDate", columns="_key", values=TARGET, aggfunc=["sum", "count"], fill_value=0
    )
    dates = pd.date_range(df["FlightDate"].min(), df["FlightDate"].max(), freq="D")
    sums = table["sum"].reindex(dates, fill_value=0).rolling(days, min_periods=1).sum().shift(1)
    counts = table["count"].reindex(dates, fill_value=0).rolling(days, min_periods=1).sum().shift(1)
    rate = (sums / counts).where(counts >= min_count)
    rows = rate.index.get_indexer(df["FlightDate"])
    cols = rate.columns.get_indexer(group)
    return rate.to_numpy()[rows, cols]


def add_history_features(flown):
    out = flown.copy()
    out["flight_rate_28d"] = prior_rate(out, ["Reporting_Airline", "Flight_Number_Reporting_Airline"], 28, 5)
    out["dest_rate_28d"] = prior_rate(out, ["Dest"], 28, 10)
    out["clt_rate_prev_day"] = prior_rate(out, [], 1, 1)
    out["clt_rate_prev_7d"] = prior_rate(out, [], 7, 1)
    return out


def load_weather(path=WEATHER_PATH):
    weather = pd.read_csv(path, parse_dates=["date"]).sort_values(["date", "hour"]).reset_index(drop=True)
    weather["thunder_window"] = weather["thunder"].rolling(3, center=True, min_periods=1).max().astype(int)
    weather["thunder_hours_so_far"] = weather.groupby("date")["thunder"].cumsum()
    daily = weather.groupby("date").agg(
        day_thunder_hours=("thunder", "sum"),
        day_precip_in=("precip_in", "sum"),
        day_max_gust_kt=("gust_kt", "max"),
    )
    return weather.join(daily, on="date")


def add_weather_features(df, path=WEATHER_PATH):
    weather = load_weather(path)[["date", "hour"] + WEATHER_FEATURES]
    merged = df.merge(weather, left_on=["FlightDate", "dep_hour"], right_on=["date", "hour"], how="left")
    merged.index = df.index
    return merged.drop(columns=["date", "hour"])


def load_model_frame(path=FLIGHTS_PATH, weather=False):
    frame = add_history_features(flown_only(add_features(load_flights(path))))
    return add_weather_features(frame) if weather else frame


def time_split(df, features=None, test_start_month=TEST_START_MONTH):
    features = features or ALL_FEATURES
    train = df[df["Month"] < test_start_month]
    test = df[df["Month"] >= test_start_month]
    return train[features], test[features], train[TARGET], test[TARGET]


def validation_split(X_train, y_train, months, valid_start_month=VALID_START_MONTH):
    is_valid = (months >= valid_start_month).to_numpy()
    return X_train[~is_valid], X_train[is_valid], y_train[~is_valid], y_train[is_valid]


def build_preprocessor(kind="tree", extra_numeric=None):
    extra_numeric = list(extra_numeric or [])
    dest = OneHotEncoder(max_categories=31, handle_unknown="infrequent_if_exist", sparse_output=False)
    if kind == "linear":
        return ColumnTransformer(
            [
                ("dest", dest, DEST_FEATURE),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), LINEAR_CATEGORICAL),
                (
                    "num",
                    make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                    LINEAR_NUMERIC + extra_numeric,
                ),
            ]
        )
    return ColumnTransformer(
        [
            ("dest", dest, DEST_FEATURE),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), TREE_CATEGORICAL),
            ("num", SimpleImputer(strategy="median"), TREE_NUMERIC + extra_numeric),
        ]
    )
