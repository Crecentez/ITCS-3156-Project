import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = (
    "https://transtats.bts.gov/PREZIP/"
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
)

COLUMNS = [
    "Year",
    "Quarter",
    "Month",
    "DayofMonth",
    "DayOfWeek",
    "FlightDate",
    "Reporting_Airline",
    "Tail_Number",
    "Flight_Number_Reporting_Airline",
    "Origin",
    "Dest",
    "DestCityName",
    "DestState",
    "CRSDepTime",
    "DepTimeBlk",
    "CRSArrTime",
    "ArrTimeBlk",
    "CRSElapsedTime",
    "Distance",
    "DistanceGroup",
    "DepTime",
    "DepDelay",
    "DepDelayMinutes",
    "DepDel15",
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

ROOT = Path(__file__).resolve().parent.parent


def download(year, month, raw_dir):
    path = raw_dir / f"bts_{year}_{month}.zip"
    if path.exists() and zipfile.is_zipfile(path):
        return path
    url = URL.format(year=year, month=month)
    print(f"Downloading {year}-{month:02d} ...", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(request, timeout=300) as response, open(tmp, "wb") as out:
        shutil.copyfileobj(response, out)
    tmp.rename(path)
    return path


def load_month(path, origin):
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        with archive.open(name) as csv_file:
            df = pd.read_csv(csv_file, usecols=COLUMNS, dtype={"CancellationCode": "string"}, low_memory=False)
    return df[df["Origin"] == origin]


def main():
    parser = argparse.ArgumentParser(description="Build the CLT departures dataset from BTS on-time data.")
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--origin", default="CLT")
    parser.add_argument("--months", type=int, nargs="+", default=list(range(1, 13)))
    args = parser.parse_args()

    raw_dir = ROOT / "data" / "raw"
    out_dir = ROOT / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for month in args.months:
        month_df = load_month(download(args.year, month, raw_dir), args.origin)
        print(f"{args.year}-{month:02d}: {len(month_df):,} {args.origin} departures", flush=True)
        frames.append(month_df)

    df = pd.concat(frames, ignore_index=True)
    df = df[COLUMNS].sort_values(["FlightDate", "CRSDepTime"]).reset_index(drop=True)
    out_path = out_dir / f"{args.origin.lower()}_departures_{args.year}.csv.gz"
    df.to_csv(out_path, index=False, compression="gzip")

    flown = df[(df["Cancelled"] == 0) & (df["Diverted"] == 0)]
    print(f"\nSaved {len(df):,} rows x {df.shape[1]} columns to {out_path.relative_to(ROOT)}")
    print(f"Cancelled: {int(df['Cancelled'].sum()):,}   Diverted: {int(df['Diverted'].sum()):,}")
    print(f"Departed 15+ min late: {flown['DepDel15'].mean():.1%} of {len(flown):,} flights flown")


if __name__ == "__main__":
    main()
