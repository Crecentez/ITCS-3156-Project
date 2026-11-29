import argparse
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
FIELDS = ["tmpf", "sknt", "gust", "vsby", "p01i", "skyc1", "skyl1", "wxcodes"]


def download(station, year, raw_dir):
    path = raw_dir / f"asos_{station}_{year}.csv"
    if path.exists():
        return path
    params = [("station", station)] + [("data", field) for field in FIELDS]
    params += [
        ("year1", year), ("month1", 1), ("day1", 1),
        ("year2", year + 1), ("month2", 1), ("day2", 1),
        ("tz", "America/New_York"), ("format", "onlycomma"), ("latlon", "no"), ("elev", "no"),
        ("missing", "empty"), ("trace", "0.0001"), ("direct", "no"),
        ("report_type", 3), ("report_type", 4),
    ]
    url = f"{URL}?{urllib.parse.urlencode(params)}"
    print(f"Downloading {station} {year} weather ...", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=300) as response:
        path.write_bytes(response.read())
    return path


def hourly_table(path, year):
    obs = pd.read_csv(path, parse_dates=["valid"], dtype={"wxcodes": "string", "skyc1": "string"})
    obs["date"] = obs["valid"].dt.normalize()
    obs["hour"] = obs["valid"].dt.hour
    codes = obs["wxcodes"].fillna("")
    obs["thunder"] = codes.str.contains("TS").astype(int)
    obs["rain"] = codes.str.contains("RA|DZ").astype(int)
    obs["snow_ice"] = codes.str.contains("SN|PL|FZ|GR|GS").astype(int)
    obs["fog"] = codes.str.contains("FG|BR").astype(int)
    covered = obs["skyc1"].isin(["BKN", "OVC", "VV"])
    obs["ceiling_ft"] = obs["skyl1"].where(covered)

    hourly = obs.groupby(["date", "hour"]).agg(
        temp_f=("tmpf", "mean"),
        wind_kt=("sknt", "max"),
        gust_kt=("gust", "max"),
        visibility_mi=("vsby", "min"),
        precip_in=("p01i", "max"),
        ceiling_ft=("ceiling_ft", "min"),
        thunder=("thunder", "max"),
        rain=("rain", "max"),
        snow_ice=("snow_ice", "max"),
        fog=("fog", "max"),
    )
    grid = pd.MultiIndex.from_product(
        [pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D"), range(24)], names=["date", "hour"]
    )
    hourly = hourly.reindex(grid)
    flags = ["thunder", "rain", "snow_ice", "fog"]
    hourly[flags] = hourly[flags].fillna(0).astype(int)
    hourly["gust_kt"] = hourly["gust_kt"].fillna(hourly["wind_kt"])
    hourly["precip_in"] = hourly["precip_in"].fillna(0)
    hourly["ceiling_ft"] = hourly["ceiling_ft"].fillna(25000)
    filled = ["temp_f", "wind_kt", "gust_kt", "visibility_mi"]
    hourly[filled] = hourly[filled].groupby(level="date").transform(lambda s: s.ffill().bfill())
    hourly[filled] = hourly[filled].ffill().bfill()
    hourly["low_ceiling"] = (hourly["ceiling_ft"] < 1000).astype(int)
    return hourly.reset_index().astype({"hour": np.int64})


def main():
    parser = argparse.ArgumentParser(description="Build an hourly weather table for an airport from Iowa Environmental Mesonet ASOS data.")
    parser.add_argument("--station", default="CLT")
    parser.add_argument("--year", type=int, default=2025)
    args = parser.parse_args()

    raw_dir = ROOT / "data" / "raw"
    out_dir = ROOT / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    hourly = hourly_table(download(args.station, args.year, raw_dir), args.year)
    out_path = out_dir / f"{args.station.lower()}_weather_hourly_{args.year}.csv"
    hourly.to_csv(out_path, index=False)
    print(f"Saved {len(hourly):,} hourly rows to {out_path.relative_to(ROOT)}")
    print(f"Hours with thunderstorms: {int(hourly['thunder'].sum())}   rain: {int(hourly['rain'].sum())}   snow/ice: {int(hourly['snow_ice'].sum())}")


if __name__ == "__main__":
    main()
