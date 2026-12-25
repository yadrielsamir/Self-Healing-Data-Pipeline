"""Download one month of raw source data into data/raw."""

import argparse
import calendar
import csv
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

TLC = "https://d37ci6vzurychx.cloudfront.net"
WEATHER = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_FIELDS = ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m"]


def fetch(url):
    request = Request(url, headers={"User-Agent": "self-healing-pipeline"})
    return urlopen(request, timeout=60)


def save(path, write):
    """Write to a temp file first, so a failed download never looks finished."""
    if path.exists():
        print(f"skip  {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    write(temp)
    temp.replace(path)
    print(f"saved {path}")


def download_file(url, path):
    def write(temp):
        with fetch(url) as response, open(temp, "wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)

    save(path, write)


def weather_url(month):
    year, number = map(int, month.split("-"))
    last_day = calendar.monthrange(year, number)[1]
    params = {
        "latitude": 40.7789,  # Central Park
        "longitude": -73.9692,
        "start_date": f"{month}-01",
        "end_date": f"{month}-{last_day}",
        "hourly": ",".join(WEATHER_FIELDS),
        "timezone": "America/New_York",
    }
    return f"{WEATHER}?{urlencode(params)}"


def download_weather(month, path):
    def write(temp):
        with fetch(weather_url(month)) as response:
            hourly = json.load(response)["hourly"]
        columns = ["time", *WEATHER_FIELDS]
        with open(temp, "w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(columns)
            writer.writerows(zip(*(hourly[c] for c in columns)))

    save(path, write)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--month", default="2024-01", help="YYYY-MM")
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    trips = f"yellow_tripdata_{args.month}.parquet"
    download_file(f"{TLC}/trip-data/{trips}", args.out / "trips" / trips)
    download_file(
        f"{TLC}/misc/taxi_zone_lookup.csv", args.out / "zones" / "taxi_zone_lookup.csv"
    )
    download_weather(args.month, args.out / "weather" / f"weather_{args.month}.csv")


if __name__ == "__main__":
    main()
