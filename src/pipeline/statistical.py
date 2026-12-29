"""Second detection layer: compare bronze with a clean baseline month.

This catches shifts where each value still looks possible, such as miles
recorded as kilometers. The README explains how the limits were chosen.
"""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from pyspark.sql import functions as F
from scipy.stats import ks_2samp, kstwobign, mannwhitneyu

from pipeline.alerts import save_alerts
from pipeline.faults import TIME_COLUMNS
from pipeline.spark import get_spark

COLUMNS = {
    "trips": [
        "trip_distance",
        "fare_amount",
        "tip_amount",
        "total_amount",
        "passenger_count",
    ],
    "zones": [],  # only the number of rows
    "weather": ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m"],
}

# An alert needs both a p-value under alpha and a change over the limit. With
# millions of rows, even harmless changes have a tiny p-value.
LIMITS = {
    "alpha": 0.01,
    # Largest gap between the two cumulative distributions, from 0 to 1.
    "distribution": {"trips": 0.03, "weather": 0.2},
    # Change in the usual number of rows per day, as a share of the baseline.
    "volume": {"trips": 0.15, "zones": 0.05, "weather": 0.05},
}

POINTS = [i / 1000 for i in range(1001)]


def profile_table(name, df):
    """Summarize a bronze table as row counts and column quantiles."""
    columns = [c for c in COLUMNS[name] if c in df.columns]
    numbers = [F.col(c).cast("double") for c in columns]
    row = df.agg(
        F.count("*"),
        *(F.count(c) for c in numbers),
        *(F.percentile_approx(c, POINTS, 10000) for c in numbers),
    ).first()
    counts, quantiles = row[1 : 1 + len(columns)], row[1 + len(columns) :]

    time = TIME_COLUMNS.get(name)
    if time is None:
        rows_per_day = [row[0]]  # not dated, so one count for the whole table
    elif time not in df.columns:
        rows_per_day = None  # a schema problem, which the rules report
    else:
        # Leave out the few rows dated outside the file's month.
        day = F.to_date(time)
        month = F.regexp_extract("source_file", r"(\d{4}-\d{2})", 1)
        days = df.filter(F.date_format(day, "yyyy-MM") == month).groupBy(day).count()
        rows_per_day = sorted(r["count"] for r in days.collect())

    return {
        "rows_per_day": rows_per_day,
        "columns": {
            c: {"values": n, "quantiles": q}
            for c, n, q in zip(columns, counts, quantiles)
            if n > 0
        },
    }


def build_profile(spark, data):
    """Profile every bronze table in a data folder."""
    return {
        name: profile_table(
            name, spark.read.format("delta").load(str(Path(data) / "bronze" / name))
        )
        for name in COLUMNS
    }


def check_distribution(name, column, base, now, limits):
    """Kolmogorov-Smirnov test, using the quantiles in place of every row."""
    gap = ks_2samp(base["quantiles"], now["quantiles"], method="asymp").statistic
    n, m = base["values"], now["values"]
    p = kstwobign.sf(gap * math.sqrt(n * m / (n + m)))
    limit = limits["distribution"][name]
    if gap <= limit or p >= limits["alpha"]:
        return None
    before, after = median(base["quantiles"]), median(now["quantiles"])
    return {
        "table": f"bronze/{name}",
        "column": column,
        "check": "distribution",
        "observed": gap,
        "threshold": limit,
        "details": f"median {before:g} in the baseline, {after:g} now (p={p:.2g})",
    }


def check_volume(name, base, now, limits):
    """Mann-Whitney test on the rows per day."""
    before = median(base)
    after = median(now) if now else 0
    change = abs(after - before) / before
    # A table with no dates has a single count, which cannot be tested.
    p = mannwhitneyu(base, now).pvalue if len(base) > 1 and now else 0.0
    limit = limits["volume"][name]
    if change <= limit or p >= limits["alpha"]:
        return None
    return {
        "table": f"bronze/{name}",
        "column": None,
        "check": "volume",
        "observed": change,
        "threshold": limit,
        "details": f"usually {before:g} rows, now {after:g} (p={p:.2g})",
    }


def compare(baseline, profile, limits=LIMITS):
    """Return one alert for each change from the baseline that is too large."""
    alerts = []
    for name, now in profile.items():
        base = baseline[name]
        if now["rows_per_day"] is not None:
            alerts.append(
                check_volume(name, base["rows_per_day"], now["rows_per_day"], limits)
            )
        for column, values in now["columns"].items():
            alerts.append(
                check_distribution(
                    name, column, base["columns"][column], values, limits
                )
            )
    return [alert for alert in alerts if alert is not None]


def detect(spark, data, baseline, run_id, limits=LIMITS):
    """Compare bronze with the baseline and save any alerts."""
    alerts = compare(baseline, build_profile(spark, data), limits)
    save_alerts(spark, data, run_id, "statistical", alerts)
    return alerts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--baseline", type=Path, default=Path("data/baseline.json"))
    parser.add_argument(
        "--build", action="store_true", help="save --data as the baseline"
    )
    parser.add_argument("--limits", type=Path, help="JSON file that replaces LIMITS")
    parser.add_argument(
        "--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    args = parser.parse_args()

    spark = get_spark("statistical")
    if args.build:
        args.baseline.write_text(json.dumps(build_profile(spark, args.data)) + "\n")
        print(f"saved {args.baseline}")
    else:
        baseline = json.loads(args.baseline.read_text())
        limits = json.loads(args.limits.read_text()) if args.limits else LIMITS
        alerts = detect(spark, args.data, baseline, args.run_id, limits)
        for alert in alerts:
            where = ".".join(filter(None, [alert["table"], alert["column"]]))
            print(f"alert {alert['check']} {where}: {alert['details']}")
        print(f"{len(alerts)} alerts")
    spark.stop()


if __name__ == "__main__":
    main()
