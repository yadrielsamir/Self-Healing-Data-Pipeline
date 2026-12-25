"""Summarize silver trips into the tables a report or dashboard would use."""

import argparse
from pathlib import Path

from pyspark.sql import functions as F

from pipeline.spark import get_spark

WEATHER = ["temperature_c", "precipitation_mm", "snowfall_cm", "wind_speed_kmh"]


def daily_zones(trips):
    """Trips and revenue for each day and pickup zone."""
    return trips.groupBy(
        F.to_date("pickup_at").alias("pickup_date"),
        "pickup_location_id",
        "pickup_borough",
        "pickup_zone",
    ).agg(F.count("*").alias("trips"), F.sum("total_amount").alias("revenue"))


def hourly_demand(trips):
    """Trips and revenue for each hour, with that hour's weather.

    Hours with no trips have no row.
    """
    return trips.groupBy("pickup_hour", *WEATHER).agg(
        F.count("*").alias("trips"), F.sum("total_amount").alias("revenue")
    )


TABLES = {"daily_zones": daily_zones, "hourly_demand": hourly_demand}


def load_gold(spark, silver, gold):
    """Replace the gold tables using the current silver trips."""
    trips = spark.read.format("delta").load(str(Path(silver) / "trips"))
    paths = []
    for name, build in TABLES.items():
        path = str(Path(gold) / name)
        # These tables are small, so one file each is enough.
        build(trips).coalesce(1).write.format("delta").mode("overwrite").save(path)
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--silver", type=Path, default=Path("data/silver"))
    parser.add_argument("--out", type=Path, default=Path("data/gold"))
    args = parser.parse_args()

    spark = get_spark("gold")
    for path in load_gold(spark, args.silver, args.out):
        rows = spark.read.format("delta").load(path).count()
        print(f"saved {path} ({rows} rows)")
    spark.stop()


if __name__ == "__main__":
    main()
