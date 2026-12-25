"""Clean the bronze trips and join them to zones and hourly weather.

The cleaning rules are explained in the README. Rows that break one are saved
in their own table with a reason, so nothing disappears without a trace.
"""

import argparse
from pathlib import Path

from pyspark.sql import Window
from pyspark.sql import functions as F

from pipeline.spark import get_spark

MONEY = "decimal(10,2)"  # exact cents, so totals add up later

# bronze name: (silver name, type). Times are New York local time.
TRIP_COLUMNS = {
    "VendorID": ("vendor_id", "int"),
    "tpep_pickup_datetime": ("pickup_at", "timestamp_ntz"),
    "tpep_dropoff_datetime": ("dropoff_at", "timestamp_ntz"),
    "passenger_count": ("passenger_count", "int"),
    "trip_distance": ("trip_distance", "double"),
    "RatecodeID": ("rate_code_id", "int"),
    "store_and_fwd_flag": ("store_and_fwd_flag", "string"),
    "PULocationID": ("pickup_location_id", "int"),
    "DOLocationID": ("dropoff_location_id", "int"),
    "payment_type": ("payment_type", "int"),
    "fare_amount": ("fare_amount", MONEY),
    "extra": ("extra", MONEY),
    "mta_tax": ("mta_tax", MONEY),
    "tip_amount": ("tip_amount", MONEY),
    "tolls_amount": ("tolls_amount", MONEY),
    "improvement_surcharge": ("improvement_surcharge", MONEY),
    "total_amount": ("total_amount", MONEY),
    "congestion_surcharge": ("congestion_surcharge", MONEY),
    "Airport_fee": ("airport_fee", MONEY),
}
REQUIRED = [
    "pickup_at",
    "dropoff_at",
    "pickup_location_id",
    "dropoff_location_id",
    "trip_distance",
    "fare_amount",
    "total_amount",
]
SAME_TRIP = [
    "vendor_id",
    "pickup_at",
    "dropoff_at",
    "pickup_location_id",
    "dropoff_location_id",
]
MAX_MILES = 200


def clean_trips(bronze):
    """Fix names and types, drop duplicates, and label rows that break a rule."""
    trips = bronze.dropDuplicates(list(TRIP_COLUMNS)).select(
        *(F.col(old).cast(kind).alias(new) for old, (new, kind) in TRIP_COLUMNS.items()),
        "source_file",
    )

    missing = F.lit(False)
    for name in REQUIRED:
        missing = missing | F.col(name).isNull()
    file_month = F.regexp_extract("source_file", r"(\d{4}-\d{2})", 1)
    # A refund repeats the trip with the same total, but negative.
    same_charge = Window.partitionBy(*SAME_TRIP, F.abs("total_amount"))
    has_refund = F.min("total_amount").over(same_charge) < 0

    reason = (
        F.when(missing, "missing_value")
        .when(F.date_format("pickup_at", "yyyy-MM") != file_month, "outside_month")
        .when(F.col("dropoff_at") <= F.col("pickup_at"), "bad_duration")
        .when(
            F.col("dropoff_at") > F.col("pickup_at") + F.expr("INTERVAL 24 HOURS"),
            "bad_duration",
        )
        .when(~F.col("trip_distance").between(0, MAX_MILES), "bad_distance")
        .when(
            (F.col("fare_amount") < 0) | (F.col("total_amount") < 0), "negative_amount"
        )
        .when(has_refund, "refunded")
    )
    return trips.withColumn("reject_reason", reason)


def clean_zones(bronze):
    return bronze.select(
        F.col("LocationID").cast("int").alias("location_id"),
        F.col("Borough").alias("borough"),
        F.col("Zone").alias("zone"),
    ).dropDuplicates(["location_id"])


def clean_weather(bronze):
    return bronze.select(
        F.col("time").cast("timestamp_ntz").alias("pickup_hour"),
        F.col("temperature_2m").cast("double").alias("temperature_c"),
        F.col("precipitation").cast("double").alias("precipitation_mm"),
        F.col("snowfall").cast("double").alias("snowfall_cm"),
        F.col("wind_speed_10m").cast("double").alias("wind_speed_kmh"),
    ).dropDuplicates(["pickup_hour"])


def join_trips(trips, zones, weather):
    """Add zone names and weather. Trips with no match stay, with nulls."""

    def zones_for(side):
        return zones.select(*(F.col(c).alias(f"{side}_{c}") for c in zones.columns))

    hour = F.date_trunc("hour", "pickup_at").cast("timestamp_ntz")
    return (
        trips.withColumn("pickup_hour", hour)
        .join(F.broadcast(zones_for("pickup")), "pickup_location_id", "left")
        .join(F.broadcast(zones_for("dropoff")), "dropoff_location_id", "left")
        .join(F.broadcast(weather), "pickup_hour", "left")
    )


def load_silver(spark, bronze, silver):
    """Replace the silver tables using the current bronze tables."""

    def read(name):
        return spark.read.format("delta").load(str(Path(bronze) / name))

    def write(df, name):
        path = str(Path(silver) / name)
        df.write.format("delta").mode("overwrite").save(path)
        return path

    labeled = clean_trips(read("trips"))
    valid = labeled.filter("reject_reason IS NULL").drop("reject_reason")
    rejected = labeled.filter("reject_reason IS NOT NULL")
    joined = join_trips(valid, clean_zones(read("zones")), clean_weather(read("weather")))
    return [write(joined, "trips"), write(rejected, "trips_rejected")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bronze", type=Path, default=Path("data/bronze"))
    parser.add_argument("--out", type=Path, default=Path("data/silver"))
    args = parser.parse_args()

    spark = get_spark("silver")
    for path in load_silver(spark, args.bronze, args.out):
        rows = spark.read.format("delta").load(path).count()
        print(f"saved {path} ({rows} rows)")
    spark.stop()


if __name__ == "__main__":
    main()
