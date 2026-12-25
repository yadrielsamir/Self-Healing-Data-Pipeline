from datetime import date, datetime
from decimal import Decimal

import pytest
from pyspark.sql import functions as F

from pipeline import gold
from pipeline import run as pipeline_run


@pytest.fixture
def trips(spark):
    rows = [
        (datetime(2024, 1, 5, 10, 15), 1, "10.10"),
        (datetime(2024, 1, 5, 10, 45), 1, "0.20"),
        (datetime(2024, 1, 5, 11, 0), 2, "5.00"),
        (datetime(2024, 1, 6, 0, 0), 1, "7.00"),
    ]
    return spark.createDataFrame(
        rows, "pickup_at timestamp_ntz, pickup_location_id int, amount string"
    ).select(
        "pickup_at",
        F.date_trunc("hour", "pickup_at").cast("timestamp_ntz").alias("pickup_hour"),
        "pickup_location_id",
        F.lit("Queens").alias("pickup_borough"),
        F.concat(F.lit("Zone "), "pickup_location_id").alias("pickup_zone"),
        F.col("amount").cast("decimal(10,2)").alias("total_amount"),
        # The last hour has no weather.
        *(F.when(F.to_date("pickup_at") == "2024-01-05", 2.0).alias(c) for c in gold.WEATHER),
    )


def test_daily_zones(trips):
    rows = gold.daily_zones(trips).collect()
    assert {
        (r.pickup_date, r.pickup_zone, r.trips, r.revenue) for r in rows
    } == {
        (date(2024, 1, 5), "Zone 1", 2, Decimal("10.30")),
        (date(2024, 1, 5), "Zone 2", 1, Decimal("5.00")),
        (date(2024, 1, 6), "Zone 1", 1, Decimal("7.00")),
    }


def test_hourly_demand(trips):
    rows = gold.hourly_demand(trips).collect()
    assert {(r.pickup_hour, r.temperature_c, r.trips, r.revenue) for r in rows} == {
        (datetime(2024, 1, 5, 10), 2.0, 2, Decimal("10.30")),
        (datetime(2024, 1, 5, 11), 2.0, 1, Decimal("5.00")),
        (datetime(2024, 1, 6, 0), None, 1, Decimal("7.00")),
    }


@pytest.fixture
def data(bronze_trips, tmp_path):
    """Raw files for a full run: three valid trips and one bad one."""
    raw = tmp_path / "raw"
    bronze_trips(
        {},
        {"PULocationID": 2, "total_amount": 0.1},
        {"tpep_dropoff_datetime": datetime(2024, 1, 5, 11, 0), "total_amount": 0.2},
        {"trip_distance": -1.0},
    ).drop("source_file").coalesce(1).write.parquet(str(raw / "trips"))
    # Silver reads the month from the file name, which Spark does not let us pick.
    [part] = (raw / "trips").glob("*.parquet")
    part.rename(raw / "trips" / "yellow_tripdata_2024-01.parquet")

    (raw / "zones").mkdir()
    (raw / "zones" / "zones.csv").write_text(
        "LocationID,Borough,Zone\n1,EWR,Newark Airport\n2,Queens,Jamaica Bay\n"
    )
    (raw / "weather").mkdir()
    (raw / "weather" / "weather.csv").write_text(
        "time,temperature_2m,precipitation,snowfall,wind_speed_10m\n"
        "2024-01-05T10:00,2.4,0.1,0.0,9.0\n"
    )
    return tmp_path


def test_full_run_totals_match_silver(spark, data):
    def read(path):
        return spark.read.format("delta").load(str(data / path))

    for _ in range(2):  # a rerun must not add rows
        pipeline_run.run(spark, data)

    silver = read("silver/trips").agg(F.count("*"), F.sum("total_amount")).first()
    assert tuple(silver) == (3, Decimal("16.30"))
    for name in gold.TABLES:
        totals = read(f"gold/{name}").agg(F.sum("trips"), F.sum("revenue")).first()
        assert tuple(totals) == tuple(silver)


def test_failed_layer_stops_the_run(monkeypatch, tmp_path):
    def broken(*args):
        raise RuntimeError("silver broke")

    ran = []
    monkeypatch.setattr(pipeline_run, "load_bronze", lambda *args: None)
    monkeypatch.setattr(pipeline_run, "load_silver", broken)
    monkeypatch.setattr(pipeline_run, "load_gold", lambda *args: ran.append("gold"))
    with pytest.raises(RuntimeError, match="silver broke"):
        pipeline_run.run(None, tmp_path)
    assert ran == []
