from datetime import datetime

import pytest
from pyspark.sql import functions as F

from pipeline.silver import TRIP_COLUMNS
from pipeline.spark import get_spark

BRONZE_TYPES = {
    "tpep_pickup_datetime": "timestamp_ntz",
    "tpep_dropoff_datetime": "timestamp_ntz",
    "store_and_fwd_flag": "string",
    "VendorID": "int",
    "PULocationID": "int",
    "DOLocationID": "int",
    "passenger_count": "bigint",
    "RatecodeID": "bigint",
    "payment_type": "bigint",
}
GOOD = {
    "VendorID": 1,
    "tpep_pickup_datetime": datetime(2024, 1, 5, 10, 15),
    "tpep_dropoff_datetime": datetime(2024, 1, 5, 10, 30),
    "passenger_count": 1,
    "trip_distance": 2.5,
    "RatecodeID": 1,
    "store_and_fwd_flag": "N",
    "PULocationID": 1,
    "DOLocationID": 2,
    "payment_type": 1,
    "fare_amount": 12.5,
    "extra": 0.0,
    "mta_tax": 0.5,
    "tip_amount": 2.0,
    "tolls_amount": 0.0,
    "improvement_surcharge": 1.0,
    "total_amount": 16.0,
    "congestion_surcharge": 0.0,
    "Airport_fee": 0.0,
}


@pytest.fixture(scope="session")
def spark():
    session = get_spark("tests", master="local[2]")
    # The default of 200 is far too many for a few test rows.
    session.conf.set("spark.sql.shuffle.partitions", "2")
    yield session
    session.stop()


@pytest.fixture
def bronze_trips(spark):
    """Build bronze trips from the good trip plus the given changes."""

    def build(*changes):
        schema = ", ".join(
            f"{c} {BRONZE_TYPES.get(c, 'double')}" for c in TRIP_COLUMNS
        )
        rows = [tuple({**GOOD, **change}[c] for c in GOOD) for change in changes]
        return spark.createDataFrame(rows, schema).withColumn(
            "source_file", F.lit("yellow_tripdata_2024-01.parquet")
        )

    return build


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
