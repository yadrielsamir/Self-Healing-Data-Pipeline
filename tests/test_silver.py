from datetime import datetime
from decimal import Decimal

import pytest
from pyspark.sql import functions as F

from pipeline import silver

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


@pytest.fixture
def bronze_trips(spark):
    """Build bronze trips from the good trip plus the given changes."""

    def build(*changes):
        schema = ", ".join(
            f"{c} {BRONZE_TYPES.get(c, 'double')}" for c in silver.TRIP_COLUMNS
        )
        rows = [tuple({**GOOD, **change}[c] for c in GOOD) for change in changes]
        return spark.createDataFrame(rows, schema).withColumn(
            "source_file", F.lit("yellow_tripdata_2024-01.parquet")
        )

    return build


@pytest.fixture
def zones(spark):
    rows = [("1", "EWR", "Newark Airport"), ("2", "Queens", "Jamaica Bay")]
    return spark.createDataFrame(rows, "LocationID string, Borough string, Zone string")


@pytest.fixture
def weather(spark):
    return spark.createDataFrame(
        [("2024-01-05T10:00", "2.4", "0.1", "0.0", "9.0")],
        "time string, temperature_2m string, precipitation string, "
        "snowfall string, wind_speed_10m string",
    )


def reasons(df):
    return sorted(str(row.reject_reason) for row in df.collect())


def test_names_and_types(bronze_trips):
    trips = silver.clean_trips(bronze_trips({}))
    expected = dict(silver.TRIP_COLUMNS.values())
    types = dict(trips.dtypes)
    assert {name: types[name] for name in expected} == expected
    assert trips.first().total_amount == Decimal("16.00")


@pytest.mark.parametrize(
    "change, reason",
    [
        ({}, None),
        ({"passenger_count": None}, None),
        ({"trip_distance": 0.0}, None),
        ({"trip_distance": 200.0}, None),
        ({"tpep_dropoff_datetime": datetime(2024, 1, 6, 10, 15)}, None),
        ({"PULocationID": None}, "missing_value"),
        ({"total_amount": None}, "missing_value"),
        ({"tpep_pickup_datetime": datetime(2009, 1, 1)}, "outside_month"),
        ({"tpep_dropoff_datetime": GOOD["tpep_pickup_datetime"]}, "bad_duration"),
        ({"tpep_dropoff_datetime": datetime(2024, 1, 5, 9, 0)}, "bad_duration"),
        ({"tpep_dropoff_datetime": datetime(2024, 1, 6, 10, 16)}, "bad_duration"),
        ({"trip_distance": -1.0}, "bad_distance"),
        ({"trip_distance": 200.1}, "bad_distance"),
        ({"fare_amount": -12.5}, "negative_amount"),
        ({"total_amount": -16.0}, "negative_amount"),
    ],
)
def test_cleaning_rules(bronze_trips, change, reason):
    assert silver.clean_trips(bronze_trips(change)).first().reject_reason == reason


def test_exact_duplicates_are_removed(bronze_trips):
    trips = silver.clean_trips(bronze_trips({}, {}, {"tip_amount": 3.0}))
    assert trips.count() == 2


def test_refund_removes_the_charge_it_cancels(bronze_trips):
    refund = {"fare_amount": -12.5, "total_amount": -16.0}
    trips = silver.clean_trips(bronze_trips({}, refund))
    assert reasons(trips) == ["negative_amount", "refunded"]


def test_refund_leaves_other_charges_alone(bronze_trips):
    refund = {"fare_amount": -12.5, "total_amount": -16.0}
    other_total = {"total_amount": 20.0}
    other_trip = {"PULocationID": 2, "total_amount": 16.0}
    trips = silver.clean_trips(bronze_trips(refund, other_total, other_trip))
    assert reasons(trips) == ["None", "None", "negative_amount"]


def test_joins_add_columns_but_not_rows(bronze_trips, zones, weather):
    trips = silver.clean_trips(
        bronze_trips(
            {},
            {"PULocationID": 99},  # no such zone
            {"tpep_pickup_datetime": datetime(2024, 1, 5, 9, 59)},  # no weather
        )
    )
    # Repeated keys on the lookup side are what would multiply trips.
    joined = silver.join_trips(
        trips,
        silver.clean_zones(zones.union(zones)),
        silver.clean_weather(weather.union(weather)),
    )
    assert joined.count() == 3
    matched = joined.filter("pickup_location_id = 1 AND hour(pickup_at) = 10").first()
    assert matched.pickup_borough == "EWR"
    assert matched.dropoff_zone == "Jamaica Bay"
    assert matched.temperature_c == 2.4
    assert joined.filter("pickup_zone IS NULL").count() == 1
    assert joined.filter("temperature_c IS NULL").count() == 1


def test_load_silver_splits_valid_and_rejected(
    spark, bronze_trips, zones, weather, tmp_path
):
    tables = {
        "trips": bronze_trips({}, {}, {"trip_distance": -1.0}),
        "zones": zones,
        "weather": weather,
    }
    for name, df in tables.items():
        df.write.format("delta").save(str(tmp_path / "bronze" / name))

    for _ in range(2):  # a rerun must not add rows
        paths = silver.load_silver(spark, tmp_path / "bronze", tmp_path / "silver")
    valid, rejected = (spark.read.format("delta").load(path) for path in paths)
    assert valid.count() == 1
    assert "reject_reason" not in valid.columns
    assert reasons(rejected) == ["bad_distance"]
