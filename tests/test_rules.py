import pytest

from pipeline import rules
from pipeline.alerts import read_alerts
from pipeline.bronze import SOURCES, load_bronze
from pipeline.faults import Fault, inject


@pytest.fixture
def clean(spark, bronze_trips, tmp_path):
    """Small raw files with nothing wrong in them."""
    raw = tmp_path / "clean" / "raw"
    trips = bronze_trips({}, {"PULocationID": 2}, {"VendorID": 2})
    trips.drop("source_file").coalesce(1).write.parquet(str(raw / "trips"))
    [part] = (raw / "trips").glob("*.parquet")
    part.rename(raw / "trips" / "yellow_tripdata_2024-01.parquet")
    (raw / "zones").mkdir()
    (raw / "zones" / "zones.csv").write_text(
        "LocationID,Borough,Zone,service_zone\n1,EWR,Newark Airport,EWR\n2,N/A,N/A,N/A\n"
    )
    (raw / "weather").mkdir()
    (raw / "weather" / "weather_2024-01.csv").write_text(
        "time,temperature_2m,precipitation,snowfall,wind_speed_10m\n"
        "2024-01-05T10:00,2.4,0.1,0.0,9.0\n"
    )
    return raw.parent


def alerts_for(spark, clean, tmp_path, faults):
    """Break the raw files, load bronze, and return the saved alerts."""
    out = tmp_path / "broken"
    inject(spark, clean / "raw", out, faults, seed=1)
    for name in SOURCES:
        load_bronze(spark, name, out / "raw", out / "bronze")
    rules.detect(spark, out, "run1")
    return read_alerts(spark, out).collect()


def test_clean_data_raises_no_alerts(spark, clean, tmp_path):
    # Reading the table also proves it exists when nothing is wrong.
    assert alerts_for(spark, clean, tmp_path, []) == []


@pytest.mark.parametrize(
    "fault, expected",
    [
        (
            Fault("missing_values", "trips", "fare_amount"),
            {("bronze/trips", "fare_amount", "not_empty")},
        ),
        (
            Fault("missing_values", "trips", "passenger_count"),
            {("bronze/trips", "passenger_count", "not_empty")},
        ),
        (Fault("duplicates", "trips"), {("bronze/trips", None, "unique")}),
        (Fault("duplicates", "weather"), {("bronze/weather", None, "unique")}),
        (
            Fault("wrong_units", "trips", "fare_amount"),
            {("bronze/trips", "fare_amount", "range")},
        ),
        (
            Fault("renamed_column", "trips", "VendorID"),
            {("bronze/trips", None, "schema")},
        ),
        (
            Fault("renamed_column", "zones", "Zone"),
            {("bronze/zones", None, "schema")},
        ),
    ],
)
def test_faults_raise_only_the_right_alert(spark, clean, tmp_path, fault, expected):
    out = tmp_path / "broken"
    inject(spark, clean / "raw", out, [fault], seed=1)
    path = load_bronze(spark, fault.source, out / "raw", out / "bronze")
    alerts = rules.check_table(fault.source, spark.read.format("delta").load(path))
    assert {(a["table"], a["column"], a["check"]) for a in alerts} == expected


def test_alert_contents(spark, clean, tmp_path):
    faults = [
        Fault("missing_values", "trips", "fare_amount"),
        Fault("renamed_column", "weather", "snowfall"),
    ]
    alerts = {a.table: a for a in alerts_for(spark, clean, tmp_path, faults)}
    empty = alerts["bronze/trips"]
    assert (empty.run_id, empty.detector) == ("run1", "rules")
    assert empty.detected_at is not None
    assert (empty.observed, empty.threshold) == (1.0, 0.0)
    assert empty.details == "3 of 3 rows failed"
    renamed = alerts["bronze/weather"]
    assert renamed.details == (
        "missing columns: ['snowfall'], unexpected columns: ['snowfall_v2']"
    )


def test_text_in_a_number_column_is_caught(spark):
    weather = spark.createDataFrame(
        [("2024-01-05T10:00", "warm", "0.1", "0.0", "9.0", "now", "weather.csv")],
        rules.COLUMNS["weather"] + rules.ADDED,
    )
    [alert] = rules.check_table("weather", weather)
    assert (alert["column"], alert["check"]) == ("temperature_2m", "not_empty")
