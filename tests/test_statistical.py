import copy

import pytest
from pyspark.sql import functions as F

from pipeline import statistical
from pipeline.alerts import read_alerts

DAYS = 31


def tables(spark, seed, trips_per_day=200, miles=1.0):
    """Bronze tables drawn at random, so two seeds are two clean months."""
    day = F.expr(f"date_add(date'2024-01-01', cast(id % {DAYS} as int))")
    trips = spark.range(DAYS * trips_per_day, numPartitions=1).select(
        day.cast("timestamp_ntz").alias("tpep_pickup_datetime"),
        (F.exp(F.randn(seed)) * miles).alias("trip_distance"),
        *(
            (F.randn(seed + i) * 5 + 20).alias(c)
            for i, c in enumerate(statistical.COLUMNS["trips"][1:], start=1)
        ),
        F.lit("yellow_tripdata_2024-01.parquet").alias("source_file"),
    )
    weather = spark.range(DAYS * 24, numPartitions=1).select(
        F.date_format(day, "yyyy-MM-dd'T'00:00").alias("time"),
        *(
            (F.randn(seed + i) * 5 + 2).cast("string").alias(c)  # text, as in bronze
            for i, c in enumerate(statistical.COLUMNS["weather"], start=10)
        ),
        F.lit("weather_2024-01.csv").alias("source_file"),
    )
    return {"trips": trips, "zones": spark.range(265), "weather": weather}


def profile(tables):
    return {n: statistical.profile_table(n, df) for n, df in tables.items()}


def found(alerts):
    return {(a["table"], a["column"], a["check"]) for a in alerts}


@pytest.fixture(scope="module")
def baseline(spark):
    return profile(tables(spark, seed=1))


def test_another_clean_month_raises_no_alerts(spark, baseline):
    assert statistical.compare(baseline, profile(tables(spark, seed=100))) == []


def test_changed_units_are_a_distribution_alert(spark, baseline):
    # Every distance is still possible, so the range rule would miss this.
    now = profile(tables(spark, seed=100, miles=1.609344))
    [alert] = statistical.compare(baseline, now)
    assert found([alert]) == {("bronze/trips", "trip_distance", "distribution")}
    assert alert["observed"] > alert["threshold"] == 0.03
    assert "median 1" in alert["details"]


@pytest.mark.parametrize("per_day", [100, 300])
def test_lost_or_repeated_rows_are_a_volume_alert(spark, baseline, per_day):
    now = profile(tables(spark, seed=100, trips_per_day=per_day))
    alerts = statistical.compare(baseline, now)
    assert found(alerts) == {("bronze/trips", None, "volume")}
    assert alerts[0]["observed"] == 0.5


def test_table_without_dates_uses_its_total(baseline):
    now = copy.deepcopy(baseline)
    now["zones"]["rows_per_day"] = [300]
    assert found(statistical.compare(baseline, now)) == {
        ("bronze/zones", None, "volume")
    }


def test_empty_table_is_a_volume_alert(spark, baseline):
    now = copy.deepcopy(baseline)
    now["trips"] = statistical.profile_table(
        "trips", tables(spark, seed=1)["trips"].limit(0)
    )
    assert found(statistical.compare(baseline, now)) == {
        ("bronze/trips", None, "volume")
    }


def test_large_but_unproven_change_is_not_an_alert(baseline):
    now = copy.deepcopy(baseline)
    column = now["trips"]["columns"]["trip_distance"]
    column["quantiles"] = [q * 1.609344 for q in column["quantiles"]]
    assert statistical.compare(baseline, now)
    column["values"] = 5  # too few to tell
    assert statistical.compare(baseline, now) == []


def test_limits_can_be_changed(spark, baseline):
    now = profile(tables(spark, seed=100, miles=1.609344))
    limits = copy.deepcopy(statistical.LIMITS)
    limits["distribution"]["trips"] = 0.9
    assert statistical.compare(baseline, now, limits) == []


def test_renamed_columns_are_left_to_the_rules(spark, baseline):
    now = tables(spark, seed=100)
    now["trips"] = now["trips"].withColumnRenamed("trip_distance", "trip_distance_v2")
    now["weather"] = now["weather"].withColumnRenamed("time", "time_v2")
    assert statistical.compare(baseline, profile(now)) == []


def test_alerts_share_the_table(spark, baseline, tmp_path):
    for name, df in tables(spark, seed=100, miles=2).items():
        df.write.format("delta").save(str(tmp_path / "bronze" / name))
    statistical.detect(spark, tmp_path, baseline, "run1")
    [alert] = read_alerts(spark, tmp_path).collect()
    assert (alert.run_id, alert.detector) == ("run1", "statistical")
    assert (alert.table, alert.column) == ("bronze/trips", "trip_distance")
