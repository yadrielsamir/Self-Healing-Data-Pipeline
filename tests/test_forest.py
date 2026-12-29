import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest
from pyspark.sql import functions as F

from pipeline import forest
from pipeline.alerts import read_alerts


def hours(seed, days=28):
    """Made-up hourly trip features that follow a daily pattern."""
    index = pd.date_range("2024-02-01", periods=days * 24, freq="h", name="hour")
    noise = np.random.default_rng(seed)
    daily = 1 + np.sin(index.hour.to_numpy() / 24 * 2 * np.pi) / 2
    names = list(forest.trip_features())
    values = {n: daily * 10 + noise.normal(0, 0.3, len(index)) for n in names}
    return pd.DataFrame(values, index=index)


def in_kilometers(table):
    """The features that move together when miles become kilometers."""
    return table.assign(
        miles=table["miles"] * 1.6,
        speed=table["speed"] * 1.6,
        fare_per_mile=table["fare_per_mile"] / 1.6,
        too_cheap=table["too_cheap"] * 1.6,
    )


@pytest.fixture(scope="module")
def tracking(tmp_path_factory):
    """Keep MLflow runs out of the project."""
    folder = tmp_path_factory.mktemp("mlflow")
    mlflow.set_tracking_uri(f"sqlite:///{folder / 'mlflow.db'}")
    mlflow.create_experiment("test", artifact_location=(folder / "artifacts").as_uri())
    mlflow.set_experiment("test")


@pytest.fixture(scope="module")
def model(spark, tracking):
    broken = {"wrong_units": in_kilometers(hours(seed=2))}
    return forest.tune("trips", hours(seed=1), broken)


def odd_share(model, table):
    return (model.oddness(table) > model.cutoff).mean()


def test_model_separates_clean_and_broken_hours(model):
    assert odd_share(model, hours(seed=3)) < forest.LIMITS["trips"]
    assert odd_share(model, in_kilometers(hours(seed=3))) > 0.5


def test_hours_are_compared_with_the_same_time_of_day(model):
    # A 6 am value at 6 pm is ordinary overall, but wrong for the time.
    table = hours(seed=3)
    shifted = table.set_axis(table.index + pd.Timedelta(hours=12))
    assert odd_share(model, shifted) > 0.5


def test_every_tuning_run_is_logged(model):
    runs = mlflow.search_runs(experiment_names=["test"])
    tuning = runs[runs["tags.mlflow.runName"] == "trips tuning"]
    assert len(tuning) == len(forest.GRID)
    assert tuning["metrics.auc_wrong_units"].between(0, 1).all()
    final = runs[runs["tags.mlflow.runName"] == "trips final"].iloc[0]
    assert final["metrics.auc_mean"] == tuning["metrics.auc_mean"].max()


def test_training_never_sees_broken_data(monkeypatch, tracking):
    trained_on = []
    real_fit = forest.fit

    def fit(name, table, params):
        trained_on.append(table)
        return real_fit(name, table, params)

    monkeypatch.setattr(forest, "fit", fit)
    monkeypatch.setattr(forest, "GRID", forest.GRID[:1])
    clean, broken = hours(seed=1, days=8), hours(seed=2, days=8) + 1000
    forest.tune("trips", clean, {"huge": broken})
    assert len(trained_on) == forest.FOLDS + 1
    assert all(table.max().max() < 1000 for table in trained_on)
    # In each fold, the hours being scored are left out of training.
    assert all(len(table) == len(clean) * 3 // 4 for table in trained_on[:-1])


@pytest.fixture
def bronze_trips_month(spark):
    """Two days of bronze trips, 60 an hour, plus one from the wrong year."""
    start = F.lit("2024-02-01").cast("timestamp_ntz")
    pickup = start + F.expr("make_interval(0, 0, 0, 0, cast(id / 60 as int))")
    trips = spark.range(48 * 60, numPartitions=1).withColumn(
        "tpep_pickup_datetime", pickup
    )
    wrong_year = trips.limit(1).withColumn(
        "tpep_pickup_datetime", F.lit("2002-01-01").cast("timestamp_ntz")
    )
    return trips.union(wrong_year).select(
        "tpep_pickup_datetime",
        F.expr("tpep_pickup_datetime + interval 12 minutes").alias(
            "tpep_dropoff_datetime"
        ),
        F.lit(2.0).alias("trip_distance"),
        F.lit(13.0).alias("fare_amount"),
        F.lit(3.0).alias("tip_amount"),
        F.lit(20.0).alias("total_amount"),
        F.lit(1).alias("RatecodeID"),
        F.when(F.col("id") % 4 > 0, 1).alias("passenger_count"),
        F.lit("yellow_tripdata_2024-02.parquet").alias("source_file"),
    )


def test_hourly_features(bronze_trips_month):
    table = forest.hourly_features("trips", bronze_trips_month)
    assert len(table) == 48
    assert table.iloc[0].to_dict() == {
        "trips": 60,
        "miles": 2,
        "fare": 13,
        "tip": 3,
        "total": 20,
        "speed": 10,
        "fare_per_mile": 5,
        "too_cheap": 0,
        "too_expensive": 0,
        "no_passengers": 0.25,
    }


def test_kilometers_look_too_cheap(bronze_trips_month):
    km = bronze_trips_month.withColumn("trip_distance", F.lit(2 * 1.609344 * 1.1))
    assert (forest.hourly_features("trips", km)["too_cheap"] == 1).all()


def test_renamed_columns_do_not_crash(model, bronze_trips_month):
    renamed = bronze_trips_month.withColumnRenamed("fare_amount", "fare_amount_v2")
    assert forest.hourly_features("trips", renamed)["fare"].isna().all()
    forest.check_table(model, renamed)
    undated = bronze_trips_month.withColumnRenamed("tpep_pickup_datetime", "t")
    assert forest.check_table(model, undated) is None


def test_alerts_share_the_table(spark, model, bronze_trips_month, tmp_path):
    joblib.dump({"trips": model}, tmp_path / "model.joblib")
    models = joblib.load(tmp_path / "model.joblib")
    bronze_trips_month.write.format("delta").save(str(tmp_path / "bronze" / "trips"))
    forest.detect(spark, tmp_path, models, "run1")  # nothing like the training data
    [alert] = read_alerts(spark, tmp_path).collect()
    assert (alert.run_id, alert.detector) == ("run1", "isolation_forest")
    assert (alert.table, alert.check) == ("bronze/trips", "unusual_hours")
    assert (alert.observed, alert.threshold) == (1.0, 0.05)
    assert "48 of 48 hours look unusual" in alert.details
