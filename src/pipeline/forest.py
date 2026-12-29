"""Third detection layer: an Isolation Forest that learns what hours look like.

Bronze is summarized into one row per hour. The model learns from the hours of
a clean month, then reports a table when too many of its hours look unusual.

A forest cannot learn from a feature that never changes in clean data, such as
the share of empty fares. Those faults are left to the rules.
"""

import argparse
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

# Must be set before the import, or MLflow sends usage data.
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"

import mlflow  # noqa: E402

from pipeline.alerts import save_alerts  # noqa: E402
from pipeline.faults import (  # noqa: E402
    ROW,
    TIME_COLUMNS,
    Fault,
    break_source,
    read_numbered,
)
from pipeline.spark import get_spark  # noqa: E402

# An alert is raised when a larger share of hours than this looks unusual. In
# four clean months the highest shares were 3.4% for trips and 0.7% for weather.
LIMITS = {"trips": 0.05, "weather": 0.02}
# In training, this share of clean hours is treated as unusual.
CLEAN_SHARE = 0.01
MIN_TRIPS = 50  # hours with fewer trips are too noisy to judge
FOLDS = 4

GRID = [
    {"max_samples": samples, "max_features": features}
    for samples, features in product([64, 128, 256], [0.5, 1.0])
]
# Used only to choose between the settings in GRID, never to train.
TUNING_FAULTS = [
    Fault("wrong_units", "trips", "trip_distance", 0.1),
    Fault("wrong_units", "trips", "total_amount", 0.05),
    Fault("duplicates", "trips", severity=0.5),
    Fault("wrong_units", "weather", "temperature_2m", 0.3),
    Fault("wrong_units", "weather", "wind_speed_10m", 0.5),
]


def trip_features():
    pickup, dropoff = (
        F.unix_timestamp(F.col(c).cast("timestamp"))
        for c in ("tpep_pickup_datetime", "tpep_dropoff_datetime")
    )
    hours = (dropoff - pickup) / 3600
    miles, fare, total = (
        F.col(c) for c in ("trip_distance", "fare_amount", "total_amount")
    )
    # Metered city trips, where distance, time, and fare should agree.
    metered = (F.col("RatecodeID") == 1) & (miles > 0.2) & (fare > 0) & (hours > 1 / 60)

    def middle(value):
        return F.percentile_approx(value, 0.5, 1000)

    def share(condition):
        return F.avg(condition.cast("double"))

    return {
        "trips": F.count("*").cast("double"),
        "miles": middle(miles),
        "fare": middle(fare),
        "tip": middle(F.col("tip_amount")),
        "total": middle(total),
        "speed": middle(F.when(metered, miles / hours)),
        "fare_per_mile": middle(F.when(metered, (fare - 3) / miles)),
        # The meter charges $3 plus at least $3.50 a mile, so this is rare.
        "too_cheap": share(F.when(metered, fare < 3 + 3 * miles)),
        "too_expensive": share(F.abs(total) > 200),
        "no_passengers": share(F.col("passenger_count").isNull()),
    }


def weather_features():
    return {c: F.avg(F.col(c).cast("double")) for c in NEEDED["weather"]}


FEATURES = {"trips": trip_features, "weather": weather_features}
NEEDED = {
    "trips": [
        "tpep_dropoff_datetime",
        "trip_distance",
        "fare_amount",
        "tip_amount",
        "total_amount",
        "RatecodeID",
        "passenger_count",
    ],
    "weather": ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m"],
}


def hourly_features(name, df):
    """Summarize a bronze table as one row per hour, or None without its dates."""
    time = TIME_COLUMNS[name]
    if time not in df.columns:
        return None  # a schema problem, which the rules report
    for column in NEEDED[name]:
        if column not in df.columns:
            df = df.withColumn(column, F.lit(None).cast("double"))

    moment = F.col(time).cast("timestamp_ntz")
    month = F.regexp_extract("source_file", r"(\d{4}-\d{2})", 1)
    rows = (
        df.filter(F.date_format(moment, "yyyy-MM") == month)
        .groupBy(F.date_trunc("hour", moment).alias("hour"))
        .agg(*(value.alias(key) for key, value in FEATURES[name]().items()))
        .orderBy("hour")
        .collect()
    )
    columns = ["hour", *FEATURES[name]()]
    table = pd.DataFrame([tuple(r) for r in rows], columns=columns).set_index("hour")
    table = table.astype(float)
    if name == "trips":
        return table[table["trips"] >= MIN_TRIPS]
    # Weather moves slowly, so a sudden jump is suspicious.
    jumps = table.diff().abs().add_suffix("_jump")
    return table.join(jumps)


@dataclass
class Model:
    """A forest, plus what it needs to prepare new hours the same way."""

    name: str
    usual: pd.DataFrame  # the median hour, by weekend and hour of day
    middle: pd.Series
    spread: pd.Series
    forest: IsolationForest
    cutoff: float = 0.0

    def prepare(self, table):
        table = table.fillna(self.middle)
        if self.name != "trips":
            return table
        # Compare each hour with the same time of day, so 4 am looks normal.
        return table - self.usual.reindex(time_of_day(table)).to_numpy()

    def oddness(self, table):
        """Score each hour. Higher is more unusual."""
        return -self.forest.score_samples(self.prepare(table).to_numpy())


def time_of_day(table):
    return pd.MultiIndex.from_arrays([table.index.day_of_week >= 5, table.index.hour])


def fit(name, table, params):
    middle = table.median()
    filled = table.fillna(middle)
    every = pd.MultiIndex.from_product([[False, True], range(24)])
    usual = filled.groupby(time_of_day(filled)).median().reindex(every)
    model = Model(name, usual.fillna(middle), middle, None, None)
    ready = model.prepare(table)
    model.spread = ready.std().replace(0, 1)
    model.forest = IsolationForest(n_estimators=200, random_state=0, **params)
    model.forest.fit(ready.to_numpy())
    return model


def cross_validate(name, clean, broken, params):
    """Score hours the model was not trained on, for clean and broken data.

    Each fold leaves out whole days next to each other, since nearby hours are
    alike. Returns the clean scores and an AUC for each fault.
    """
    days = clean.index.normalize()
    folds = np.array_split(days.unique(), FOLDS)
    clean_scores, broken_scores = [], {fault: [] for fault in broken}
    for fold in folds:
        model = fit(name, clean[~days.isin(fold)], params)
        clean_scores.append(model.oddness(clean[days.isin(fold)]))
        for fault, table in broken.items():
            held_out = table[table.index.normalize().isin(fold)]
            broken_scores[fault].append(model.oddness(held_out))
    clean_scores = np.concatenate(clean_scores)
    aucs = {}
    for fault, scores in broken_scores.items():
        scores = np.concatenate(scores)
        labels = [0] * len(clean_scores) + [1] * len(scores)
        aucs[fault] = roc_auc_score(labels, np.concatenate([clean_scores, scores]))
    return clean_scores, aucs


def tune(name, clean, broken):
    """Try each setting, log it in MLflow, and train the best on all the hours."""
    best = None
    for params in GRID:
        with mlflow.start_run(run_name=f"{name} tuning"):
            scores, aucs = cross_validate(name, clean, broken, params)
            mean = float(np.mean(list(aucs.values())))
            mlflow.set_tag("table", name)
            mlflow.log_params(params)
            mlflow.log_metrics({f"auc_{fault}": auc for fault, auc in aucs.items()})
            mlflow.log_metric("auc_mean", mean)
        if best is None or mean > best[0]:
            best = mean, params, scores
    mean, params, scores = best
    model = fit(name, clean, params)
    # Scores from held-out hours, since a model rates its own training data lower.
    model.cutoff = float(np.quantile(scores, 1 - CLEAN_SHARE))
    with mlflow.start_run(run_name=f"{name} final"):
        mlflow.set_tag("table", name)
        mlflow.log_params(params)
        mlflow.log_metrics({"auc_mean": mean, "cutoff": model.cutoff})
    return model


def broken_table(spark, fault, raw, seed):
    """Bronze as it would look with one fault in the source."""
    [file] = (Path(raw) / fault.source).glob("*.*")
    numbered = read_numbered(spark, fault.source, raw)
    broken, _ = break_source(numbered, {0: fault}, seed, file.name)
    return broken.drop(ROW).withColumn("source_file", F.lit(file.name))


def train(spark, data, tracking):
    """Train a model for each table from the clean month in `data`."""
    tracking = Path(tracking).resolve()
    tracking.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{tracking / 'mlflow.db'}")
    if mlflow.get_experiment_by_name("isolation_forest") is None:
        mlflow.create_experiment(
            "isolation_forest", artifact_location=(tracking / "artifacts").as_uri()
        )
    mlflow.set_experiment("isolation_forest")

    models = {}
    for name in FEATURES:
        bronze = spark.read.format("delta").load(str(Path(data) / "bronze" / name))
        broken = {
            f"{fault.type}_{fault.column or 'rows'}": hourly_features(
                name, broken_table(spark, fault, Path(data) / "raw", seed=0)
            )
            for fault in TUNING_FAULTS
            if fault.source == name
        }
        models[name] = tune(name, hourly_features(name, bronze), broken)
    return models


def check_table(model, df):
    """Return an alert if too many hours look unusual, or None."""
    table = hourly_features(model.name, df)
    if table is None or table.empty:
        return None
    odd = model.oddness(table) > model.cutoff
    if odd.mean() <= LIMITS[model.name]:
        return None
    # Name the feature that moved furthest from its usual value.
    moved = (model.prepare(table)[odd].median() - model_center(model)).abs()
    feature = (moved / model.spread).idxmax()
    return {
        "table": f"bronze/{model.name}",
        "column": None,
        "check": "unusual_hours",
        "observed": odd.mean(),
        "threshold": LIMITS[model.name],
        "details": f"{odd.sum()} of {len(odd)} hours look unusual, mostly in {feature}",
    }


def model_center(model):
    # Trips are already differences from the usual hour.
    return 0 if model.name == "trips" else model.middle


def detect(spark, data, models, run_id):
    """Check bronze with each model and save any alerts."""
    alerts = [
        check_table(
            model, spark.read.format("delta").load(str(Path(data) / "bronze" / name))
        )
        for name, model in models.items()
    ]
    alerts = [alert for alert in alerts if alert is not None]
    save_alerts(spark, data, run_id, "isolation_forest", alerts)
    return alerts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--model", type=Path, default=Path("data/forest.joblib"))
    parser.add_argument("--train", action="store_true", help="learn from --data")
    parser.add_argument("--tracking", type=Path, default=Path("data/mlflow"))
    parser.add_argument(
        "--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    args = parser.parse_args()

    spark = get_spark("forest")
    if args.train:
        joblib.dump(train(spark, args.data, args.tracking), args.model)
        print(f"saved {args.model}")
    else:
        alerts = detect(spark, args.data, joblib.load(args.model), args.run_id)
        for alert in alerts:
            print(f"alert {alert['check']} {alert['table']}: {alert['details']}")
        print(f"{len(alerts)} alerts")
    spark.stop()


if __name__ == "__main__":
    # Saved models remember where Model was defined. Run directly, that would be
    # "__main__", which other scripts could not load.
    from pipeline.forest import main

    main()
