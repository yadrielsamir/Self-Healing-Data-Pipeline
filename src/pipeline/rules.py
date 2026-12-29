"""First detection layer: fixed rules on the bronze tables.

Bronze is checked because it is the earliest copy of the data. Silver would
stop on a renamed column, and it drops duplicates and empty values.
"""

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path

from pyspark.sql import functions as F

# Must be set before the import, or Great Expectations sends usage data.
os.environ["GX_ANALYTICS_ENABLED"] = "false"

import great_expectations as gx  # noqa: E402
import great_expectations.expectations as gxe  # noqa: E402

from pipeline.alerts import save_alerts  # noqa: E402
from pipeline.silver import TRIP_COLUMNS  # noqa: E402
from pipeline.spark import get_spark  # noqa: E402

ADDED = ["ingested_at", "source_file"]  # by bronze, so not part of the source

COLUMNS = {
    "trips": list(TRIP_COLUMNS),
    "zones": ["LocationID", "Borough", "Zone", "service_zone"],
    "weather": [
        "time",
        "temperature_2m",
        "precipitation",
        "snowfall",
        "wind_speed_10m",
    ],
}

# The share of empty values allowed. Columns not listed must have none.
# These five are empty together in 2.3% to 6.2% of trips in clean months.
EMPTY_ALLOWED = {
    "passenger_count": 0.08,
    "RatecodeID": 0.08,
    "store_and_fwd_flag": 0.08,
    "congestion_surcharge": 0.08,
    "Airport_fee": 0.08,
}

# (lowest, highest, share allowed outside). Clean trips have a few extreme
# values, at most 0.003% of rows. Refunds make negative amounts normal.
RANGES = {
    "trips": {
        "PULocationID": (1, 265, 0),
        "DOLocationID": (1, 265, 0),
        "trip_distance": (0, 200, 0.0001),
        "fare_amount": (-500, 500, 0.0001),
        "total_amount": (-500, 500, 0.0001),
    },
    "zones": {"LocationID": (1, 265, 0)},
    "weather": {
        "temperature_2m": (-30, 45, 0),  # Celsius
        "precipitation": (0, 100, 0),  # mm in an hour
        "snowfall": (0, 15, 0),  # cm in an hour
        "wind_speed_10m": (0, 150, 0),  # km/h
    },
}


def expectations(name, present):
    """Build the checks for a table. `present` is the columns it really has."""

    def label(check, column=None, allowed=0):
        return {"check": check, "column": column, "allowed": allowed}

    checks = [
        gxe.ExpectTableColumnsToMatchSet(
            column_set=COLUMNS[name] + ADDED, meta=label("schema")
        ),
        gxe.ExpectCompoundColumnsToBeUnique(
            column_list=[c for c in present if c not in ADDED],
            ignore_row_if="never",
            meta=label("unique"),
        ),
    ]
    # A missing column already fails the schema check.
    for column in (c for c in COLUMNS[name] if c in present):
        allowed = EMPTY_ALLOWED.get(column, 0)
        checks.append(
            gxe.ExpectColumnValuesToNotBeNull(
                column=column,
                mostly=1 - allowed,
                meta=label("not_empty", column, allowed),
            )
        )
        if column in RANGES[name]:
            low, high, allowed = RANGES[name][column]
            checks.append(
                gxe.ExpectColumnValuesToBeBetween(
                    column=column,
                    min_value=low,
                    max_value=high,
                    mostly=1 - allowed,
                    meta=label("range", column, allowed),
                )
            )
    return checks


def to_alert(name, result):
    if result.exception_info.get("raised_exception"):
        # A check that could not run says nothing about the data.
        raise RuntimeError(result.exception_info["exception_message"])
    meta, found = result.expectation_config.meta, result.result
    if meta["check"] == "schema":
        mismatched = found["details"]["mismatched"]
        missing = sorted(mismatched.get("missing", []))
        extra = sorted(mismatched.get("unexpected", []))
        observed = len(missing) + len(extra)
        details = f"missing columns: {missing}, unexpected columns: {extra}"
    else:
        observed = found["unexpected_percent"] / 100
        details = f"{found['unexpected_count']} of {found['element_count']} rows failed"
    return {
        "table": f"bronze/{name}",
        "column": meta["column"],
        "check": meta["check"],
        "observed": observed,
        "threshold": meta["allowed"],
        "details": details,
    }


def check_table(name, df):
    """Return one alert for each rule the table breaks."""
    for column in RANGES[name]:
        if column in df.columns:
            # CSV values are text. One that is not a number becomes empty.
            df = df.withColumn(column, F.col(column).cast("double"))

    context = gx.get_context(mode="ephemeral")
    context.variables.progress_bars = {"globally": False}
    batch = (
        context.data_sources.add_spark("bronze", persist=False)
        .add_dataframe_asset(name)
        .add_batch_definition_whole_dataframe("all")
        .get_batch({"dataframe": df})
    )
    suite = gx.ExpectationSuite(name, expectations=expectations(name, df.columns))
    results = batch.validate(suite, result_format="BASIC").results
    return [to_alert(name, result) for result in results if not result.success]


def detect(spark, data, run_id):
    """Check every bronze table and add any failures to the alerts table."""
    alerts = []
    for name in COLUMNS:
        df = spark.read.format("delta").load(str(Path(data) / "bronze" / name))
        alerts += check_table(name, df)
    save_alerts(spark, data, run_id, "rules", alerts)
    return alerts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    args = parser.parse_args()

    spark = get_spark("rules")
    alerts = detect(spark, args.data, args.run_id)
    for alert in alerts:
        where = ".".join(filter(None, [alert["table"], alert["column"]]))
        print(f"alert {alert['check']} {where}: {alert['details']}")
    print(f"{len(alerts)} alerts")
    spark.stop()


if __name__ == "__main__":
    main()
