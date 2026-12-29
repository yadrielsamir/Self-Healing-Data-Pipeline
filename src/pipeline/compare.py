"""Compare the three detection layers on the same faults.

Each fault is added to a clean month on its own, and every layer checks the
result. Nothing is added to the alerts table.
"""

import argparse
import json
import tempfile
from pathlib import Path

import joblib
from pyspark.sql import functions as F

from pipeline import forest, rules, statistical
from pipeline.faults import Fault
from pipeline.spark import get_spark

LAYERS = ["rules", "statistical", "isolation_forest"]
SEED = 1  # not the seed used to tune the forest

FAULTS = [
    Fault("missing_values", "trips", "fare_amount", 0.01),
    Fault("missing_values", "trips", "passenger_count", 0.01),
    Fault("duplicates", "trips", severity=0.01),
    Fault("renamed_column", "trips", "VendorID"),
    Fault("wrong_units", "trips", "total_amount", 0.01),
    Fault("wrong_units", "trips", "trip_distance", 0.05),
    Fault("wrong_units", "trips", "trip_distance", 0.2),
    Fault("wrong_units", "trips", "trip_distance", 0.2, gradual=True),
    Fault("wrong_units", "weather", "temperature_2m", 0.1),
    Fault("wrong_units", "weather", "temperature_2m", 0.5),
    Fault("wrong_units", "weather", "wind_speed_10m", 0.5),
    Fault("wrong_units", "weather", "wind_speed_10m", 1.0),
]


def check_layers(name, df, baseline, models):
    """Return how many alerts each layer raises for one bronze table."""
    profile = {name: statistical.profile_table(name, df)}
    odd = forest.check_table(models[name], df) if name in models else None
    return {
        "rules": len(rules.check_table(name, df)),
        "statistical": len(statistical.compare(baseline, profile)),
        "isolation_forest": int(odd is not None),
    }


def describe(fault):
    words = [f"{fault.severity:.0%}", fault.type.replace("_", " "), fault.source]
    if fault.column:
        words[-1] += f".{fault.column}"
    return " ".join(words + ["(gradual)"] * fault.gradual)


def compare(spark, data, faults, baseline, models):
    """Yield (description, alerts by layer) for clean data, then each fault."""
    data = Path(data)
    for name in rules.COLUMNS:
        clean = spark.read.format("delta").load(str(data / "bronze" / name))
        yield f"clean {name}", check_layers(name, clean, baseline, models)
    for fault in faults:
        broken = forest.broken_table(spark, fault, data / "raw", SEED)
        with tempfile.TemporaryDirectory() as temp:
            # Saved first, so the layers do not each repeat the damage.
            path = str(Path(temp) / fault.source)
            broken.withColumn("ingested_at", F.current_timestamp()).write.format(
                "delta"
            ).save(path)
            saved = spark.read.format("delta").load(path)
            yield describe(fault), check_layers(fault.source, saved, baseline, models)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--baseline", type=Path, default=Path("data/baseline.json"))
    parser.add_argument("--model", type=Path, default=Path("data/forest.joblib"))
    parser.add_argument("--config", type=Path, help="fault config to use instead")
    args = parser.parse_args()

    faults = FAULTS
    if args.config:
        faults = [Fault(**f) for f in json.loads(args.config.read_text())["faults"]]
    baseline = json.loads(args.baseline.read_text())
    models = joblib.load(args.model)

    spark = get_spark("compare")
    print("| Data | " + " | ".join(LAYERS) + " |")
    print("|---|" + "---|" * len(LAYERS))
    for label, alerts in compare(spark, args.data, faults, baseline, models):
        cells = [str(alerts[layer] or "-") for layer in LAYERS]
        print(f"| {label} | " + " | ".join(cells) + " |", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
