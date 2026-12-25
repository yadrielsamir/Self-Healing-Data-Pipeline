"""Make a copy of the raw data with faults added on purpose.

The faults and seed come from a config file, described in the README. The copy
is a normal data folder, so the pipeline runs on it unchanged. Beside it are
manifest.json, which says what was broken, and affected_rows, which lists the
row numbers in the original file.
"""

import argparse
import json
import re
import shutil
from calendar import monthrange
from dataclasses import asdict, dataclass
from functools import reduce
from pathlib import Path

from pyspark.sql import functions as F

from pipeline.bronze import SOURCES, read_raw
from pipeline.spark import get_spark

ROW = "_row"
TIME_COLUMNS = {"trips": "tpep_pickup_datetime", "weather": "time"}

# What each column becomes if its source switches units.
UNIT_CHANGES = {
    ("trips", "trip_distance"): lambda miles: miles * 1.609344,  # km
    ("trips", "fare_amount"): lambda dollars: dollars * 100,  # cents
    ("trips", "total_amount"): lambda dollars: dollars * 100,  # cents
    ("weather", "temperature_2m"): lambda c: c * 9 / 5 + 32,  # Fahrenheit
    ("weather", "precipitation"): lambda mm: mm / 25.4,  # inches
    ("weather", "snowfall"): lambda cm: cm / 2.54,  # inches
    ("weather", "wind_speed_10m"): lambda kmh: kmh / 1.609344,  # mph
}
TYPES = ["missing_values", "duplicates", "wrong_units", "renamed_column"]


@dataclass(frozen=True)
class Fault:
    """One fault. Severity is the chance that each row is hit.

    A gradual fault starts at zero on the first day of the month and reaches
    the full severity on the last.
    """

    type: str
    source: str
    column: str | None = None
    severity: float = 1.0
    gradual: bool = False

    def __post_init__(self):
        if self.type not in TYPES:
            raise ValueError(f"unknown fault type: {self.type}")
        if self.source not in SOURCES:
            raise ValueError(f"unknown source: {self.source}")
        if not 0 < self.severity <= 1:
            raise ValueError("severity must be above 0 and at most 1")
        if (self.column is None) != (self.type == "duplicates"):
            raise ValueError("every fault except duplicates needs a column")
        if self.type == "wrong_units" and (self.source, self.column) not in UNIT_CHANGES:
            raise ValueError(f"no unit change for {self.source}.{self.column}")
        if self.type == "renamed_column" and (self.severity != 1 or self.gradual):
            raise ValueError("a renamed column always affects every row at once")
        if self.gradual and self.source not in TIME_COLUMNS:
            raise ValueError(f"{self.source} has no time column for a gradual fault")


def month_progress(source, file_name):
    """How far through the file's month each row is, from 0 to 1."""
    month = re.search(r"\d{4}-\d{2}", file_name).group()
    days = monthrange(*map(int, month.split("-")))[1]

    def seconds(column):
        return F.unix_timestamp(column.cast("timestamp"))

    elapsed = seconds(F.col(TIME_COLUMNS[source])) - seconds(F.lit(f"{month}-01"))
    progress = elapsed / (days * 24 * 60 * 60)
    return F.coalesce(F.least(F.greatest(progress, F.lit(0.0)), F.lit(1.0)), F.lit(0.0))


def broken_value(fault, kind):
    """The value a missing or wrong unit fault leaves in a cell."""
    if fault.type == "missing_values":
        return F.lit(None).cast(kind)
    change = UNIT_CHANGES[fault.source, fault.column]
    return F.round(change(F.col(fault.column).cast("double")), 2).cast(kind)


def is_hit(fault, seed, df, file_name):
    """Pick rows from the seed and row number, so the choice always repeats."""
    if fault.type == "renamed_column":
        return F.lit(True)
    key = f"{seed}:{fault.type}:{fault.source}:{fault.column}"
    draw = F.pmod(F.xxhash64(F.lit(key), F.col(ROW)), F.lit(1_000_000)) / 1_000_000
    chance = F.lit(fault.severity)
    if fault.gradual:
        chance = chance * month_progress(fault.source, file_name)
    hit = draw < chance
    if fault.type == "duplicates":
        return hit
    # Skip cells the fault would not change, such as a distance of 0.
    old = F.col(fault.column)
    return hit & ~old.eqNullSafe(broken_value(fault, df.schema[fault.column].dataType))


def break_source(df, faults, seed, file_name):
    """Return the broken rows, and a table of which rows each fault hit.

    `faults` maps each fault's position in the manifest to the fault.
    """
    for fault in faults.values():
        if fault.column is not None and fault.column not in df.columns:
            raise ValueError(f"{fault.source} has no column {fault.column}")

    # Choose every row before changing any, so faults do not affect each other.
    hits = {i: is_hit(fault, seed, df, file_name) for i, fault in faults.items()}
    affected = reduce(
        lambda a, b: a.union(b),
        (df.filter(hit).select(F.lit(i).alias("fault"), F.col(ROW).alias("row"))
         for i, hit in hits.items()),
    )

    marked = df.select("*", *(hit.alias(f"_hit{i}") for i, hit in hits.items()))
    broken = marked
    for i, fault in faults.items():
        if fault.type in ("missing_values", "wrong_units"):
            value = broken_value(fault, df.schema[fault.column].dataType)
            broken = broken.withColumn(
                fault.column, F.when(F.col(f"_hit{i}"), value).otherwise(F.col(fault.column))
            )
    # Copy rows after changing values, so the copies are exact.
    for i, fault in faults.items():
        if fault.type == "duplicates":
            broken = broken.union(broken.filter(F.col(f"_hit{i}")))
    for fault in faults.values():
        if fault.type == "renamed_column":
            broken = broken.withColumnRenamed(fault.column, new_name(fault))
    return broken.drop(*(f"_hit{i}" for i in hits)), affected


def new_name(fault):
    return f"{fault.column}_v2"


def read_numbered(spark, source, raw):
    """Read a raw source and number its rows in file order."""
    df = read_raw(spark, source, raw)
    if SOURCES[source]["format"] == "parquet":
        return df.select("*", F.col("_metadata.row_index").alias(ROW))
    return df.coalesce(1).withColumn(ROW, F.monotonically_increasing_id())


def write_one_file(df, path, kind):
    """Save as a single file with a chosen name, which Spark cannot do itself."""
    temp = path.with_name(path.name + ".part")
    df.coalesce(1).sortWithinPartitions(ROW).drop(ROW).write.format(kind).option(
        "header", True
    ).save(str(temp))
    [part] = temp.glob("part-*")
    part.replace(path)
    shutil.rmtree(temp)


def inject(spark, raw, out, faults, seed):
    """Write a broken copy of `raw` to `out/raw` and return its manifest."""
    raw, out = Path(raw), Path(out)
    targets = [(fault.source, fault.column) for fault in faults]
    if len(set(targets)) < len(targets):
        raise ValueError("only one fault is allowed per column")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")

    entries = [asdict(fault) for fault in faults]
    for i, fault in enumerate(faults):
        # Matches the names in the lineage graph.
        entries[i]["source"] = f"raw/{fault.source}"
        if fault.type == "renamed_column":
            entries[i]["new_name"] = new_name(fault)

    for source, options in SOURCES.items():
        [file] = (raw / source).glob(options["pathGlobFilter"])
        target = out / "raw" / source / file.name
        target.parent.mkdir(parents=True)
        chosen = {i: fault for i, fault in enumerate(faults) if fault.source == source}
        if not chosen:
            shutil.copyfile(file, target)
            continue
        df = read_numbered(spark, source, raw)
        broken, affected = break_source(df, chosen, seed, file.name)
        write_one_file(broken, target, options["format"])
        rows_path = str(out / "affected_rows")
        affected.write.mode("append").parquet(rows_path)
        counts = dict(
            spark.read.parquet(rows_path).groupBy("fault").count().collect()
        )
        total = df.count()
        for i in chosen:
            entries[i].update(affected_rows=counts.get(i, 0), total_rows=total)

    manifest = {"seed": seed, "faults": entries}
    # Written last, so a folder with a manifest is always complete.
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, required=True, help="a new data folder")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    faults = [Fault(**fault) for fault in config["faults"]]
    spark = get_spark("faults")
    manifest = inject(spark, args.raw, args.out, faults, config["seed"])
    print(json.dumps(manifest, indent=2))
    spark.stop()


if __name__ == "__main__":
    main()
