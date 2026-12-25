"""Load each raw source into its own Delta table, unchanged."""

import argparse
from pathlib import Path

from pyspark.sql import functions as F

from pipeline.spark import get_spark

# CSV columns stay as text. Choosing types is the silver layer's job.
# The patterns also skip the .part files left by an interrupted download.
SOURCES = {
    "trips": {"format": "parquet", "pathGlobFilter": "*.parquet"},
    "zones": {"format": "csv", "pathGlobFilter": "*.csv", "header": True},
    "weather": {"format": "csv", "pathGlobFilter": "*.csv", "header": True},
}


def read_raw(spark, name, raw):
    return spark.read.load(str(Path(raw) / name), **SOURCES[name])


def load_bronze(spark, name, raw, bronze):
    """Replace one bronze table with the current raw files.

    Overwriting makes reruns safe, and Delta keeps the earlier versions.
    """
    df = read_raw(spark, name, raw).select(
        "*",
        F.current_timestamp().alias("ingested_at"),
        F.col("_metadata.file_name").alias("source_file"),
    )
    path = str(Path(bronze) / name)
    df.write.format("delta").mode("overwrite").save(path)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/bronze"))
    args = parser.parse_args()

    spark = get_spark("bronze")
    for name in SOURCES:
        path = load_bronze(spark, name, args.raw, args.out)
        rows = spark.read.format("delta").load(path).count()
        print(f"saved {path} ({rows} rows)")
    spark.stop()


if __name__ == "__main__":
    main()
