"""Run bronze, silver, and gold in order. An error stops the layers after it."""

import argparse
from pathlib import Path

from pipeline.bronze import SOURCES, load_bronze
from pipeline.gold import load_gold
from pipeline.silver import load_silver
from pipeline.spark import get_spark


def run(spark, data):
    data = Path(data)
    for name in SOURCES:
        load_bronze(spark, name, data / "raw", data / "bronze")
    print("bronze done")
    load_silver(spark, data / "bronze", data / "silver")
    print("silver done")
    load_gold(spark, data / "silver", data / "gold")
    print("gold done")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()

    spark = get_spark("pipeline")
    run(spark, args.data)
    spark.stop()


if __name__ == "__main__":
    main()
