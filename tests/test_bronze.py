import pytest

from pipeline.bronze import SOURCES, load_bronze, read_raw

ADDED = ["ingested_at", "source_file"]


@pytest.fixture
def raw(spark, tmp_path):
    """Small raw files that include rows a cleaning step would change."""
    raw = tmp_path / "raw"
    for name in SOURCES:
        (raw / name).mkdir(parents=True)

    trips = spark.createDataFrame(
        [(1, 12.5), (1, 12.5), (2, -4.0), (None, None)],
        "VendorID int, fare_amount double",
    )
    trips.coalesce(1).write.mode("overwrite").parquet(str(raw / "trips"))
    (raw / "zones" / "zones.csv").write_text(
        "LocationID,Borough\n001,Queens\n264,Unknown\n265,N/A\n"
    )
    (raw / "weather" / "weather.csv").write_text(
        "time,temperature_2m\n2024-01-01T00:00,5.10\n2024-01-01T01:00,\n"
    )
    return raw


@pytest.mark.parametrize("name, rows", [("trips", 4), ("zones", 3), ("weather", 2)])
def test_bronze_matches_raw(spark, raw, tmp_path, name, rows):
    path = load_bronze(spark, name, raw, tmp_path / "bronze")
    table = spark.read.format("delta").load(path)
    source = read_raw(spark, name, raw)

    assert table.count() == source.count() == rows
    assert table.columns == source.columns + ADDED
    unchanged = table.drop(*ADDED)
    assert unchanged.dtypes == source.dtypes
    assert unchanged.exceptAll(source).isEmpty()


def test_ingestion_columns_are_filled(spark, raw, tmp_path):
    path = load_bronze(spark, "zones", raw, tmp_path / "bronze")
    rows = spark.read.format("delta").load(path).select(*ADDED).collect()
    assert all(row.ingested_at is not None for row in rows)
    assert {row.source_file for row in rows} == {"zones.csv"}


def test_csv_values_stay_as_written(spark, raw, tmp_path):
    path = load_bronze(spark, "zones", raw, tmp_path / "bronze")
    rows = spark.read.format("delta").load(path).collect()
    assert {row.LocationID for row in rows} == {"001", "264", "265"}


def test_rerun_does_not_duplicate_rows(spark, raw, tmp_path):
    load_bronze(spark, "zones", raw, tmp_path / "bronze")
    path = load_bronze(spark, "zones", raw, tmp_path / "bronze")
    assert spark.read.format("delta").load(path).count() == 3


def test_partial_download_is_ignored(spark, raw, tmp_path):
    (raw / "zones" / "more.csv.part").write_text("LocationID,Borough\n9,Queens\n")
    path = load_bronze(spark, "zones", raw, tmp_path / "bronze")
    assert spark.read.format("delta").load(path).count() == 3
