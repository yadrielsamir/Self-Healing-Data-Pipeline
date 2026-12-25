import json

import pytest
from pyspark.sql import functions as F
from pyspark.sql.utils import AnalysisException

from pipeline import run as pipeline_run
from pipeline.bronze import read_raw
from pipeline.faults import Fault, inject

TRIPS = 3100  # 100 a day


@pytest.fixture(scope="module")
def raw(spark, tmp_path_factory):
    """A month of simple trips and weather. Trip 0 has a distance of 0."""
    raw = tmp_path_factory.mktemp("clean")
    start = F.lit("2024-01-01").cast("timestamp_ntz")
    spark.range(TRIPS, numPartitions=1).select(
        F.col("id").cast("int").alias("VendorID"),
        (start + F.expr("make_interval(0, 0, 0, cast(id / 100 as int), 12)")).alias(
            "tpep_pickup_datetime"
        ),
        F.col("id").cast("double").alias("trip_distance"),
    ).write.parquet(str(raw / "trips"))
    [part] = (raw / "trips").glob("*.parquet")
    part.rename(raw / "trips" / "yellow_tripdata_2024-01.parquet")

    (raw / "zones").mkdir()
    (raw / "zones" / "zones.csv").write_text("LocationID,Zone\n1,Airport\n2,N/A\n")
    (raw / "weather").mkdir()
    (raw / "weather" / "weather_2024-01.csv").write_text(
        "time,temperature_2m\n2024-01-01T00:00,10.0\n2024-01-31T23:00,-40.0\n"
    )
    return raw


def rows(spark, folder, source="trips"):
    return [tuple(row) for row in read_raw(spark, source, folder).collect()]


def affected(spark, out, fault=0):
    table = spark.read.parquet(str(out / "affected_rows")).filter(F.col("fault") == fault)
    return {row.row for row in table.collect()}


def test_missing_values_match_the_manifest(spark, raw, tmp_path):
    out = tmp_path / "out"
    fault = Fault("missing_values", "trips", "trip_distance", severity=0.2)
    manifest = inject(spark, raw, out, [fault], seed=1)

    hit = affected(spark, out)
    assert 0.17 < len(hit) / TRIPS < 0.23
    before, after = rows(spark, raw), rows(spark, out / "raw")
    assert after == [
        (*row[:2], None) if i in hit else row for i, row in enumerate(before)
    ]
    assert json.loads((out / "manifest.json").read_text()) == manifest == {
        "seed": 1,
        "faults": [
            {
                "type": "missing_values",
                "source": "raw/trips",
                "column": "trip_distance",
                "severity": 0.2,
                "gradual": False,
                "affected_rows": len(hit),
                "total_rows": TRIPS,
            }
        ],
    }
    for source in ("zones", "weather"):
        assert rows(spark, out / "raw", source) == rows(spark, raw, source)


def test_duplicates_are_exact_copies(spark, raw, tmp_path):
    out = tmp_path / "out"
    inject(spark, raw, out, [Fault("duplicates", "trips", severity=0.1)], seed=1)
    hit = affected(spark, out)
    assert hit
    before = rows(spark, raw)
    expected = [r for i, r in enumerate(before) for _ in range(2 if i in hit else 1)]
    assert rows(spark, out / "raw") == expected


def test_wrong_units_skip_values_that_would_not_change(spark, raw, tmp_path):
    out = tmp_path / "out"
    faults = [
        Fault("wrong_units", "trips", "trip_distance"),
        Fault("wrong_units", "weather", "temperature_2m"),
    ]
    inject(spark, raw, out, faults, seed=1)
    assert affected(spark, out) == set(range(1, TRIPS))  # 0 miles is 0 km
    assert rows(spark, out / "raw")[100][2] == 160.93
    # -40 is the same in both scales
    assert affected(spark, out, fault=1) == {0}
    assert [r[1] for r in rows(spark, out / "raw", "weather")] == ["50.0", "-40.0"]


def test_renamed_column_keeps_its_values(spark, raw, tmp_path):
    out = tmp_path / "out"
    manifest = inject(spark, raw, out, [Fault("renamed_column", "zones", "Zone")], seed=1)
    table = read_raw(spark, "zones", out / "raw")
    assert table.columns == ["LocationID", "Zone_v2"]
    assert rows(spark, out / "raw", "zones") == [("1", "Airport"), ("2", "N/A")]
    assert manifest["faults"][0]["new_name"] == "Zone_v2"
    assert manifest["faults"][0]["affected_rows"] == 2


def test_gradual_fault_grows_through_the_month(spark, raw, tmp_path):
    out = tmp_path / "out"
    fault = Fault("missing_values", "trips", "trip_distance", 0.8, gradual=True)
    inject(spark, raw, out, [fault], seed=1)
    hit = affected(spark, out)
    third = TRIPS // 3
    parts = [sum(i // third == n for i in hit) / third for n in range(3)]
    # Averages for each third of a climb from 0 to 0.8
    assert parts == pytest.approx([0.13, 0.4, 0.67], abs=0.06)


MIXED = [
    Fault("missing_values", "trips", "VendorID", 0.3),
    Fault("wrong_units", "trips", "trip_distance", 0.3, gradual=True),
    Fault("duplicates", "trips", severity=0.3),
    Fault("renamed_column", "weather", "temperature_2m"),
]


def test_multiple_faults_repeat_with_the_same_seed(spark, raw, tmp_path):
    a = inject(spark, raw, tmp_path / "a", MIXED, seed=1)
    b = inject(spark, raw, tmp_path / "b", MIXED, seed=1)
    c = inject(spark, raw, tmp_path / "c", MIXED, seed=2)
    assert a == b
    assert all(fault["affected_rows"] > 0 for fault in a["faults"])
    assert rows(spark, tmp_path / "a" / "raw") == rows(spark, tmp_path / "b" / "raw")
    for i in range(3):
        same = affected(spark, tmp_path / "a", i)
        assert same == affected(spark, tmp_path / "b", i)
        assert same != affected(spark, tmp_path / "c", i)
    # Each fault picks its own rows.
    assert affected(spark, tmp_path / "a", 0) != affected(spark, tmp_path / "a", 2)


def test_pipeline_runs_on_the_broken_copy(spark, data, tmp_path):
    out = tmp_path / "dup"
    inject(spark, data / "raw", out, [Fault("duplicates", "trips")], seed=1)
    pipeline_run.run(spark, out)
    assert spark.read.format("delta").load(str(out / "bronze/trips")).count() == 8
    assert spark.read.format("delta").load(str(out / "silver/trips")).count() == 3

    out = tmp_path / "rename"
    inject(spark, data / "raw", out, [Fault("renamed_column", "trips", "VendorID")], 1)
    with pytest.raises(AnalysisException, match="VendorID"):
        pipeline_run.run(spark, out)


@pytest.mark.parametrize(
    "fault, message",
    [
        (("typo", "trips", "VendorID"), "unknown fault type"),
        (("duplicates", "typo"), "unknown source"),
        (("duplicates", "trips", None, 0), "severity"),
        (("duplicates", "trips", None, 1.1), "severity"),
        (("missing_values", "trips"), "needs a column"),
        (("wrong_units", "zones", "Zone"), "no unit change"),
        (("renamed_column", "trips", "VendorID", 0.5), "every row"),
        (("duplicates", "zones", None, 0.5, True), "no time column"),
    ],
)
def test_bad_faults_are_refused(fault, message):
    with pytest.raises(ValueError, match=message):
        Fault(*fault)


def test_bad_requests_are_refused(spark, raw, tmp_path):
    fault = Fault("missing_values", "trips", "VendorID")
    with pytest.raises(ValueError, match="one fault"):
        inject(spark, raw, tmp_path / "a", [fault, fault], seed=1)
    with pytest.raises(ValueError, match="no column"):
        inject(spark, raw, tmp_path / "b", [Fault("missing_values", "trips", "typo")], 1)
    # Never write into a folder that already holds data, such as the real one.
    with pytest.raises(FileExistsError):
        inject(spark, raw, raw, [fault], seed=1)
