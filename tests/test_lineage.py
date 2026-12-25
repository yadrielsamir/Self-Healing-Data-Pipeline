from pathlib import Path
from urllib.parse import unquote, urlparse

import networkx as nx
import pytest
from pyspark.sql.readwriter import DataFrameWriter

from pipeline import run as pipeline_run
from pipeline.lineage import build_graph, upstream_sources

ALL_SOURCES = {"raw/trips", "raw/zones", "raw/weather"}


@pytest.mark.parametrize(
    "table, sources",
    [
        ("gold/daily_zones", ALL_SOURCES),
        ("gold/hourly_demand", ALL_SOURCES),
        ("silver/trips", ALL_SOURCES),
        ("silver/trips_rejected", {"raw/trips"}),
        ("bronze/weather", {"raw/weather"}),
        ("raw/trips", set()),
    ],
)
def test_upstream_sources(table, sources):
    assert upstream_sources(build_graph(), table) == sources


def test_unknown_table_is_an_error():
    with pytest.raises(nx.NetworkXError):
        upstream_sources(build_graph(), "gold/typo")


def test_graph_matches_the_real_pipeline(spark, data, monkeypatch):
    """Run the pipeline and note which files each saved table was read from."""

    def table_name(path):
        # .../silver/trips/part-0.parquet -> silver/trips
        path = Path(unquote(urlparse(str(path)).path)).resolve()
        return "/".join(path.relative_to(data.resolve()).parts[:2])

    edges = set()
    real_save = DataFrameWriter.save

    def save(writer, path=None, *args, **kwargs):
        for file in writer._df.inputFiles():
            edges.add((table_name(file), table_name(path)))
        return real_save(writer, path, *args, **kwargs)

    monkeypatch.setattr(DataFrameWriter, "save", save)
    pipeline_run.run(spark, data)
    assert edges == set(build_graph().edges)

    saved = {table_name(log.parent) for log in data.rglob("_delta_log")}
    assert saved | ALL_SOURCES == set(build_graph().nodes)
