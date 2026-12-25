import pytest

from pipeline.spark import get_spark


@pytest.fixture(scope="session")
def spark():
    session = get_spark("tests", master="local[2]")
    # The default of 200 is far too many for a few test rows.
    session.conf.set("spark.sql.shuffle.partitions", "2")
    yield session
    session.stop()
