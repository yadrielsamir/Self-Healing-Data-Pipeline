from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession


def test_delta_roundtrip(tmp_path):
    builder = (
        SparkSession.builder.master("local[2]")
        .appName("smoke")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
    )
    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    path = str(tmp_path / "t")
    spark.range(5).write.format("delta").save(path)
    assert spark.read.format("delta").load(path).count() == 5
    spark.stop()