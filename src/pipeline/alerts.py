"""The alerts table that every detection layer writes to."""

from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
    run_id string,        -- groups the alerts from one run
    detected_at timestamp,
    detector string,      -- which layer raised it, such as rules
    table string,         -- a name from the lineage graph
    column string,        -- empty when the whole table is affected
    check string,
    observed double,      -- what was measured
    threshold double,     -- the limit it went over
    details string
"""


def save_alerts(spark, data, run_id, detector, alerts):
    """Add alerts to the table. An empty list still creates the table."""
    now = datetime.now(timezone.utc)
    rows = [
        (
            run_id,
            now,
            detector,
            alert["table"],
            alert["column"],
            alert["check"],
            float(alert["observed"]),
            float(alert["threshold"]),
            alert["details"],
        )
        for alert in alerts
    ]
    df = spark.createDataFrame(rows, SCHEMA)
    df.write.format("delta").mode("append").save(str(Path(data) / "alerts"))


def read_alerts(spark, data):
    return spark.read.format("delta").load(str(Path(data) / "alerts"))
