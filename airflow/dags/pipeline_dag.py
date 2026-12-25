"""Run bronze, silver, and gold in order, and record how long each one took."""

import json
import os
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

PYTHON = os.environ["PIPELINE_PYTHON"]
DATA = Path(os.environ["PIPELINE_DATA"])


def record_times(context):
    """Add one line per finished task to data/metrics/task_times.jsonl."""
    ti = context["ti"]
    line = {
        "run_id": ti.run_id,
        "task": ti.task_id,
        "state": ti.state.value,
        "start": ti.start_date.isoformat(),
        "end": ti.end_date.isoformat(),
        "seconds": round((ti.end_date - ti.start_date).total_seconds(), 3),
    }
    path = DATA / "metrics" / "task_times.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as out:
        out.write(json.dumps(line) + "\n")


with DAG(
    "pipeline",
    description=__doc__,
    schedule=None,  # the source data is a fixed month, so runs are started by hand
    max_active_runs=1,  # each run replaces the same tables
    default_args={
        "on_success_callback": record_times,
        "on_failure_callback": record_times,
    },
):
    bronze = BashOperator(
        task_id="bronze",
        bash_command=f"{PYTHON} -m pipeline.bronze --raw {DATA}/raw --out {DATA}/bronze",
    )
    silver = BashOperator(
        task_id="silver",
        bash_command=f"{PYTHON} -m pipeline.silver --bronze {DATA}/bronze --out {DATA}/silver",
    )
    gold = BashOperator(
        task_id="gold",
        bash_command=f"{PYTHON} -m pipeline.gold --silver {DATA}/silver --out {DATA}/gold",
    )
    bronze >> silver >> gold
