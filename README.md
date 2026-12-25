# Self-Healing-Data-Pipeline
PySpark and Delta Lake pipeline on AWS that detects bad data, traces it to its source, and recovers automatically. Uses fault injection to measure the accuracy, speed, and cloud cost of each step.

## Run the pipeline
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
python -m pipeline.download
python -m pipeline.run
```
This needs Python 3.11 and Java 17. `pipeline.run` builds bronze, silver, and gold in order, and stops if one fails. Tables are saved under `data/`.

| Gold table | One row per |
|---|---|
| `daily_zones` | Day and pickup zone, with trips and revenue |
| `hourly_demand` | Hour, with trips, revenue, and weather |

## Run it with Airflow
Airflow runs in Docker and needs the raw data downloaded first.
```
docker compose up -d --build
docker compose exec airflow airflow dags trigger pipeline
```
Watch the run at http://localhost:8080. If a task fails, the tasks after it do not run. Each finished task adds its start time, end time, and result to `data/metrics/task_times.jsonl`. Stop Airflow with `docker compose down`, which clears its run history but keeps everything in `data/`.

## Silver cleaning rules
Silver holds one row per valid trip, joined to its zones and the weather for its pickup hour. Exact duplicate rows are dropped. Rows that break a rule below go to `trips_rejected` with the reason. If a row breaks several, the first one listed is recorded.

| Reason | Rule |
|---|---|
| `missing_value` | Pickup or dropoff time, pickup or dropoff zone, distance, fare, or total is empty |
| `outside_month` | Pickup is not in the month of the source file |
| `bad_duration` | Dropoff is not after pickup, or is more than 24 hours later |
| `bad_distance` | Distance is below 0 or above 200 miles |
| `negative_amount` | Fare or total is below 0, which is how refunds are recorded |
| `refunded` | A charge cancelled by a refund for the same trip and total |

Some odd values are kept on purpose. An empty passenger count and a distance of 0 are common in the source, and the rest of the trip is still usable. Trips with no matching zone or weather are also kept, with those columns empty.
