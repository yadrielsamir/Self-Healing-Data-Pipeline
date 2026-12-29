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

## Inject faults
This breaks a copy of the raw data on purpose, so detection can be measured. The original files are not changed. List the faults in a JSON file:
```json
{
  "seed": 42,
  "faults": [
    {"type": "missing_values", "source": "trips", "column": "fare_amount", "severity": 0.1},
    {"type": "wrong_units", "source": "weather", "column": "temperature_2m", "severity": 0.5, "gradual": true}
  ]
}
```
Then make the copy and run the pipeline on it:
```
python -m pipeline.faults --config faults.json --out data/experiments/example
python -m pipeline.run --data data/experiments/example
```

| Type | Effect |
|---|---|
| `missing_values` | Empties the column |
| `duplicates` | Repeats whole rows, so it takes no column |
| `wrong_units` | Converts the column to another unit, such as miles to kilometers |
| `renamed_column` | Adds `_v2` to the column name, always for every row |

Severity is the chance that each row is hit, from 0 to 1. A gradual fault climbs from zero at the start of the month to its full severity at the end. The same seed always picks the same rows. An empty fault list makes a clean copy.

Each copy has a `manifest.json` with every fault, its source, and how many rows it changed. The row numbers are in `affected_rows`, counted from 0 in the original file.

## Detect bad data with rules
The first detection layer checks the bronze tables with Great Expectations.
```
python -m pipeline.rules --data data/experiments/example
```

| Check | Raises an alert when |
|---|---|
| `schema` | A column is missing, renamed, or new |
| `not_empty` | Too many values in a column are empty |
| `unique` | Any row appears twice |
| `range` | Too many values are outside the possible range, such as a trip over 200 miles |

Most checks allow no bad rows. The exceptions are quirks of the clean data: five trip columns may be up to 8% empty, and 0.01% of distances, fares, and totals may be out of range. All limits are at the top of `src/pipeline/rules.py`.

Rules cannot catch a wrong unit when the new values still look possible, such as miles changed to kilometers. They also miss a small rise in empty values within the 8% limit.

Every detection layer adds to one Delta table, `alerts`, inside the data folder. Each row has the run, the time, the layer, the table and column, the check, what was measured, and the limit.

## Detect bad data with statistics
The second layer compares bronze with a clean baseline month. It catches shifts where each value still looks possible, such as miles recorded as kilometers. Build the baseline once, from a different month than the one being checked:
```
python -m pipeline.download --month 2024-02 --out data/baseline/raw
python -m pipeline.bronze --raw data/baseline/raw --out data/baseline/bronze
python -m pipeline.statistical --data data/baseline --build
```
Then check any data folder:
```
python -m pipeline.statistical --data data/experiments/example
```

| Check | Test | Raises an alert when |
|---|---|---|
| `distribution` | Kolmogorov-Smirnov | The gap between a column's two distributions is over 0.03 for trips or 0.2 for weather |
| `volume` | Mann-Whitney | The usual number of rows per day changes by over 15% for trips or 5% for weather |

The zone table has no dates, so its total number of rows is compared instead, with a limit of 5%. Both tests also need a p-value under 0.01. The p-value is not enough alone, because with millions of rows even harmless changes pass it.

The limits come from comparing clean months. Between January and February 2024, the largest gap was 0.012 for trips and 0.118 for weather. To try other limits, copy `LIMITS` from `src/pipeline/statistical.py` into a JSON file and pass it with `--limits`.

The baseline should be close in time to the data. With February 2024 as the baseline, clean data from December 2023 raises five alerts, because fares and weather really were different.

## Detect bad data with an Isolation Forest
The third layer sums up bronze as one row per hour, with features such as typical speed and the share of trips too cheap for their distance. A model learns normal hours from the clean baseline month, then raises an alert when over 5% of trip hours or 2% of weather hours look unusual.
```
python -m pipeline.forest --data data/baseline --train
python -m pipeline.forest --data data/experiments/example
```
Training only uses clean data. Faults are added to copies of the baseline month to choose between settings, and each try is logged in MLflow. To see them:
```
mlflow ui --backend-store-uri sqlite:///data/mlflow/mlflow.db
```
The model cannot learn from anything that never changes in clean data, such as the share of empty fares. It can also overlook a fault that moves only one feature.

## Compare the layers
```
python -m pipeline.compare
```
This adds one fault at a time to January 2024 and shows which layers raise an alert. It takes several minutes.

| Fault | Rules | Statistical | Isolation Forest |
|---|---|---|---|
| None (clean data) | - | - | - |
| 1% of fares empty | caught | - | - |
| 1% of passenger counts empty | - | - | - |
| 1% of trips duplicated | caught | - | - |
| Trip column renamed | caught | - | - |
| 1% of totals in cents | caught | - | caught |
| 5% of distances in kilometers | - | - | caught |
| 20% of distances in kilometers | - | caught | caught |
| 20% of distances in kilometers, gradual | - | - | caught |
| 10% of temperatures in Fahrenheit | caught | - | - |
| 50% of temperatures in Fahrenheit | caught | caught | - |
| 50% of wind speeds in mph | - | - | - |
| 100% of wind speeds in mph | - | caught | - |

Together the layers catch 10 of the 12 faults, and each one catches something the others miss. This is a first check with one seed, not the full experiment. January 2024 was also one of the clean months used to choose the limits.
