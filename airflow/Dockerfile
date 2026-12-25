FROM eclipse-temurin:17-jre AS java

FROM apache/airflow:slim-3.4.1-python3.11
COPY --from=java /opt/java/openjdk /opt/java/openjdk
ENV JAVA_HOME=/opt/java/openjdk

# The pipeline gets its own environment, so its pins cannot clash with Airflow's.
COPY requirements.txt /tmp/requirements.txt
RUN python -m venv /opt/airflow/venv \
    && /opt/airflow/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt

# Start Spark once so the Delta jars are saved in the image.
COPY src/pipeline/spark.py /tmp/spark.py
RUN cd /tmp && /opt/airflow/venv/bin/python -c "import spark; spark.get_spark().stop()"
