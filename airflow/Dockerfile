FROM apache/airflow:2.10.5-python3.12

USER root
RUN apt-get update && \
    apt-get install -y --no-install-recommends fonts-dejavu-core && \
    rm -rf /var/lib/apt/lists/*

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

USER airflow
RUN pip install --no-cache-dir \
    "pydicom>=2.4.4,<4.0" \
    "numpy>=1.26.0" \
    "pillow>=10.0.0"

ENTRYPOINT ["/entrypoint.sh"]
