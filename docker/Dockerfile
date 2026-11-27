FROM apache/spark:3.5.5-python3

USER root

# Install GCC (with OpenMP) for compiling the reused Assignment 2/3 C baselines
# inside the exact same Linux environment, plus Python numerical & telemetry libraries.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        gcc \
        libc6-dev \
        libgomp1 \
        python3-pip \
        procps && \
    rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir \
        numpy==1.24.4 \
        psutil==6.1.0 \
        requests==2.32.3

# Strictly pin internal numeric library threads to 1 per process/worker
# so reported worker/thread counts reflect real parallelism.
ENV OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    PYSPARK_PYTHON=/usr/bin/python3 \
    PYSPARK_DRIVER_PYTHON=/usr/bin/python3

WORKDIR /workspace
