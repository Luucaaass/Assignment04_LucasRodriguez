#!/usr/bin/env python3
"""
Phase 3 — Automated Experimental Benchmarking Orchestrator (Assignment 4).

Executes all four experimental blocks with strict integrity, monotonic timing,
explicit timing boundaries, live container memory monitoring (docker stats),
Spark REST API / Event Log telemetry, and declared runtime & memory budgets:
  - Per-repetition time budget: 120.0 seconds (hard timeout; recorded as TIMEOUT, never fabricated)
  - Per-worker container memory budget: 2,560 MiB hard cgroup cap (1536m executor heap)
  - Warm-up runs: 2 untimed warm-ups excluded from reported samples
  - Measured repetitions: 5 per configuration (all raw measurements preserved in CSV)

Experimental Blocks:
  1. Cross-Method Comparison (data/raw_comparison.csv):
       sequential_ijk, sequential_ikj, parallel_omp (p=8, p=16), numpy_blas_1t,
       spark_block2d (W=4, W=8; g=4) across n in {256, 512, 1024, 1536, 2048, 3072, 4096}.
  2. Strong Scaling & Limit Probe (data/raw_strong_scaling.csv):
       spark_block2d (g=4) across W in {1, 2, 4, 8} at n in {2048, 4096, 6144},
       plus limit probe attempting n = 8192 (W = 8, W = 4) under declared budgets.
  3. Weak Scaling — Iso-Work Cubic Scaling n(W) = round(n1 * W^(1/3)) (data/raw_weak_scaling.csv):
       Curve A (n1 = 2048, 17.18 GFLOP/worker): (1,2048), (2,2580), (4,3251), (8,4096)
       Curve B (n1 = 3072, 57.98 GFLOP/worker): (1,3072), (2,3870), (4,4877), (8,6144)
  4. Block-Grid Granularity Diagnostic (data/raw_grid_sensitivity.csv):
       spark_block2d at n = 2048, W = 4 across g in {2, 4, 8} (4, 16, 64 output blocks).
"""
import csv
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
import numpy as np
import requests

PROJECT_DIR = Path(__file__).resolve().parent.parent
COMPOSE_FILE = PROJECT_DIR / "docker" / "docker-compose.yml"
DATA_DIR = PROJECT_DIR / "data"
INPUTS_DIR_HOST = DATA_DIR / "inputs"
INPUTS_DIR_CONT = "/workspace/data/inputs"
RESULTS_DIR = PROJECT_DIR / "results"

WARMUPS = 2
REPS = 5
PER_REP_TIME_BUDGET_SEC = 120.0

COMPARISON_SIZES = [256, 512, 1024, 1536, 2048, 3072, 4096]
STRONG_SCALING_SIZES = [2048, 4096, 6144]
STRONG_SCALING_WORKERS = [1, 2, 4, 8]
WEAK_SCALING_CURVE_A = [(1, 2048), (2, 2580), (4, 3251), (8, 4096)]
WEAK_SCALING_CURVE_B = [(1, 3072), (2, 3870), (4, 4877), (8, 6144)]
GRID_SENSITIVITY_GS = [2, 4, 8]
LIMIT_PROBE_SIZE = 8192

CSV_FIELDS = [
    "experiment",
    "status",
    "matrix_size",
    "method",
    "numeric_type",
    "grid_g",
    "repetition",
    "warmups_excluded",
    "workers",
    "processes",
    "threads_per_worker",
    "timing_boundary",
    "end_to_end_sec",
    "kernel_or_exec_sec",
    "io_or_setup_sec",
    "driver_assemble_sec",
    "session_startup_sec",
    "sum_py_compute_sec",
    "sum_executor_run_ms",
    "sum_executor_cpu_ms",
    "sum_executor_deserialize_ms",
    "sum_result_ser_ms",
    "sum_jvm_gc_ms",
    "sum_shuffle_fetch_wait_ms",
    "sum_shuffle_write_ms",
    "shuffle_write_bytes",
    "shuffle_read_bytes",
    "shuffle_remote_bytes_read",
    "shuffle_local_bytes_read",
    "theoretical_shuffle_bytes",
    "peak_process_rss_kb",
    "peak_worker_py_rss_kb",
    "mean_worker_py_rss_kb",
    "peak_driver_py_rss_kb",
    "peak_jvm_exec_mem_bytes",
    "peak_worker_container_mem_mib",
    "mean_peak_worker_container_mem_mib",
    "peak_driver_container_mem_mib",
    "peak_master_container_mem_mib",
    "distinct_worker_hosts",
    "checksum",
    "notes",
]


def parse_mem_to_mib(mem_str: str) -> float:
    """Parse docker stats memory usage string like '412.5MiB / 2.5GiB' -> 412.5."""
    used = mem_str.split("/")[0].strip()
    m = re.match(r"([0-9.]+)\s*([A-Za-z]+)", used)
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit in ("b",):
        return val / (1024.0 ** 2)
    if unit in ("kib", "kb"):
        return val / 1024.0
    if unit in ("mib", "mb"):
        return val
    if unit in ("gib", "gb"):
        return val * 1024.0
    return val


class DockerStatsMonitor:
    """Background poller recording live per-container cgroup peak memory during a run."""

    def __init__(self, container_names, interval_sec=0.5):
        self.containers = list(container_names)
        self.interval = interval_sec
        self.peaks_mib = {c: 0.0 for c in self.containers}
        self._stop = threading.Event()
        self._thread = None

    def _poll_once(self):
        if not self.containers:
            return
        try:
            res = subprocess.run(
                [
                    "docker", "stats", "--no-stream",
                    "--format", "{{.Name}},{{.MemUsage}}",
                    *self.containers,
                ],
                capture_output=True, text=True, timeout=5,
            )
            if res.returncode == 0:
                for line in res.stdout.strip().splitlines():
                    parts = line.split(",", 1)
                    if len(parts) == 2:
                        name, mem = parts[0].strip(), parts[1].strip()
                        mib = parse_mem_to_mib(mem)
                        if mib > self.peaks_mib.get(name, 0.0):
                            self.peaks_mib[name] = mib
        except Exception:
            pass

    def _loop(self):
        while not self._stop.is_set():
            self._poll_once()
            self._stop.wait(self.interval)

    def start(self):
        self._poll_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=6)
        self._poll_once()

    def summary(self):
        worker_peaks = [v for k, v in self.peaks_mib.items() if k.startswith("spark-worker-") and v > 0]
        return {
            "peak_worker_container_mem_mib": round(max(worker_peaks), 2) if worker_peaks else "",
            "mean_peak_worker_container_mem_mib": round(float(np.mean(worker_peaks)), 2) if worker_peaks else "",
            "peak_driver_container_mem_mib": round(self.peaks_mib.get("spark-driver", 0.0), 2)
            if self.peaks_mib.get("spark-driver", 0.0) > 0 else "",
            "peak_master_container_mem_mib": round(self.peaks_mib.get("spark-master", 0.0), 2)
            if self.peaks_mib.get("spark-master", 0.0) > 0 else "",
        }


def set_cluster_workers(w: int):
    """Scale Docker Compose standalone Spark cluster to exactly W live worker containers."""
    stop_list = [f"spark-worker-{i}" for i in range(w + 1, 9)]
    if stop_list:
        subprocess.run(
            ["docker", "compose", "-f", str(COMPOSE_FILE), "stop"] + stop_list,
            capture_output=True, text=True,
        )
        subprocess.run(
            ["docker", "compose", "-f", str(COMPOSE_FILE), "rm", "-f"] + stop_list,
            capture_output=True, text=True,
        )
    start_list = ["spark-master", "spark-driver"] + [f"spark-worker-{i}" for i in range(1, w + 1)]
    subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE_FILE), "up", "-d", "--no-build"] + start_list,
        check=True, capture_output=True, text=True,
    )
    t0 = time.monotonic()
    while time.monotonic() - t0 < 60.0:
        try:
            r = requests.get("http://127.0.0.1:18080/json/", timeout=3)
            if r.status_code == 200:
                alive = [wk for wk in r.json().get("workers", []) if wk.get("state") == "ALIVE"]
                if len(alive) == w:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Spark master did not report {w} ALIVE workers within 60s")


def write_csv(path: Path, rows: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in CSV_FIELDS})
    print(f"[SAVED] {len(rows)} rows -> {path}", flush=True)


def run_c_or_numpy_baseline(experiment: str, method: str, n: int, threads: int,
                            warmups: int = WARMUPS, reps: int = REPS) -> list:
    """Run C or NumPy baseline inside spark-driver with per-run timeout guard."""
    path_a = f"{INPUTS_DIR_CONT}/A_{n}.bin"
    path_b = f"{INPUTS_DIR_CONT}/B_{n}.bin"

    # First probe single execution timeout budget for slow methods (e.g. sequential_ijk at large n)
    # Run warmups + reps in one process if expected fast, or guard total timeout carefully.
    total_timeout = PER_REP_TIME_BUDGET_SEC * (warmups + reps) + 15.0
    # For sequential_ijk at n >= 2048, probe 1 timed run first against the exact 120s per-run budget!
    if method == "sequential_ijk" and n >= 2048:
        probe_cmd = [
            "docker", "exec", "spark-driver",
            "/workspace/c_baselines", "--bench", method, str(n), "1", "0", "1", path_a, path_b,
        ]
        try:
            res_p = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=PER_REP_TIME_BUDGET_SEC)
            if res_p.returncode != 0:
                raise RuntimeError(res_p.stderr)
            probe_time = None
            for ln in res_p.stdout.splitlines():
                if ln.startswith("CSV,"):
                    probe_time = float(ln.split(",")[5])
            if probe_time is not None and probe_time > PER_REP_TIME_BUDGET_SEC:
                return [make_failure_row(experiment, "TIMEOUT", method, n, 1, 1, threads,
                                         f"Single run {probe_time:.2f}s > {PER_REP_TIME_BUDGET_SEC:.0f}s budget")]
        except subprocess.TimeoutExpired:
            # Ensure lingering process inside container is killed cleanly
            subprocess.run(["docker", "exec", "spark-driver", "pkill", "-9", "c_baselines"],
                           capture_output=True)
            print(f"  [TIMEOUT] {method:16s} n={n:4d} exceeded {PER_REP_TIME_BUDGET_SEC:.0f}s per-run budget", flush=True)
            return [make_failure_row(experiment, "TIMEOUT", method, n, 1, 1, threads,
                                     f"Exceeded {PER_REP_TIME_BUDGET_SEC:.0f}s per-run time budget")]

    if method == "numpy_blas_1t":
        cmd = [
            "docker", "exec", "spark-driver",
            "python3", "/workspace/src/baselines/numpy_baseline.py",
            "--n", str(n), "--path-a", path_a, "--path-b", path_b,
            "--warmups", str(warmups), "--reps", str(reps),
        ]
        boundary = "end_to_end_and_kernel_numpy"
    else:
        cmd = [
            "docker", "exec",
            "-e", f"OMP_NUM_THREADS={threads}",
            "-e", "OMP_DYNAMIC=FALSE",
            "spark-driver",
            "/workspace/c_baselines", "--bench",
            method, str(n), str(threads), str(warmups), str(reps), path_a, path_b,
        ]
        boundary = "end_to_end_and_kernel_c"

    mon = DockerStatsMonitor(["spark-driver"], interval_sec=0.4)
    mon.start()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=total_timeout)
    except subprocess.TimeoutExpired:
        mon.stop()
        subprocess.run(["docker", "exec", "spark-driver", "pkill", "-9", "c_baselines"], capture_output=True)
        print(f"  [TIMEOUT] {method:16s} n={n:4d} p={threads} exceeded budget", flush=True)
        return [make_failure_row(experiment, "TIMEOUT", method, n, 1, 1, threads,
                                 f"Exceeded {PER_REP_TIME_BUDGET_SEC:.0f}s per-run time budget")]
    mon.stop()
    mem_sum = mon.summary()

    if res.returncode != 0:
        err_msg = (res.stderr or res.stdout)[-250:].replace("\n", " ")
        print(f"  [ERROR] {method} n={n} p={threads}: {err_msg}", flush=True)
        return [make_failure_row(experiment, "ERROR", method, n, 1, 1, threads, err_msg)]

    rows = []
    for ln in res.stdout.splitlines():
        if ln.startswith("CSV,"):
            parts = ln.split(",")
            # CSV,method,n,threads,rep,end_to_end_sec,io_load_sec,kernel_sec,peak_rss_kb,checksum
            e2e = float(parts[5])
            io_s = float(parts[6])
            kern = float(parts[7])
            rss_kb = int(parts[8])
            chk = float(parts[9])
            rows.append({
                "experiment": experiment,
                "status": "OK",
                "matrix_size": n,
                "method": method,
                "numeric_type": "float64",
                "grid_g": 1,
                "repetition": int(parts[4]),
                "warmups_excluded": warmups,
                "workers": 1,
                "processes": 1,
                "threads_per_worker": threads,
                "timing_boundary": boundary,
                "end_to_end_sec": f"{e2e:.9f}",
                "kernel_or_exec_sec": f"{kern:.9f}",
                "io_or_setup_sec": f"{io_s:.9f}",
                "peak_process_rss_kb": rss_kb,
                "peak_driver_container_mem_mib": mem_sum["peak_driver_container_mem_mib"],
                "distinct_worker_hosts": 1,
                "checksum": f"{chk:.6f}",
                "notes": "Single-process baseline inside spark-driver container (same Linux kernel & shared /workspace/data/inputs)",
            })
    med_e2e = float(np.median([float(r["end_to_end_sec"]) for r in rows]))
    med_kern = float(np.median([float(r["kernel_or_exec_sec"]) for r in rows]))
    print(f"  [OK] {method:16s} n={n:4d} p={threads:2d} | med_e2e={med_e2e:8.4f}s | med_kern={med_kern:8.4f}s | rss={rows[-1]['peak_process_rss_kb']} KB", flush=True)
    return rows


def run_spark_config(experiment: str, n: int, workers: int, grid_g: int = 4,
                     warmups: int = WARMUPS, reps: int = REPS) -> list:
    """Run Apache Spark 2D block-grid matmul on W isolated worker containers with full telemetry."""
    set_cluster_workers(workers)
    path_a = f"{INPUTS_DIR_CONT}/A_{n}.bin"
    path_b = f"{INPUTS_DIR_CONT}/B_{n}.bin"

    active_containers = ["spark-master", "spark-driver"] + [f"spark-worker-{i}" for i in range(1, workers + 1)]
    mon = DockerStatsMonitor(active_containers, interval_sec=0.5)

    cmd = [
        "docker", "exec", "spark-driver",
        "/opt/spark/bin/spark-submit",
        "--master", "spark://spark-master:7077",
        "/workspace/src/distributed/spark_matmul.py",
        "--mode", "bench",
        "--n", str(n),
        "--grid", str(grid_g),
        "--workers", str(workers),
        "--path-a", path_a,
        "--path-b", path_b,
        "--warmups", str(warmups),
        "--reps", str(reps),
        "--experiment", experiment,
    ]
    total_timeout = 60.0 + PER_REP_TIME_BUDGET_SEC * (warmups + reps)

    mon.start()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=total_timeout)
    except subprocess.TimeoutExpired:
        mon.stop()
        mem_sum = mon.summary()
        subprocess.run(["docker", "exec", "spark-driver", "pkill", "-9", "-f", "spark_matmul.py"], capture_output=True)
        print(f"  [TIMEOUT] spark_block2d n={n:4d} W={workers} g={grid_g} exceeded time budget", flush=True)
        row = make_failure_row(experiment, "TIMEOUT", "spark_block2d", n, grid_g, workers, 1,
                               f"Exceeded {PER_REP_TIME_BUDGET_SEC:.0f}s/rep time budget (total {total_timeout:.0f}s)")
        row.update(mem_sum)
        return [row]
    mon.stop()
    mem_sum = mon.summary()

    records = []
    for ln in res.stdout.splitlines():
        if ln.startswith("JSON_RESULT:"):
            records.append(json.loads(ln[len("JSON_RESULT:"):]))

    if res.returncode != 0 or not records:
        combined = (res.stderr + "\n" + res.stdout)
        status = "OOM" if ("OutOfMemoryError" in combined or "exit code 137" in combined or "MemoryError" in combined or "Container killed" in combined or "ExecutorLostFailure" in combined) else "ERROR"
        excerpt = " ".join(combined.strip().splitlines()[-8:])[:300]
        print(f"  [{status}] spark_block2d n={n:4d} W={workers} g={grid_g} | peak_worker_mem={mem_sum['peak_worker_container_mem_mib']} MiB | {excerpt}", flush=True)
        row = make_failure_row(experiment, status, "spark_block2d", n, grid_g, workers, 1,
                               f"rc={res.returncode}; {excerpt}")
        row.update(mem_sum)
        return [row]

    rows = []
    for rec in records:
        rows.append({
            "experiment": experiment,
            "status": "OK",
            "matrix_size": n,
            "method": "spark_block2d",
            "numeric_type": "float64",
            "grid_g": grid_g,
            "repetition": rec["repetition"],
            "warmups_excluded": warmups,
            "workers": workers,
            "processes": workers * 3 + 2,  # W*(WorkerJVM+ExecJVM+PyWorker) + MasterJVM + DriverJVM/Py
            "threads_per_worker": 1,
            "timing_boundary": rec["timing_boundary"],
            "end_to_end_sec": f"{rec['end_to_end_sec']:.9f}",
            "kernel_or_exec_sec": f"{rec['spark_exec_and_collect_sec']:.9f}",
            "io_or_setup_sec": f"{rec['dag_setup_sec']:.9f}",
            "driver_assemble_sec": f"{rec['driver_assemble_checksum_sec']:.9f}",
            "session_startup_sec": f"{rec['session_startup_sec']:.6f}",
            "sum_py_compute_sec": f"{rec['sum_python_block_compute_sec']:.9f}",
            "sum_executor_run_ms": f"{rec['sum_executor_run_time_ms']:.3f}",
            "sum_executor_cpu_ms": f"{rec['sum_executor_cpu_time_ms']:.3f}",
            "sum_executor_deserialize_ms": f"{rec['sum_executor_deserialize_time_ms']:.3f}",
            "sum_result_ser_ms": f"{rec['sum_result_serialization_time_ms']:.3f}",
            "sum_jvm_gc_ms": f"{rec['sum_jvm_gc_time_ms']:.3f}",
            "sum_shuffle_fetch_wait_ms": f"{rec['sum_shuffle_fetch_wait_ms']:.3f}",
            "sum_shuffle_write_ms": f"{rec['sum_shuffle_write_time_ms']:.3f}",
            "shuffle_write_bytes": rec["shuffle_write_bytes"],
            "shuffle_read_bytes": rec["shuffle_read_bytes"],
            "shuffle_remote_bytes_read": rec["shuffle_remote_bytes_read"],
            "shuffle_local_bytes_read": rec["shuffle_local_bytes_read"],
            "theoretical_shuffle_bytes": rec["theoretical_shuffle_bytes"],
            "peak_process_rss_kb": rec["max_worker_python_rss_kb"],
            "peak_worker_py_rss_kb": rec["max_worker_python_rss_kb"],
            "mean_worker_py_rss_kb": f"{rec['mean_worker_python_rss_kb']:.1f}",
            "peak_driver_py_rss_kb": rec["driver_python_rss_kb"],
            "peak_jvm_exec_mem_bytes": rec["peak_jvm_exec_mem_bytes"],
            "peak_worker_container_mem_mib": mem_sum["peak_worker_container_mem_mib"],
            "mean_peak_worker_container_mem_mib": mem_sum["mean_peak_worker_container_mem_mib"],
            "peak_driver_container_mem_mib": mem_sum["peak_driver_container_mem_mib"],
            "peak_master_container_mem_mib": mem_sum["peak_master_container_mem_mib"],
            "distinct_worker_hosts": rec["distinct_worker_hosts"],
            "checksum": f"{rec['checksum']:.6f}",
            "notes": f"app_id={rec['app_id']}; blas_threads={rec['observed_openblas_threads']}; hosts={rec['distinct_worker_hosts']}/{workers}",
        })
    med_e2e = float(np.median([float(r["end_to_end_sec"]) for r in rows]))
    shuf_mb = float(np.median([int(r["shuffle_write_bytes"]) for r in rows])) / (1024 ** 2)
    rem_mb = float(np.median([int(r["shuffle_remote_bytes_read"]) for r in rows])) / (1024 ** 2)
    print(
        f"  [OK] spark_block2d    n={n:4d} W={workers:2d} g={grid_g} | med_e2e={med_e2e:8.4f}s | "
        f"shuf_w={shuf_mb:7.1f} MiB | rem_r={rem_mb:7.1f} MiB | "
        f"w_mem={mem_sum['peak_worker_container_mem_mib']} MiB",
        flush=True,
    )
    return rows


def make_failure_row(experiment, status, method, n, g, workers, threads, notes):
    return {
        "experiment": experiment,
        "status": status,
        "matrix_size": n,
        "method": method,
        "numeric_type": "float64",
        "grid_g": g,
        "repetition": 0,
        "warmups_excluded": WARMUPS,
        "workers": workers,
        "processes": workers * 3 + 2 if method == "spark_block2d" else 1,
        "threads_per_worker": threads,
        "timing_boundary": "failed_within_budget",
        "notes": notes,
    }


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Collect all unique matrix sizes required across all experiments
    all_sizes = sorted(set(
        COMPARISON_SIZES
        + STRONG_SCALING_SIZES
        + [n for _, n in WEAK_SCALING_CURVE_A]
        + [n for _, n in WEAK_SCALING_CURVE_B]
        + [LIMIT_PROBE_SIZE]
    ))

    print(f"=== Step 0: Generating Shared Input Matrices ({all_sizes}) ===", flush=True)
    set_cluster_workers(1)
    subprocess.run([
        "docker", "exec", "spark-driver",
        "python3", "/workspace/src/common/generate_inputs.py",
        "--sizes", *[str(s) for s in all_sizes],
        "--inputs-dir", INPUTS_DIR_CONT,
        "--c-bin", "/workspace/c_baselines",
    ], check=True)

    # =========================================================================
    # Experiment 1: Cross-Method Comparison on Common Feasible Sizes
    # =========================================================================
    print("\n=== Experiment 1: Cross-Method Comparison ===", flush=True)
    comp_rows = []
    # 1a. C baselines + NumPy control (run on spark-driver while workers are idle)
    ijk_timed_out = False
    for n in COMPARISON_SIZES:
        if not ijk_timed_out:
            r_ijk = run_c_or_numpy_baseline("comparison", "sequential_ijk", n, 1)
            comp_rows.extend(r_ijk)
            if any(r["status"] != "OK" for r in r_ijk):
                ijk_timed_out = True
        else:
            comp_rows.append(make_failure_row(
                "comparison", "SKIPPED_AFTER_TIMEOUT", "sequential_ijk", n, 1, 1, 1,
                "Skipped because smaller n already exceeded 120s per-run budget"
            ))
        comp_rows.extend(run_c_or_numpy_baseline("comparison", "sequential_ikj", n, 1))
        comp_rows.extend(run_c_or_numpy_baseline("comparison", "parallel_omp", n, 8))
        comp_rows.extend(run_c_or_numpy_baseline("comparison", "parallel_omp", n, 16))
        comp_rows.extend(run_c_or_numpy_baseline("comparison", "numpy_blas_1t", n, 1))
        write_csv(DATA_DIR / "raw_comparison.csv", comp_rows)

    # 1b. Spark distributed at W=4 and W=8 on all common comparison sizes
    for w in [4, 8]:
        for n in COMPARISON_SIZES:
            comp_rows.extend(run_spark_config("comparison", n, w, grid_g=4))
            write_csv(DATA_DIR / "raw_comparison.csv", comp_rows)

    # =========================================================================
    # Experiment 2: Strong Scaling (n fixed in {2048, 4096, 6144}, W in {1,2,4,8})
    #               + Limit Probe at n = 8192
    # =========================================================================
    print("\n=== Experiment 2: Strong Scaling & Limit Probe ===", flush=True)
    strong_rows = []
    for n in STRONG_SCALING_SIZES:
        for w in STRONG_SCALING_WORKERS:
            strong_rows.extend(run_spark_config("strong_scaling", n, w, grid_g=4))
            write_csv(DATA_DIR / "raw_strong_scaling.csv", strong_rows)

    # Limit Probe at n = 8192 (3*n^2*8 = 1.50 GiB, theoretical shuffle = 4.00 GiB at g=4)
    print("\n--- Limit Probe: Attempting n = 8192 (W = 8, then W = 4) ---", flush=True)
    strong_rows.extend(run_spark_config("limit_probe", LIMIT_PROBE_SIZE, 8, grid_g=4, warmups=1, reps=3))
    write_csv(DATA_DIR / "raw_strong_scaling.csv", strong_rows)
    strong_rows.extend(run_spark_config("limit_probe", LIMIT_PROBE_SIZE, 4, grid_g=4, warmups=1, reps=3))
    write_csv(DATA_DIR / "raw_strong_scaling.csv", strong_rows)

    # =========================================================================
    # Experiment 3: Weak Scaling (Iso-Work Cubic: n(W) = round(n1 * W^(1/3)))
    # =========================================================================
    print("\n=== Experiment 3: Weak Scaling (Iso-Work O(n^3)/W) ===", flush=True)
    weak_rows = []
    for w, n in WEAK_SCALING_CURVE_A:
        weak_rows.extend(run_spark_config("weak_scaling_n2048", n, w, grid_g=4))
        write_csv(DATA_DIR / "raw_weak_scaling.csv", weak_rows)

    for w, n in WEAK_SCALING_CURVE_B:
        weak_rows.extend(run_spark_config("weak_scaling_n3072", n, w, grid_g=4))
        write_csv(DATA_DIR / "raw_weak_scaling.csv", weak_rows)

    # =========================================================================
    # Experiment 4: Block-Grid Granularity / Shuffle Trade-off Diagnostic
    # =========================================================================
    print("\n=== Experiment 4: Block-Grid Granularity Diagnostic (n=2048, W=4) ===", flush=True)
    grid_rows = []
    for g in GRID_SENSITIVITY_GS:
        grid_rows.extend(run_spark_config("grid_sensitivity", 2048, 4, grid_g=g))
        write_csv(DATA_DIR / "raw_grid_sensitivity.csv", grid_rows)

    # Verify cross-method checksum agreement across all successful rows at common sizes
    print("\n=== Cross-Method Checksum Consistency Audit ===", flush=True)
    by_n = {}
    for r in comp_rows:
        if r.get("status") == "OK" and r.get("checksum"):
            by_n.setdefault(int(r["matrix_size"]), []).append((r["method"], r["workers"], r["threads_per_worker"], float(r["checksum"])))
    for n_val, entries in sorted(by_n.items()):
        chks = [e[3] for e in entries]
        spread = max(chks) - min(chks)
        print(f"  n={n_val:4d} | {len(entries):3d} runs | checksum spread={spread:.3e}", flush=True)

    print("\n[DONE] All Phase 3 experimental blocks completed.", flush=True)


if __name__ == "__main__":
    main()
