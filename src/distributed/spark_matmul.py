#!/usr/bin/env python3
"""
Distributed Dense Matrix Multiplication (C = A * B, float64) in Apache Spark (PySpark).

Architecture — 2D Block-Grid Partitioning (g x g tiles):
  1. Partitioning & Placement:
     Input n x n matrices A and B stored as shared raw binary float64 files
     (/workspace/data/inputs/A_<n>.bin, B_<n>.bin) are partitioned logically into a
     g x g grid of tiles using exact balanced boundaries bounds = [round(i*n/g)].
     Each map task opens its source file via read-only mmap and extracts ONLY its
     assigned tile A_{I,K} or B_{K,J} (zero full-matrix replication at load time).
  2. Shuffle & Data Movement:
     - Each tile A_{I,K} is emitted to all g target output column blocks (I, J), J=0..g-1.
     - Each tile B_{K,J} is emitted to all g target output row blocks (I, J), I=0..g-1.
     - union() + groupByKey(numPartitions=g*g) shuffles tiles across worker containers
       so that all 2g input tiles needed for output block C_{I,J} co-locate on one executor.
     - Theoretical uncompressed shuffle payload = 2 * g * 8 * n^2 bytes.
  3. Local Computation:
     Each executor computes C_{I,J} = sum_{K=0}^{g-1} A_{I,K} @ B_{K,J} using
     single-threaded IEEE-754 float64 np.matmul (OMP/OPENBLAS/MKL_NUM_THREADS=1).
  4. Result Collection & Verification:
     Output tiles C_{I,J} are collected to the driver, reassembled into C (n x n),
     and verified via the identical strided checksum used by C baselines.

Telemetry:
  Queries Spark's live Driver REST API (/api/v1/applications/{app_id}/stages and /executors)
  for each individual measured repetition to extract exact task execution time, CPU time,
  JVM GC time, deserialization/serialization time, shuffle write/read bytes (local vs remote),
  shuffle fetch wait time, and peak JVM execution memory — NEVER inventing metrics and NEVER
  presenting overlapping stage/task timings as additive components of wall-clock time.
"""
import argparse
import json
import os
import resource
import socket
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np
import requests
from pyspark import SparkConf, SparkContext


def grid_bounds(n: int, g: int):
    """Balanced tile boundaries covering [0, n) with g intervals (works for any n >= g)."""
    return [int(round(i * n / g)) for i in range(g + 1)]


def compute_strided_checksum(C: np.ndarray) -> float:
    n = C.shape[0]
    flat = C.reshape(-1)
    stride = 17 if n > 64 else 1
    return float(np.sum(flat[::stride], dtype=np.float64))


def create_spark_context(app_name: str, master: str, workers: int,
                         executor_mem: str, driver_mem: str, event_log_dir: Path) -> SparkContext:
    event_log_dir.mkdir(parents=True, exist_ok=True)
    conf = (
        SparkConf()
        .setAppName(app_name)
        .setMaster(master)
        .set("spark.cores.max", str(workers))
        .set("spark.executor.cores", "1")
        .set("spark.executor.memory", executor_mem)
        .set("spark.driver.memory", driver_mem)
        .set("spark.driver.maxResultSize", "2g")
        .set("spark.driver.host", socket.gethostname())
        .set("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .set("spark.python.worker.reuse", "true")
        .set("spark.eventLog.enabled", "true")
        .set("spark.eventLog.dir", f"file://{event_log_dir}")
        .set("spark.ui.enabled", "true")
        .set("spark.ui.port", "4040")
        .set("spark.executorEnv.OMP_NUM_THREADS", "1")
        .set("spark.executorEnv.OPENBLAS_NUM_THREADS", "1")
        .set("spark.executorEnv.MKL_NUM_THREADS", "1")
        .set("spark.executorEnv.NUMEXPR_NUM_THREADS", "1")
        .set("spark.executorEnv.VECLIB_MAXIMUM_THREADS", "1")
        .set("spark.network.timeout", "300s")
        .set("spark.executor.heartbeatInterval", "20s")
    )
    sc = SparkContext(conf=conf)
    sc.setLogLevel("WARN")
    return sc


def wait_for_executors(sc: SparkContext, expected_workers: int, timeout_sec: float = 60.0) -> int:
    """Wait until all W standalone executors have registered with the driver."""
    ui_url = sc.uiWebUrl
    app_id = sc.applicationId
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_sec:
        try:
            r = requests.get(f"{ui_url}/api/v1/applications/{app_id}/executors", timeout=5)
            if r.status_code == 200:
                execs = [e for e in r.json() if e.get("id") != "driver" and e.get("isActive", True)]
                if len(execs) >= expected_workers:
                    return len(execs)
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for {expected_workers} executors on {ui_url}")


def get_completed_stage_ids(ui_url: str, app_id: str) -> set:
    try:
        r = requests.get(f"{ui_url}/api/v1/applications/{app_id}/stages?status=complete", timeout=5)
        if r.status_code == 200:
            return {s["stageId"] for s in r.json()}
    except Exception:
        pass
    return set()


def fetch_run_spark_metrics(ui_url: str, app_id: str, new_stage_ids: set) -> dict:
    """Collect exact Spark stage/task metrics for the stages belonging to one timed run."""
    agg = {
        "spark_stages": 0,
        "spark_tasks": 0,
        "sum_executor_run_time_ms": 0.0,
        "sum_executor_cpu_time_ms": 0.0,
        "sum_executor_deserialize_time_ms": 0.0,
        "sum_result_serialization_time_ms": 0.0,
        "sum_jvm_gc_time_ms": 0.0,
        "sum_shuffle_fetch_wait_ms": 0.0,
        "sum_shuffle_write_time_ms": 0.0,
        "shuffle_write_bytes": 0,
        "shuffle_read_bytes": 0,
        "shuffle_remote_bytes_read": 0,
        "shuffle_local_bytes_read": 0,
        "peak_jvm_exec_mem_bytes": 0,
        "stage_details": [],
    }
    try:
        r = requests.get(f"{ui_url}/api/v1/applications/{app_id}/stages?status=complete", timeout=10)
        if r.status_code != 200:
            return agg
        stages = [s for s in r.json() if s["stageId"] in new_stage_ids]
        stages.sort(key=lambda s: s["stageId"])
        agg["spark_stages"] = len(stages)

        for s in stages:
            sid = s["stageId"]
            attempt = s.get("attemptId", 0)
            agg["spark_tasks"] += int(s.get("numCompleteTasks", 0))
            agg["sum_executor_run_time_ms"] += float(s.get("executorRunTime", 0))
            # Spark reports executorCpuTime in nanoseconds
            agg["sum_executor_cpu_time_ms"] += float(s.get("executorCpuTime", 0)) / 1e6
            agg["sum_executor_deserialize_time_ms"] += float(s.get("executorDeserializeTime", 0))
            agg["sum_result_serialization_time_ms"] += float(s.get("resultSerializationTime", 0))
            agg["sum_jvm_gc_time_ms"] += float(s.get("jvmGcTime", 0))
            agg["shuffle_write_bytes"] += int(s.get("shuffleWriteBytes", 0))
            agg["shuffle_read_bytes"] += int(s.get("shuffleReadBytes", 0))
            agg["shuffle_remote_bytes_read"] += int(s.get("shuffleRemoteBytesRead", 0))
            agg["shuffle_local_bytes_read"] += int(s.get("shuffleLocalBytesRead", 0))
            agg["peak_jvm_exec_mem_bytes"] = max(
                agg["peak_jvm_exec_mem_bytes"],
                int(s.get("peakExecutionMemory", 0)),
            )

            # Query task-level detail for exact shuffleFetchWaitTime and shuffleWriteTime
            sr = requests.get(
                f"{ui_url}/api/v1/applications/{app_id}/stages/{sid}/{attempt}",
                timeout=10,
            )
            stage_fetch_wait_ms = 0.0
            stage_write_ms = 0.0
            if sr.status_code == 200:
                sdata = sr.json()
                tasks_map = sdata.get("tasks", {})
                for t in tasks_map.values():
                    tm = t.get("taskMetrics", {})
                    srm = tm.get("shuffleReadMetrics", {})
                    swm = tm.get("shuffleWriteMetrics", {})
                    stage_fetch_wait_ms += float(srm.get("fetchWaitTime", 0))
                    # shuffleWriteMetrics.writeTime is in nanoseconds in Spark REST API
                    stage_write_ms += float(swm.get("writeTime", 0)) / 1e6
                    agg["peak_jvm_exec_mem_bytes"] = max(
                        agg["peak_jvm_exec_mem_bytes"],
                        int(tm.get("peakExecutionMemory", 0)),
                    )
            agg["sum_shuffle_fetch_wait_ms"] += stage_fetch_wait_ms
            agg["sum_shuffle_write_time_ms"] += stage_write_ms

            agg["stage_details"].append({
                "stageId": sid,
                "name": s.get("name", ""),
                "numTasks": s.get("numCompleteTasks", 0),
                "executorRunTime_ms": s.get("executorRunTime", 0),
                "shuffleWriteBytes": s.get("shuffleWriteBytes", 0),
                "shuffleReadBytes": s.get("shuffleReadBytes", 0),
                "shuffleRemoteBytesRead": s.get("shuffleRemoteBytesRead", 0),
                "shuffleFetchWait_ms": round(stage_fetch_wait_ms, 3),
                "shuffleWriteTime_ms": round(stage_write_ms, 3),
            })
    except Exception as exc:
        agg["metrics_error"] = str(exc)
    return agg


def distributed_block_matmul(sc: SparkContext, path_a: str, path_b: str, n: int, g: int):
    """
    Execute 2D block-grid matrix multiplication C = A * B on Apache Spark.
    Returns (C_matrix, timing_breakdown_dict, worker_telemetry_dict).
    """
    t_e2e_start = time.perf_counter()

    # Phase A: Driver DAG setup (building block index coordinates & RDD lineage)
    t_setup_start = time.perf_counter()
    bounds = grid_bounds(n, g)
    coords = [(i, j) for i in range(g) for j in range(g)]
    num_tiles = g * g

    def load_and_replicate_A(coord):
        I, K = coord
        r0, r1 = bounds[I], bounds[I + 1]
        k0, k1 = bounds[K], bounds[K + 1]
        mm = np.memmap(path_a, dtype="<f8", mode="r", shape=(n, n))
        block = np.array(mm[r0:r1, k0:k1], dtype="<f8", copy=True)
        del mm
        return [((I, J), ("A", K, block)) for J in range(g)]

    def load_and_replicate_B(coord):
        K, J = coord
        k0, k1 = bounds[K], bounds[K + 1]
        c0, c1 = bounds[J], bounds[J + 1]
        mm = np.memmap(path_b, dtype="<f8", mode="r", shape=(n, n))
        block = np.array(mm[k0:k1, c0:c1], dtype="<f8", copy=True)
        del mm
        return [((I, J), ("B", K, block)) for I in range(g)]

    def multiply_output_block(item):
        (I, J), values = item
        t_local_start = time.perf_counter()
        blocks_A = {}
        blocks_B = {}
        for tag, K, blk in values:
            if tag == "A":
                blocks_A[K] = blk
            else:
                blocks_B[K] = blk
        r_sz = bounds[I + 1] - bounds[I]
        c_sz = bounds[J + 1] - bounds[J]
        acc = np.zeros((r_sz, c_sz), dtype="<f8")
        for K in range(g):
            acc += np.matmul(blocks_A[K], blocks_B[K])
        t_local_compute = time.perf_counter() - t_local_start
        py_rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        host = socket.gethostname()
        omp_thr = os.environ.get("OPENBLAS_NUM_THREADS", "unset")
        return (I, J, acc, t_local_compute, py_rss_kb, host, omp_thr)

    # Deterministic bijective partitioner: (I, J) -> I * g + J guarantees
    # exactly 1 output block per partition (eliminates hash-collision skew).
    def block_partitioner(key):
        return key[0] * g + key[1]

    rdd_A = sc.parallelize(coords, numSlices=num_tiles).flatMap(load_and_replicate_A)
    rdd_B = sc.parallelize(coords, numSlices=num_tiles).flatMap(load_and_replicate_B)
    rdd_C = (
        rdd_A.union(rdd_B)
        .groupByKey(numPartitions=num_tiles, partitionFunc=block_partitioner)
        .map(multiply_output_block)
    )
    t_setup_end = time.perf_counter()

    # Phase B + C: Distributed execution (load + shuffle + block multiply) & collection to driver
    # Note: Spark lazy evaluation executes DAG stages upon collect(), so collect_and_exec
    # overlaps worker execution with final result transfer; we also measure assembly & checksum.
    t_exec_collect_start = time.perf_counter()
    results = rdd_C.collect()
    t_exec_collect_end = time.perf_counter()

    # Phase D: Driver-side reassembly & checksum verification
    t_assemble_start = time.perf_counter()
    C = np.empty((n, n), dtype="<f8")
    worker_hosts = set()
    worker_rss_max_kb = {}
    sum_py_compute_sec = 0.0
    observed_blas_threads = set()
    for I, J, blk, t_comp, py_rss, host, blas_thr in results:
        r0, r1 = bounds[I], bounds[I + 1]
        c0, c1 = bounds[J], bounds[J + 1]
        C[r0:r1, c0:c1] = blk
        worker_hosts.add(host)
        worker_rss_max_kb[host] = max(worker_rss_max_kb.get(host, 0), py_rss)
        sum_py_compute_sec += t_comp
        observed_blas_threads.add(blas_thr)
    chk = compute_strided_checksum(C)
    t_assemble_end = time.perf_counter()

    t_e2e_end = time.perf_counter()

    driver_py_rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    timing = {
        "end_to_end_sec": t_e2e_end - t_e2e_start,
        "dag_setup_sec": t_setup_end - t_setup_start,
        "spark_exec_and_collect_sec": t_exec_collect_end - t_exec_collect_start,
        "driver_assemble_checksum_sec": t_assemble_end - t_assemble_start,
        "sum_python_block_compute_sec": sum_py_compute_sec,
        "checksum": chk,
    }
    worker_info = {
        "distinct_worker_hosts": len(worker_hosts),
        "worker_hosts": sorted(worker_hosts),
        "max_worker_python_rss_kb": max(worker_rss_max_kb.values()) if worker_rss_max_kb else 0,
        "mean_worker_python_rss_kb": float(np.mean(list(worker_rss_max_kb.values()))) if worker_rss_max_kb else 0.0,
        "driver_python_rss_kb": driver_py_rss_kb,
        "observed_openblas_threads": sorted(observed_blas_threads),
    }
    return C, timing, worker_info


def main():
    parser = argparse.ArgumentParser(description="Apache Spark 2D Block Matrix Multiplication")
    parser.add_argument("--mode", choices=["check", "check-suite", "bench"], required=True)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--sizes", type=int, nargs="+", default=[16, 64, 67, 128])
    parser.add_argument("--check-dir", type=Path, default=Path("/workspace/data/inputs/_correctness_tmp"))
    parser.add_argument("--grid", type=int, default=4)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--master", type=str, default="spark://spark-master:7077")
    parser.add_argument("--path-a", type=str, default="")
    parser.add_argument("--path-b", type=str, default="")
    parser.add_argument("--check-out", type=str, default=None)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--executor-mem", type=str, default="1536m")
    parser.add_argument("--driver-mem", type=str, default="3g")
    parser.add_argument("--event-log-dir", type=Path, default=Path("/workspace/data/spark_events"))
    parser.add_argument("--experiment", type=str, default="bench")
    parser.add_argument("--atol", type=float, default=1e-9)
    parser.add_argument("--rtol", type=float, default=1e-9)
    args = parser.parse_args()

    t_session_start = time.perf_counter()
    app_name = f"Assignment04_{args.experiment}_n{args.n}_W{args.workers}_g{args.grid}"
    sc = create_spark_context(
        app_name=app_name,
        master=args.master,
        workers=args.workers,
        executor_mem=args.executor_mem,
        driver_mem=args.driver_mem,
        event_log_dir=args.event_log_dir,
    )
    try:
        active_execs = wait_for_executors(sc, args.workers, timeout_sec=60.0)
        session_startup_sec = time.perf_counter() - t_session_start
        ui_url = sc.uiWebUrl
        app_id = sc.applicationId

        if args.mode == "check-suite":
            results_list = []
            all_ok = True
            for n in args.sizes:
                pA = str(args.check_dir / f"A_{n}.bin")
                pB = str(args.check_dir / f"B_{n}.bin")
                pI = str(args.check_dir / f"I_{n}.bin")
                pZ = str(args.check_dir / f"Z_{n}.bin")
                A = np.fromfile(pA, dtype="<f8").reshape((n, n))
                B = np.fromfile(pB, dtype="<f8").reshape((n, n))
                Z = np.zeros((n, n), dtype="<f8")
                ref_AB = np.matmul(A, B)
                cases = [
                    ("Identity A*I", pA, pI, A),
                    ("Identity I*A", pI, pA, A),
                    ("Zero A*0",     pA, pZ, Z),
                    ("Zero 0*A",     pZ, pA, Z),
                    ("Random A*B",   pA, pB, ref_AB),
                ]
                for cname, pl, pr, ref_mat in cases:
                    C_test, timing, winfo = distributed_block_matmul(sc, pl, pr, n, args.grid)
                    abs_err = np.abs(C_test - ref_mat)
                    max_abs = float(np.max(abs_err))
                    max_rel = float(np.max(abs_err / np.maximum(1.0, np.abs(ref_mat))))
                    ok = bool(np.allclose(C_test, ref_mat, rtol=args.rtol, atol=args.atol) and not np.isnan(C_test).any())
                    threads_ok = (winfo["observed_openblas_threads"] == ["1"])
                    ok = ok and threads_ok
                    all_ok &= ok
                    rec = {
                        "n": n,
                        "workers": args.workers,
                        "grid": args.grid,
                        "case": cname,
                        "passed": ok,
                        "max_abs_err": max_abs,
                        "max_rel_err": max_rel,
                        "active_executors": active_execs,
                        "distinct_worker_hosts": winfo["distinct_worker_hosts"],
                        "observed_openblas_threads": winfo["observed_openblas_threads"],
                    }
                    results_list.append(rec)
                    print("JSON_CHECK:" + json.dumps(rec), flush=True)
            if not all_ok:
                sys.exit(1)
            return

        if args.mode == "check":
            C, timing, winfo = distributed_block_matmul(sc, args.path_a, args.path_b, args.n, args.grid)
            if args.check_out:
                C.astype("<f8", copy=False).tofile(args.check_out)
            print(json.dumps({
                "status": "OK",
                "active_executors": active_execs,
                "session_startup_sec": session_startup_sec,
                "distinct_worker_hosts": winfo["distinct_worker_hosts"],
                "observed_openblas_threads": winfo["observed_openblas_threads"],
                "end_to_end_sec": timing["end_to_end_sec"],
                "checksum": timing["checksum"],
            }), flush=True)
            return

        # Untimed warm-ups (JVM JIT, Python worker daemon startup, page cache)
        for w in range(args.warmups):
            sc.setJobGroup(f"warmup_{w+1}", f"warmup_{w+1}")
            C, _, _ = distributed_block_matmul(sc, args.path_a, args.path_b, args.n, args.grid)
            del C

        # Measured repetitions
        for r in range(1, args.reps + 1):
            before_stages = get_completed_stage_ids(ui_url, app_id)
            sc.setJobGroup(f"rep_{r}", f"rep_{r}")
            C, timing, winfo = distributed_block_matmul(sc, args.path_a, args.path_b, args.n, args.grid)
            del C
            # Poll briefly until Spark listener bus registers completed stages
            new_stages = set()
            for _ in range(10):
                time.sleep(0.2)
                after_stages = get_completed_stage_ids(ui_url, app_id)
                new_stages = after_stages - before_stages
                if len(new_stages) >= 3:
                    break
            spark_metrics = fetch_run_spark_metrics(ui_url, app_id, new_stages)

            record = {
                "status": "OK",
                "experiment": args.experiment,
                "method": "spark_block2d",
                "matrix_size": args.n,
                "grid_g": args.grid,
                "numeric_type": "float64",
                "repetition": r,
                "warmups_excluded": args.warmups,
                "workers": args.workers,
                "active_executors": active_execs,
                "processes_per_worker": 3,  # Worker JVM + Executor JVM + Python worker daemon
                "threads_per_worker": 1,
                "timing_boundary": "end_to_end_with_collect",
                "session_startup_sec": session_startup_sec,
                "theoretical_shuffle_bytes": 2 * args.grid * 8 * args.n * args.n,
                "app_id": app_id,
                **timing,
                **winfo,
                **spark_metrics,
            }
            print("JSON_RESULT:" + json.dumps(record), flush=True)
    finally:
        sc.stop()


if __name__ == "__main__":
    main()
