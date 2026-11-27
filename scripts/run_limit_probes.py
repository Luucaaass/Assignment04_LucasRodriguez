#!/usr/bin/env python3
"""
Supplemental Limit Probes (Assignment 4 — Phase 3 Extension).

Because n = 8192 succeeded cleanly on W = 8 (28.43 s) and W = 4 (40.54 s),
we probe two true budget boundaries under our declared 120 s/rep time budget
and 2,560 MiB/worker hard container memory cap:
  1. n = 8192 on W = 1 (tests single-worker memory/time wall vs multi-worker feasibility)
  2. n = 10240 on W = 8 (3*n^2*8 = 2.34 GiB, theoretical shuffle = 6.25 GiB at g=4)

Appends authentic raw rows to data/raw_strong_scaling.csv without modifying any
prior measurement.
"""
import csv
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_benchmarks as rb


def main():
    raw_path = rb.DATA_DIR / "raw_strong_scaling.csv"
    existing = []
    if raw_path.exists():
        with open(raw_path, "r", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
    existing = [
        r for r in existing
        if not (r.get("experiment") == "limit_probe" and (
            (int(r["matrix_size"]) == 8192 and int(r["workers"]) == 1)
            or int(r["matrix_size"]) == 10240
        ))
    ]

    rb.set_cluster_workers(1)
    subprocess.run([
        "docker", "exec", "spark-driver",
        "python3", "/workspace/src/common/generate_inputs.py",
        "--sizes", "8192", "10240",
        "--inputs-dir", rb.INPUTS_DIR_CONT,
        "--c-bin", "/workspace/c_baselines",
    ], check=True)

    print("\n--- Supplemental Limit Probe 1: n = 8192 on W = 1 ---", flush=True)
    p1_rows = rb.run_spark_config("limit_probe", 8192, 1, grid_g=4, warmups=0, reps=1)
    for r in p1_rows:
        if r.get("status") == "OK" and float(r["end_to_end_sec"]) > rb.PER_REP_TIME_BUDGET_SEC:
            r["notes"] = f"Completed in {float(r['end_to_end_sec']):.2f}s (> 120s budget); " + r.get("notes", "")
            r["status"] = "EXCEEDED_TIME_BUDGET"
    existing.extend(p1_rows)
    rb.write_csv(raw_path, existing)

    print("\n--- Supplemental Limit Probe 2: n = 10240 on W = 8 ---", flush=True)
    p2_rows = rb.run_spark_config("limit_probe", 10240, 8, grid_g=4, warmups=1, reps=3)
    existing.extend(p2_rows)
    rb.write_csv(raw_path, existing)

    print("[DONE] Supplemental limit probes completed.", flush=True)


if __name__ == "__main__":
    main()
