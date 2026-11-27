#!/usr/bin/env python3
"""
Phase 2 — Blocking Pre-Benchmark Correctness Verification Suite (Assignment 4).

Validates ALL implementations against a trusted NumPy float64 reference:
  - sequential_ijk (reused Assignment 1/2 basic triple-loop baseline)
  - sequential_ikj (reused Assignment 3 sequential baseline)
  - parallel_omp   (reused Assignment 3 OpenMP parallel baseline, p=4)
  - numpy_blas_1t  (1-thread OpenBLAS control baseline)
  - spark_block2d  (distributed Apache Spark 2D block-grid, W in {1, 2, 4}, g=4)

Test cases across n in {16, 64, 67, 128} (including prime n=67 for edge-tile slicing):
  Identity (A*I, I*A), Zero (A*0, 0*A), Random (A*B via verified xorshift64* PRNG).
Tolerances: atol = 1e-9, rtol = 1e-9.
"""
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import requests

PROJECT_DIR = Path(__file__).resolve().parent.parent
COMPOSE_FILE = PROJECT_DIR / "docker" / "docker-compose.yml"
RESULTS_DIR = PROJECT_DIR / "results"
CHECK_DIR_HOST = PROJECT_DIR / "data" / "inputs" / "_correctness_tmp"
CHECK_DIR_CONT = "/workspace/data/inputs/_correctness_tmp"

ATOL = 1e-9
RTOL = 1e-9
TEST_SIZES = [16, 64, 67, 128]


def docker_exec(cmd_list, timeout=240):
    full = ["docker", "exec", "spark-driver"] + cmd_list
    res = subprocess.run(full, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={res.returncode}): {' '.join(cmd_list)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout


def set_workers(w: int):
    """Ensure exactly W worker containers are alive on Spark Master."""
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


def compare_matrices(ref: np.ndarray, test: np.ndarray, label: str, log_lines: list) -> bool:
    assert ref.shape == test.shape
    abs_err = np.abs(test - ref)
    max_abs = float(np.max(abs_err))
    max_rel = float(np.max(abs_err / np.maximum(1.0, np.abs(ref))))
    ok = bool(np.allclose(test, ref, rtol=RTOL, atol=ATOL) and not np.isnan(test).any())
    status = "PASS" if ok else "FAIL"
    line = (
        f"[{status}] {label:<54s} | n={ref.shape[0]:3d} | "
        f"max_abs_err={max_abs:.3e} | max_rel_err={max_rel:.3e} "
        f"(atol={ATOL:.1e}, rtol={RTOL:.1e})"
    )
    print(line)
    log_lines.append(line)
    return ok


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR_HOST.mkdir(parents=True, exist_ok=True)

    log_lines = [
        "=== Assignment 4 — Pre-Benchmark Correctness Verification Suite ===",
        f"Tolerances: atol={ATOL:.1e}, rtol={RTOL:.1e} (IEEE-754 float64, u=1.11e-16)",
        f"Test sizes: {TEST_SIZES} (includes prime n=67 for uneven edge-block validation)",
        "",
    ]

    all_passed = True
    total_tests = 0
    passed_tests = 0

    # Ensure master + driver + 4 workers are running and compile C baselines inside container
    set_workers(4)
    docker_exec([
        "gcc", "-O3", "-march=native", "-fopenmp", "-std=c11", "-Wall", "-Wextra",
        "/workspace/src/baselines/c_baselines.c",
        "/workspace/src/common/matrix_common.c",
        "-o", "/workspace/c_baselines", "-lm",
    ])
    print("[OK] Compiled /workspace/c_baselines inside spark-driver container")

    # 1. Verify C vs Python xorshift64* PRNG equivalence
    out = docker_exec([
        "python3", "/workspace/src/common/generate_inputs.py",
        "--sizes", "16",
        "--inputs-dir", CHECK_DIR_CONT,
        "--c-bin", "/workspace/c_baselines",
        "--verify-prng",
    ])
    for ln in out.strip().splitlines():
        print(ln)
        log_lines.append(ln)

    # 2. Generate test matrices (A, B, I, Z) for all test sizes and test C + NumPy baselines
    for n in TEST_SIZES:
        pA_host = CHECK_DIR_HOST / f"A_{n}.bin"
        pB_host = CHECK_DIR_HOST / f"B_{n}.bin"
        pI_host = CHECK_DIR_HOST / f"I_{n}.bin"
        pZ_host = CHECK_DIR_HOST / f"Z_{n}.bin"

        docker_exec([
            "/workspace/c_baselines", "--generate", str(n),
            f"{CHECK_DIR_CONT}/A_{n}.bin", f"{CHECK_DIR_CONT}/B_{n}.bin",
        ])
        A = np.fromfile(pA_host, dtype="<f8").reshape((n, n))
        B = np.fromfile(pB_host, dtype="<f8").reshape((n, n))
        I = np.eye(n, dtype="<f8")
        Z = np.zeros((n, n), dtype="<f8")
        I.tofile(pI_host)
        Z.tofile(pZ_host)

        ref_AB = np.matmul(A, B)
        cases = [
            ("Identity A*I", f"{CHECK_DIR_CONT}/A_{n}.bin", f"{CHECK_DIR_CONT}/I_{n}.bin", A),
            ("Identity I*A", f"{CHECK_DIR_CONT}/I_{n}.bin", f"{CHECK_DIR_CONT}/A_{n}.bin", A),
            ("Zero A*0",     f"{CHECK_DIR_CONT}/A_{n}.bin", f"{CHECK_DIR_CONT}/Z_{n}.bin", Z),
            ("Zero 0*A",     f"{CHECK_DIR_CONT}/Z_{n}.bin", f"{CHECK_DIR_CONT}/A_{n}.bin", Z),
            ("Random A*B",   f"{CHECK_DIR_CONT}/A_{n}.bin", f"{CHECK_DIR_CONT}/B_{n}.bin", ref_AB),
        ]

        for method, thr in [("sequential_ijk", 1), ("sequential_ikj", 1), ("parallel_omp", 4)]:
            for cname, pl, pr, ref_mat in cases:
                out_cont = f"{CHECK_DIR_CONT}/out_{method}_{n}.bin"
                out_host = CHECK_DIR_HOST / f"out_{method}_{n}.bin"
                docker_exec([
                    "/workspace/c_baselines", "--check-file",
                    method, str(n), str(thr), pl, pr, out_cont,
                ])
                C_test = np.fromfile(out_host, dtype="<f8").reshape((n, n))
                total_tests += 1
                ok = compare_matrices(ref_mat, C_test, f"{method} (p={thr}) | {cname}", log_lines)
                all_passed &= ok
                passed_tests += int(ok)

        for cname, pl, pr, ref_mat in [cases[0], cases[2], cases[4]]:
            out_cont = f"{CHECK_DIR_CONT}/out_numpy_{n}.bin"
            out_host = CHECK_DIR_HOST / f"out_numpy_{n}.bin"
            docker_exec([
                "python3", "/workspace/src/baselines/numpy_baseline.py",
                "--n", str(n), "--path-a", pl, "--path-b", pr, "--check-out", out_cont,
            ])
            C_test = np.fromfile(out_host, dtype="<f8").reshape((n, n))
            total_tests += 1
            ok = compare_matrices(ref_mat, C_test, f"numpy_blas_1t | {cname}", log_lines)
            all_passed &= ok
            passed_tests += int(ok)

    # 3. Validate Apache Spark distributed spark_block2d across W in {1, 2, 4} (one SparkContext per W)
    for w_test in [1, 2, 4]:
        set_workers(w_test)
        spark_out = docker_exec([
            "/opt/spark/bin/spark-submit",
            "--master", "spark://spark-master:7077",
            "/workspace/src/distributed/spark_matmul.py",
            "--mode", "check-suite",
            "--sizes", *[str(s) for s in TEST_SIZES],
            "--check-dir", CHECK_DIR_CONT,
            "--grid", "4",
            "--workers", str(w_test),
            "--experiment", f"correctness_W{w_test}",
            "--atol", str(ATOL),
            "--rtol", str(RTOL),
        ], timeout=300)
        for ln in spark_out.splitlines():
            if ln.startswith("JSON_CHECK:"):
                rec = json.loads(ln[len("JSON_CHECK:"):])
                total_tests += 1
                ok = bool(rec["passed"])
                all_passed &= ok
                passed_tests += int(ok)
                status = "PASS" if ok else "FAIL"
                label = f"spark_block2d (W={w_test}, g=4) | {rec['case']}"
                line = (
                    f"[{status}] {label:<54s} | n={rec['n']:3d} | "
                    f"max_abs_err={rec['max_abs_err']:.3e} | max_rel_err={rec['max_rel_err']:.3e} "
                    f"| hosts={rec['distinct_worker_hosts']}/{w_test} | blas_thr={rec['observed_openblas_threads']}"
                )
                print(line)
                log_lines.append(line)

    # Clean up temporary correctness binaries
    for f in CHECK_DIR_HOST.glob("*"):
        f.unlink(missing_ok=True)
    CHECK_DIR_HOST.rmdir()

    summary_line = f"\nSUMMARY: {passed_tests}/{total_tests} correctness checks {'PASSED' if all_passed else 'FAILED'}."
    print(summary_line)
    log_lines.append(summary_line)

    log_path = RESULTS_DIR / "correctness_log.txt"
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved correctness log to {log_path}")

    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
