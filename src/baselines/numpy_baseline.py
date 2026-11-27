#!/usr/bin/env python3
"""
Single-Process Single-Thread NumPy (OpenBLAS) Control Baseline.

Purpose:
  PySpark workers execute local sub-block products via single-threaded np.matmul
  (OpenBLAS DGEMM), whereas the reused C baselines from Assignments 2 & 3 use
  unblocked GCC-compiled triple loops (ijk / ikj). Including a 1-thread NumPy
  control baseline on the exact same shared input files isolates pure Spark
  distributed framework overhead from BLAS-vs-C-loop kernel differences.
"""
import argparse
import os
import resource
import time
from pathlib import Path

# Enforce single-threaded BLAS before importing numpy
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np


def compute_strided_checksum(C: np.ndarray) -> float:
    n = C.shape[0]
    flat = C.reshape(-1)
    stride = 17 if n > 64 else 1
    return float(np.sum(flat[::stride], dtype=np.float64))


def peak_rss_kb() -> int:
    # On Linux, ru_maxrss is in kilobytes
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--path-a", type=Path, required=True)
    parser.add_argument("--path-b", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--check-out", type=Path, default=None)
    args = parser.parse_args()

    n = args.n

    if args.check_out is not None:
        A = np.fromfile(args.path_a, dtype="<f8").reshape((n, n))
        B = np.fromfile(args.path_b, dtype="<f8").reshape((n, n))
        C = np.matmul(A, B)
        C.astype("<f8", copy=False).tofile(args.check_out)
        return

    # Untimed warm-ups
    for _ in range(args.warmups):
        A = np.fromfile(args.path_a, dtype="<f8").reshape((n, n))
        B = np.fromfile(args.path_b, dtype="<f8").reshape((n, n))
        C = np.matmul(A, B)
        _ = compute_strided_checksum(C)
        del A, B, C

    # Timed repetitions
    for r in range(1, args.reps + 1):
        t_e2e_start = time.perf_counter()

        t_io_start = time.perf_counter()
        A = np.fromfile(args.path_a, dtype="<f8").reshape((n, n))
        B = np.fromfile(args.path_b, dtype="<f8").reshape((n, n))
        t_io_end = time.perf_counter()

        t_kern_start = time.perf_counter()
        C = np.matmul(A, B)
        t_kern_end = time.perf_counter()

        chk = compute_strided_checksum(C)
        t_e2e_end = time.perf_counter()

        rss = peak_rss_kb()
        del A, B, C

        print(
            f"CSV,numpy_blas_1t,{n},1,{r},"
            f"{t_e2e_end - t_e2e_start:.9f},"
            f"{t_io_end - t_io_start:.9f},"
            f"{t_kern_end - t_kern_start:.9f},"
            f"{rss},{chk:.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
