#!/usr/bin/env python3
"""
Shared Logical Input Matrix Generator (Assignment 4).

Reuses the exact deterministic 64-bit xorshift64* PRNG validated in Assignments 2 & 3:
  - Base seed: DEFAULT_SEED = 42
  - Matrix A seed: 42 + n
  - Matrix B seed: 42 + n + 1000
  - Numeric type: IEEE-754 float64 (little-endian '<f8'), row-major C-contiguous
  - Value range: uniform in [-1.0, 1.0)

Writes raw binary files (A_<n>.bin, B_<n>.bin) of exact size 8*n*n bytes so C baselines
(via fread) and Python/PySpark implementations (via np.memmap) consume bit-for-bit
identical logical input matrices. Also verifies C vs Python PRNG agreement on n=16.
"""
import argparse
import subprocess
import sys
from pathlib import Path
import numpy as np

DEFAULT_SEED = 42
MASK64 = (1 << 64) - 1


def xorshift64star_python(count: int, seed: int) -> np.ndarray:
    """Pure-Python reference implementation of Assignment 2/3 xorshift64* PRNG."""
    state = seed if seed != 0 else 1
    out = np.empty(count, dtype="<f8")
    scale = 1.0 / 9007199254740992.0  # 2^-53
    for i in range(count):
        x = state
        x ^= (x >> 12) & MASK64
        x ^= (x << 25) & MASK64
        x ^= (x >> 27) & MASK64
        state = x
        val01 = (((x * 0x2545F4914F6CDD1D) & MASK64) >> 11) * scale
        out[i] = val01 * 2.0 - 1.0
    return out


def compute_strided_checksum(C: np.ndarray) -> float:
    """Exact match to matrix_common.c:compute_checksum(C, n)."""
    n = C.shape[0]
    flat = C.reshape(-1)
    stride = 17 if n > 64 else 1
    return float(np.sum(flat[::stride], dtype=np.float64))


def verify_prng_equivalence(c_bin: Path, tmp_dir: Path) -> None:
    """Verify C xorshift64* binary output matches Python reference bit-for-bit."""
    n = 16
    pA = tmp_dir / "_verify_A_16.bin"
    pB = tmp_dir / "_verify_B_16.bin"
    subprocess.run([str(c_bin), "--generate", str(n), str(pA), str(pB)], check=True)
    c_A = np.fromfile(pA, dtype="<f8")
    c_B = np.fromfile(pB, dtype="<f8")
    py_A = xorshift64star_python(n * n, DEFAULT_SEED + n)
    py_B = xorshift64star_python(n * n, DEFAULT_SEED + n + 1000)
    assert np.array_equal(c_A, py_A), "PRNG mismatch between C and Python on A!"
    assert np.array_equal(c_B, py_B), "PRNG mismatch between C and Python on B!"
    pA.unlink(missing_ok=True)
    pB.unlink(missing_ok=True)
    print("[PASS] C and Python xorshift64* PRNG match bit-for-bit (n=16, seed=42)")


def ensure_inputs(sizes, inputs_dir: Path, c_bin: Path) -> None:
    inputs_dir.mkdir(parents=True, exist_ok=True)
    for n in sizes:
        pA = inputs_dir / f"A_{n}.bin"
        pB = inputs_dir / f"B_{n}.bin"
        expected_bytes = n * n * 8
        if pA.exists() and pB.exists() and pA.stat().st_size == expected_bytes and pB.stat().st_size == expected_bytes:
            print(f"[SKIP] n={n:4d} shared inputs already exist ({expected_bytes / (1024**2):.2f} MiB each)")
            continue
        if c_bin.exists():
            subprocess.run([str(c_bin), "--generate", str(n), str(pA), str(pB)], check=True)
        else:
            A = xorshift64star_python(n * n, DEFAULT_SEED + n)
            B = xorshift64star_python(n * n, DEFAULT_SEED + n + 1000)
            A.tofile(pA)
            B.tofile(pB)
        print(f"[OK]   n={n:4d} generated A_{n}.bin & B_{n}.bin ({expected_bytes / (1024**2):.2f} MiB each)")


def main():
    parser = argparse.ArgumentParser(description="Generate shared deterministic float64 input matrices.")
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    parser.add_argument("--inputs-dir", type=Path, default=Path("/workspace/data/inputs"))
    parser.add_argument("--c-bin", type=Path, default=Path("/workspace/c_baselines"))
    parser.add_argument("--verify-prng", action="store_true")
    args = parser.parse_args()

    args.inputs_dir.mkdir(parents=True, exist_ok=True)
    if args.verify_prng and args.c_bin.exists():
        verify_prng_equivalence(args.c_bin, args.inputs_dir)
    ensure_inputs(args.sizes, args.inputs_dir, args.c_bin)


if __name__ == "__main__":
    main()
