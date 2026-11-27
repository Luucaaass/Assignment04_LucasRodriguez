#!/usr/bin/env python3
"""
Phase 5 — Reproducibility Materials Packager (Assignment 4).

Builds Assignment04_Rodriguez_Materials.zip containing all source code, Docker
configuration, scripts, raw CSV datasets, environment & correctness logs,
summary tables, high-resolution figures, LaTeX sources, compiled PDF report,
and README.md — excluding generated large binary input matrices (*.bin),
raw Spark event logs, temporary LaTeX build artifacts, and caches.
"""
import zipfile
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
ZIP_PATH = PROJECT_DIR / "Assignment04_Rodriguez_Materials.zip"

INCLUDE_FILES = [
    "README.md",
    "Makefile",
    ".gitignore",
    "docker/Dockerfile",
    "docker/docker-compose.yml",
    "src/common/matrix_common.h",
    "src/common/matrix_common.c",
    "src/common/generate_inputs.py",
    "src/baselines/c_baselines.c",
    "src/baselines/numpy_baseline.py",
    "src/distributed/spark_matmul.py",
    "scripts/cpu_topology.c",
    "scripts/collect_environment.py",
    "scripts/run_correctness.py",
    "scripts/run_benchmarks.py",
    "scripts/run_limit_probes.py",
    "scripts/analyze_and_plot.py",
    "scripts/package_materials.py",
    "data/raw_comparison.csv",
    "data/raw_strong_scaling.csv",
    "data/raw_weak_scaling.csv",
    "data/raw_grid_sensitivity.csv",
    "results/environment.txt",
    "results/environment.json",
    "results/correctness_log.txt",
    "results/benchmark_console.log",
    "results/summary_comparison.csv",
    "results/summary_strong_scaling.csv",
    "results/summary_weak_scaling.csv",
    "results/summary_grid_sensitivity.csv",
    "report/report.tex",
    "report/references.bib",
    "report/Assignment04_Rodriguez_Report.pdf",
]


def main():
    files_to_pack = []
    missing = []
    for rel in INCLUDE_FILES:
        p = PROJECT_DIR / rel
        if p.exists():
            files_to_pack.append((p, rel))
        else:
            missing.append(rel)

    fig_dir = PROJECT_DIR / "results" / "figures"
    if fig_dir.exists():
        for fp in sorted(fig_dir.iterdir()):
            if fp.suffix.lower() in (".png", ".pdf"):
                files_to_pack.append((fp, f"results/figures/{fp.name}"))

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for abs_path, arc_name in files_to_pack:
            zf.write(abs_path, arcname=f"Assignment04_Rodriguez_Materials/{arc_name}")

    size_mb = ZIP_PATH.stat().st_size / (1024 ** 2)
    print(f"[OK] Packed {len(files_to_pack)} files into {ZIP_PATH} ({size_mb:.2f} MiB)")
    if missing:
        print(f"[WARN] Missing expected files: {missing}")


if __name__ == "__main__":
    main()
