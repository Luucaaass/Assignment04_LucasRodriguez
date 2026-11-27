# Assignment 4 — Distributed Dense Matrix Multiplication in Apache Spark (PySpark)

![Spark](https://img.shields.io/badge/Apache_Spark-3.5.5_Standalone-E25A1C?logo=apachespark&logoColor=white)
![Docker](https://img.shields.io/badge/Docker_Compose-Multi--Worker-2496ED?logo=docker&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.8_%7C_3.14-3776AB?logo=python&logoColor=white)
![C11](https://img.shields.io/badge/C11_Baselines-GCC_9.4.0_%2B_OpenMP-00599C)
![Validation](https://img.shields.io/badge/Correctness-132%2F132_Passed-brightgreen)

**Author:** Lucas Rodríguez Hernández  
**Course:** Big Data — Grado en Ciencia e Ingeniería de Datos (ULPGC), Academic Year 2026–2027  
**Week 12 Submission:** 23–27 November 2026  
**Repository:** [https://github.com/Luucaaass/Assignment04_LucasRodriguez](https://github.com/Luucaaass/Assignment04_LucasRodriguez)  
**Deliverables:** [PDF Research Report (`report/Assignment04_Rodriguez_Report.pdf`)](report/Assignment04_Rodriguez_Report.pdf) · [LaTeX Source (`report/report.tex`)](report/report.tex) · [Raw Datasets (`data/`)](data/) · [Summary Tables (`results/`)](results/) · [Figures (`results/figures/`)](results/figures/)

---

## 1. Study Overview & Honest Environment Scope

This empirical study designs, validates, benchmarks, and analyses **2D block-grid dense matrix multiplication** ($C = AB$, `float64`) in **Apache Spark 3.5.5 (PySpark)** deployed in **Standalone cluster mode via Docker Compose** across $W \in \{1, 2, 4, 8\}$ isolated worker containers (`1.0` CPU core, `2,560 MiB` hard cgroup RAM cap, `spark.executor.memory=1536m`, and `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1` per worker).

> **Important Environment Label — Local Multi-Worker Containerized Execution:**  
> All containers (`1 × spark-master`, `1 × spark-driver`, `W × spark-worker-1..W`) execute on **one physical machine** (Intel® Core™ Ultra 9 285H, 16 physical cores / 16 logical processors, 0 SMT, 63.40 GiB host RAM, Windows 11; Docker Desktop 29.9.2 WSL2 Linux VM with 16 vCPUs and 31.05 GiB RAM). This setup investigates Spark task scheduling, JVM–Python serialization, shuffle mechanics, and per-container resource caps, but **does not** measure physical inter-machine network bandwidth or multi-machine aggregate RAM capacity.

### Reused Baselines & Prior Materials
To maintain full continuity across assignments while keeping this repository self-contained, the following validated components from Assignments 2 and 3 are reused with explicit attribution in source headers:
- **From Assignment 2 (`Assignment02_Materials/src/benchmark_a2.c`):** Basic triple-loop sequential kernel (`dense_ijk` $\to$ `sequential_ijk`) and deterministic `xorshift64*` PRNG (`DEFAULT_SEED = 42`).
- **From Assignment 3 (`assignment_03/src/` & `scripts/`):**
  - `matrix_common.h` and `matrix_common.c` (PRNG, 64-byte aligned allocation, monotonic timers, Peak RSS, strided checksum; extended with raw binary `.bin` I/O for identical cross-method inputs).
  - `sequential.c` (`matmul_sequential_ikj` $\to$ `sequential_ikj`).
  - `parallel_omp.c` (`matmul_parallel_omp_ikj` $\to$ `parallel_omp`, tested at $p = 8$ and $p = 16$).
  - `cpu_topology.c` (Win32 physical core, SMT, and cache-hierarchy probe).
- **Additional control baseline:** `src/baselines/numpy_baseline.py` (`numpy_blas_1t`, single-threaded OpenBLAS `np.matmul`) isolates pure Spark framework overhead from BLAS-vs-C-loop kernel differences.

---

## 2. Headline Empirical Findings

All numbers are computed directly from raw CSV logs (`N = 5` measured repetitions after `2` excluded warm-ups; `N = 3` after `1` warm-up for $n = 8192$; budgets: **120 s/rep** time cap and **2,560 MiB/worker** container cap).

### Strong Scaling & Limit Probes (`results/summary_strong_scaling.csv`, $g = 4$)
| Matrix $n$ | Workers $W$ | Status | Reps ($N$) | Median E2E [s] | IQR [s] | Speedup $S(W)$ | Efficiency $E(W)$ | E2E GFLOP/s | Shuffle Write [MiB] | Remote Read [%] | Max Worker Ctr [MiB] | Worker Py RSS [MiB] |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2048** | 1 | OK | 5 | 10.834 | 0.615 | 1.00× | 100.0% | 1.59 | 256.2 | 0.0% | 570.6 | 60.3 |
| **2048** | 4 | OK | 5 | 3.393 | 0.240 | 3.19× | 79.8% | 5.06 | 256.2 | 65.6% | 581.4 | 60.5 |
| **2048** | 8 | OK | 5 | 2.252 | 0.170 | 4.81× | 60.1% | 7.63 | 256.2 | 73.4% | 521.9 | 60.6 |
| **4096** | 1 | OK | 5 | 43.091 | 0.246 | 1.00× | 100.0% | 3.19 | 1,024.7 | 0.0% | 693.0 | 127.0 |
| **4096** | 2 | OK | 5 | 19.355 | 0.357 | 2.23× | 111.3% | 7.10 | 1,024.7 | 50.0% | 803.4 | 127.3 |
| **4096** | 4 | OK | 5 | 9.136 | 0.485 | 4.72× | 117.9% | 15.04 | 1,024.7 | 69.5% | 769.1 | 127.2 |
| **4096** | 8 | OK | 5 | 6.104 | 0.390 | **7.06×** | **88.2%** | 22.52 | 1,024.7 | 72.7% | 707.6 | 127.1 |
| **6144** | 1 | OK | 5 | 99.695 | 0.896 | 1.00× | 100.0% | 4.65 | 2,305.5 | 0.0% | 2,160.6 | 237.5 |
| **6144** | 2 | OK | 5 | 42.585 | 0.496 | 2.34× | 117.1% | 10.89 | 2,305.5 | 50.0% | 1,090.6 | 238.1 |
| **6144** | 4 | OK | 5 | 19.152 | 0.380 | 5.21× | 130.1% | 24.22 | 2,305.5 | 68.8% | 1,060.9 | 237.9 |
| **6144** | 8 | OK | 5 | 14.120 | 0.637 | **7.06×** | **88.3%** | **32.85** | 2,305.5 | 74.2% | 960.5 | 237.7 |
| **8192** | 1 | **TIMEOUT** | 0 | >120 s | — | — | — | — | — | — | 1,971.2 | — |
| **8192** | 4 | OK | 3 | 40.543 | 0.520 | — | — | 27.12 | 4,098.7 | 59.4% | 1,256.5 | 361.1 |
| **8192** | 8 | OK | 3 | **28.432** | 0.549 | — | — | **38.67** | 4,098.7 | 75.0% | 1,166.3 | 361.1 |
| **10240** | 8 | **TIMEOUT** | 0 | >120 s | — | — | — | — | — | — | 1,620.0 | — |

- **Cross-method crossover ($n = 4096$):** `spark_block2d` ($W = 8$, **6.04 s**) outperforms `numpy_blas_1t` (9.92 s, **1.64×**), `parallel_omp` $p = 16$ (8.98 s, **1.49×**), `parallel_omp` $p = 8$ (11.00 s, **1.82×**), and `sequential_ikj` (47.43 s, **7.85×**), while `sequential_ijk` hits `TIMEOUT` ($> 120$ s) already at $n = 3072$.
- **Largest feasible vs. attempted size:** **$n = 8192$** ($W = 4, 8$) is the largest feasible size within budget; **$n = 10240$** ($W = 8$) and **$n = 8192$** ($W = 1$) hit the 120 s per-run time budget (`TIMEOUT`).

---

## 2.5 Visual Performance Gallery

| Cross-Method Runtime & Memory Footprint | Strong Scaling: Runtime, Speedup & Efficiency |
|:---:|:---:|
| ![Method Comparison](results/figures/fig1_method_comparison.png) | ![Strong Scaling](results/figures/fig2_strong_scaling.png) |
| **Iso-Work Cubic Weak Scaling ($n(W) \propto W^{1/3}$)** | **Spark Shuffle Volume & Per-Worker Memory** |
| ![Weak Scaling](results/figures/fig3_weak_scaling.png) | ![Overhead and Memory](results/figures/fig4_overhead_and_memory.png) |

| Non-Additive Spark Execution Profile & Block-Grid Granularity Trade-Off |
|:---:|
| ![Overhead Profile and Grid](results/figures/fig5_overhead_profile_and_grid.png) |

---

## 3. Repository Structure

```text
assignment_04/
├── README.md                              # setup, architecture, reproduction steps & summary
├── Makefile                               # build, check, bench, analyze, report, package targets
├── .gitignore                             # excludes large *.bin inputs, Spark logs, LaTeX aux
├── docker/
│   ├── Dockerfile                         # apache/spark:3.5.5-python3 + numpy, psutil, gcc/OpenMP
│   └── docker-compose.yml                 # spark-master, spark-driver, spark-worker-1..8 (1 CPU, 2560 MiB)
├── src/
│   ├── common/
│   │   ├── matrix_common.{h,c}            # reused A2/A3 xorshift64* PRNG, timers, RSS, checksum + binary I/O
│   │   └── generate_inputs.py             # shared binary float64 generator & C-vs-Python PRNG check
│   ├── baselines/
│   │   ├── c_baselines.c                  # reused sequential_ijk (A2), sequential_ikj (A3), parallel_omp (A3)
│   │   └── numpy_baseline.py              # 1-thread OpenBLAS control baseline
│   └── distributed/
│       └── spark_matmul.py                # 2D block-grid PySpark matmul + Spark REST telemetry extractor
├── scripts/
│   ├── cpu_topology.c                     # reused A3 Win32 CPU/cache topology probe
│   ├── collect_environment.py             # captures host + Docker VM + container runtime metadata
│   ├── run_correctness.py                 # Phase 2 blocking 132-test correctness verification gate
│   ├── run_benchmarks.py                  # Phase 3 automated orchestrator (Exps 1-4 + docker stats sampler)
│   ├── run_limit_probes.py                # supplemental n=8192 (W=1) and n=10240 (W=8) limit probes
│   ├── analyze_and_plot.py                # Phase 4 median/IQR summaries & 5 high-res PNG/PDF figures
│   └── package_materials.py               # Phase 5 builds Assignment04_Rodriguez_Materials.zip
├── data/
│   ├── raw_comparison.csv                 # Experiment 1 raw rows (237 rows)
│   ├── raw_strong_scaling.csv             # Experiment 2 + limit probes raw rows (68 rows)
│   ├── raw_weak_scaling.csv               # Experiment 3 iso-work cubic weak scaling (40 rows)
│   └── raw_grid_sensitivity.csv           # Experiment 4 g in {2, 4, 8} diagnostic (15 rows)
├── results/
│   ├── environment.{txt,json}             # measured hardware, Docker VM, and container runtime metadata
│   ├── correctness_log.txt                # 132/132 passed correctness verification log
│   ├── benchmark_console.log              # full Phase 3 benchmark transcript
│   ├── summary_*.csv                      # median, IQR, speedup, efficiency, shuffle & memory tables
│   └── figures/                           # fig1..fig5 in PNG (300 DPI) and vector PDF
└── report/
    ├── report.tex                         # 8-section English IEEE-style LaTeX research report
    ├── references.bib                     # verified IEEE bibliography
    └── Assignment04_Rodriguez_Report.pdf  # compiled final PDF report
```

---

## 4. Step-by-Step Reproduction Instructions

### Prerequisites
- **Docker Desktop** (Engine 29+ with Docker Compose v2/v5, $\ge 16$ GiB VM RAM recommended; `texlive/texlive:latest` optional for PDF compilation).
- **Host Python 3.10+** with `numpy`, `pandas`, `matplotlib`, `requests` (e.g., `pip install numpy pandas matplotlib requests`).

### Exact Commands
```bash
# 1. Build the custom Spark 3.5.5 + NumPy + GCC/OpenMP Docker image
docker build -t assignment04-spark:3.5.5 -f docker/Dockerfile docker

# 2. Run the blocking Phase 2 correctness verification suite (132/132 checks, atol=rtol=1e-9)
#    (Automatically starts containers, compiles C baselines inside spark-driver,
#     verifies C vs Python xorshift64* PRNG, and validates Identity/Zero/Random products.)
python scripts/run_correctness.py

# 3. Record live hardware, Docker VM, and container runtime environment metadata
python scripts/collect_environment.py

# 4. Run all Phase 3 benchmarks (generates shared inputs automatically into data/inputs/*.bin,
#    runs Exps 1-4 across W in {1, 2, 4, 8}, samples docker stats, writes data/raw_*.csv)
python scripts/run_benchmarks.py

# 5. (Optional) Run supplemental limit probes (n=8192 at W=1, n=10240 at W=8)
python scripts/run_limit_probes.py

# 6. Regenerate all summary CSV tables and 5 publication PNG/PDF figures from raw CSVs (~2 sec)
python scripts/analyze_and_plot.py

# 7. Compile the LaTeX research report to PDF using TeX Live in Docker
docker run --rm \
  -v "$(pwd)/report:/work" \
  -v "$(pwd)/results/figures:/work/figures" \
  -w /work texlive/texlive:latest \
  sh -c "pdflatex -interaction=nonstopmode report.tex && bibtex report && pdflatex -interaction=nonstopmode report.tex && pdflatex -interaction=nonstopmode report.tex && cp report.pdf Assignment04_Rodriguez_Report.pdf"

# 8. Build the submission materials archive (Assignment04_Rodriguez_Materials.zip)
python scripts/package_materials.py

# 9. Tear down the Docker Spark cluster when finished
docker compose -f docker/docker-compose.yml down
```

### Regenerating Shared Input Matrices Standalone
Shared binary `float64` matrices (`A_<n>.bin`, `B_<n>.bin`, little-endian row-major, `xorshift64*` with `seed_A = 42 + n`, `seed_B = 42 + n + 1000`) are gitignored due to size (~4.3 GiB for all 14 dimensions up to `10240`) and regenerated identically with:
```bash
docker exec spark-driver python3 /workspace/src/common/generate_inputs.py \
  --sizes 256 512 1024 1536 2048 2580 3072 3251 3870 4096 4877 6144 8192 10240 \
  --inputs-dir /workspace/data/inputs --c-bin /workspace/c_baselines --verify-prng
```
