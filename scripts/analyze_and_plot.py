#!/usr/bin/env python3
"""
Phase 4 — Statistical Analysis & High-Resolution Figure Generation (Assignment 4).

Reads EXCLUSIVELY from the raw CSV datasets generated in Phase 3:
  - data/raw_comparison.csv
  - data/raw_strong_scaling.csv
  - data/raw_weak_scaling.csv
  - data/raw_grid_sensitivity.csv

Computes reproducible summary tables (median, IQR = Q75 - Q25, min, max, N,
GFLOP/s, speedup S(W), efficiency E(W), shuffle volumes, remote shuffle ratio,
and explicitly separated memory metrics) and renders 5 publication-grade
figures in both 300-DPI PNG and vector PDF formats.

INTEGRITY & NON-ADDITIVITY GUARANTEE:
  - Every plotted and tabulated value is derived directly from raw CSV rows.
  - Timeouts/OOM rows are preserved in summaries as real experimental limits
    and never imputed with synthetic timings.
  - Overlapping Spark stage/task metrics (executor run time, shuffle fetch wait,
    shuffle write time, GC, Python compute) are ALWAYS displayed as grouped /
    separate bars—NEVER stacked as additive components of wall-clock time.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# Clean academic styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "sequential_ijk": "#c0392b",
    "sequential_ikj": "#e67e22",
    "parallel_omp_8": "#27ae60",
    "parallel_omp_16": "#16a085",
    "numpy_blas_1t": "#8e44ad",
    "spark_W4": "#2980b9",
    "spark_W8": "#1f4e79",
    "n2048": "#2980b9",
    "n4096": "#d35400",
    "n6144": "#27ae60",
    "n8192": "#8e44ad",
}


def iqr(series):
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) == 0:
        return np.nan
    return float(np.percentile(clean, 75) - np.percentile(clean, 25))


def med(series):
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) == 0:
        return np.nan
    return float(np.median(clean))


def safe_min(series):
    clean = pd.to_numeric(series, errors="coerce").dropna()
    return float(clean.min()) if len(clean) else np.nan


def safe_max(series):
    clean = pd.to_numeric(series, errors="coerce").dropna()
    return float(clean.max()) if len(clean) else np.nan


def load_raw(name: str) -> pd.DataFrame:
    p = DATA_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"Missing raw dataset: {p}")
    df = pd.read_csv(p)
    num_cols = [
        "matrix_size", "grid_g", "repetition", "warmups_excluded", "workers",
        "processes", "threads_per_worker", "end_to_end_sec", "kernel_or_exec_sec",
        "io_or_setup_sec", "driver_assemble_sec", "session_startup_sec",
        "sum_py_compute_sec", "sum_executor_run_ms", "sum_executor_cpu_ms",
        "sum_executor_deserialize_ms", "sum_result_ser_ms", "sum_jvm_gc_ms",
        "sum_shuffle_fetch_wait_ms", "sum_shuffle_write_ms",
        "shuffle_write_bytes", "shuffle_read_bytes", "shuffle_remote_bytes_read",
        "shuffle_local_bytes_read", "theoretical_shuffle_bytes",
        "peak_process_rss_kb", "peak_worker_py_rss_kb", "mean_worker_py_rss_kb",
        "peak_driver_py_rss_kb", "peak_jvm_exec_mem_bytes",
        "peak_worker_container_mem_mib", "mean_peak_worker_container_mem_mib",
        "peak_driver_container_mem_mib", "peak_master_container_mem_mib",
        "distinct_worker_hosts", "checksum",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def summarize_dataframe(df: pd.DataFrame, group_cols: list) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(group_cols, keys))
        ok_g = g[g["status"] == "OK"]
        fail_g = g[g["status"] != "OK"]
        n_val = int(rec["matrix_size"])
        w_val = int(rec.get("workers", 1))
        rec["status"] = "OK" if len(ok_g) > 0 else str(fail_g["status"].iloc[0])
        rec["repetitions_ok"] = int(len(ok_g))
        rec["warmups_excluded"] = int(g["warmups_excluded"].dropna().iloc[0]) if len(g["warmups_excluded"].dropna()) else 0
        rec["timing_boundary"] = str(ok_g["timing_boundary"].iloc[0]) if len(ok_g) else str(g["timing_boundary"].iloc[0])
        rec["theoretical_3mat_mib"] = (3.0 * (n_val ** 2) * 8.0) / (1024.0 ** 2)

        if len(ok_g) > 0:
            med_e2e = med(ok_g["end_to_end_sec"])
            rec["median_e2e_sec"] = med_e2e
            rec["iqr_e2e_sec"] = iqr(ok_g["end_to_end_sec"])
            rec["min_e2e_sec"] = safe_min(ok_g["end_to_end_sec"])
            rec["max_e2e_sec"] = safe_max(ok_g["end_to_end_sec"])
            rec["median_kernel_or_exec_sec"] = med(ok_g["kernel_or_exec_sec"])
            rec["iqr_kernel_or_exec_sec"] = iqr(ok_g["kernel_or_exec_sec"])
            rec["median_io_or_setup_sec"] = med(ok_g["io_or_setup_sec"])
            rec["median_driver_assemble_sec"] = med(ok_g["driver_assemble_sec"])
            rec["median_session_startup_sec"] = med(ok_g["session_startup_sec"])
            rec["e2e_gflops"] = (2.0 * (n_val ** 3) * 1e-9) / med_e2e if med_e2e and med_e2e > 0 else np.nan

            # Spark telemetry (explicitly per-worker means of concurrent sums — NOT additive wall-clock!)
            rec["median_sum_py_compute_sec"] = med(ok_g["sum_py_compute_sec"])
            rec["mean_per_worker_py_compute_sec"] = med(ok_g["sum_py_compute_sec"]) / w_val if not np.isnan(med(ok_g["sum_py_compute_sec"])) else np.nan
            rec["median_sum_exec_run_ms"] = med(ok_g["sum_executor_run_ms"])
            rec["mean_per_worker_exec_run_sec"] = (med(ok_g["sum_executor_run_ms"]) / 1000.0) / w_val if not np.isnan(med(ok_g["sum_executor_run_ms"])) else np.nan
            rec["mean_per_worker_fetch_wait_sec"] = (med(ok_g["sum_shuffle_fetch_wait_ms"]) / 1000.0) / w_val if not np.isnan(med(ok_g["sum_shuffle_fetch_wait_ms"])) else np.nan
            rec["mean_per_worker_shuf_write_sec"] = (med(ok_g["sum_shuffle_write_ms"]) / 1000.0) / w_val if not np.isnan(med(ok_g["sum_shuffle_write_ms"])) else np.nan
            rec["mean_per_worker_jvm_gc_sec"] = (med(ok_g["sum_jvm_gc_ms"]) / 1000.0) / w_val if not np.isnan(med(ok_g["sum_jvm_gc_ms"])) else np.nan
            rec["mean_per_worker_deser_sec"] = (med(ok_g["sum_executor_deserialize_ms"]) / 1000.0) / w_val if not np.isnan(med(ok_g["sum_executor_deserialize_ms"])) else np.nan

            shuf_w = med(ok_g["shuffle_write_bytes"])
            shuf_r = med(ok_g["shuffle_read_bytes"])
            shuf_rem = med(ok_g["shuffle_remote_bytes_read"])
            shuf_loc = med(ok_g["shuffle_local_bytes_read"])
            shuf_th = med(ok_g["theoretical_shuffle_bytes"])
            rec["shuffle_write_mib"] = shuf_w / (1024.0 ** 2) if not np.isnan(shuf_w) else np.nan
            rec["shuffle_read_mib"] = shuf_r / (1024.0 ** 2) if not np.isnan(shuf_r) else np.nan
            rec["shuffle_remote_mib"] = shuf_rem / (1024.0 ** 2) if not np.isnan(shuf_rem) else np.nan
            rec["shuffle_local_mib"] = shuf_loc / (1024.0 ** 2) if not np.isnan(shuf_loc) else np.nan
            rec["theoretical_shuffle_mib"] = shuf_th / (1024.0 ** 2) if not np.isnan(shuf_th) else np.nan
            rec["remote_shuffle_pct"] = (shuf_rem / shuf_r * 100.0) if (not np.isnan(shuf_r) and shuf_r > 0) else np.nan

            # Memory metrics (kept strictly distinct by metric & tool!)
            rec["median_process_rss_mib"] = med(ok_g["peak_process_rss_kb"]) / 1024.0 if not np.isnan(med(ok_g["peak_process_rss_kb"])) else np.nan
            rec["median_worker_py_rss_mib"] = med(ok_g["peak_worker_py_rss_kb"]) / 1024.0 if not np.isnan(med(ok_g["peak_worker_py_rss_kb"])) else np.nan
            rec["median_driver_py_rss_mib"] = med(ok_g["peak_driver_py_rss_kb"]) / 1024.0 if not np.isnan(med(ok_g["peak_driver_py_rss_kb"])) else np.nan
            rec["median_jvm_exec_mem_mib"] = med(ok_g["peak_jvm_exec_mem_bytes"]) / (1024.0 ** 2) if not np.isnan(med(ok_g["peak_jvm_exec_mem_bytes"])) else np.nan
            rec["peak_worker_container_mem_mib"] = safe_max(ok_g["peak_worker_container_mem_mib"])
            rec["mean_peak_worker_container_mem_mib"] = med(ok_g["mean_peak_worker_container_mem_mib"])
            rec["peak_driver_container_mem_mib"] = safe_max(ok_g["peak_driver_container_mem_mib"])
            rec["median_checksum"] = med(ok_g["checksum"])
        else:
            rec["peak_worker_container_mem_mib"] = safe_max(fail_g["peak_worker_container_mem_mib"])
            rec["peak_driver_container_mem_mib"] = safe_max(fail_g["peak_driver_container_mem_mib"])
            rec["notes"] = str(fail_g["notes"].iloc[0])
        rows.append(rec)
    return pd.DataFrame(rows)


def save_fig(fig, stem: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(FIGURES_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"[PLOT] Saved {stem}.png and {stem}.pdf")


def plot_fig1_comparison(sum_comp: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))

    series_defs = [
        ("sequential_ijk", 1, 1, "C Sequential ijk (A1/A2 basic, 1 thr)", PALETTE["sequential_ijk"], "o", "-"),
        ("sequential_ikj", 1, 1, "C Sequential ikj (A3 baseline, 1 thr)", PALETTE["sequential_ikj"], "s", "-"),
        ("parallel_omp", 1, 8, "C Parallel OpenMP (A3, p=8 thr)", PALETTE["parallel_omp_8"], "^", "--"),
        ("parallel_omp", 1, 16, "C Parallel OpenMP (A3, p=16 thr)", PALETTE["parallel_omp_16"], "v", "-"),
        ("numpy_blas_1t", 1, 1, "NumPy OpenBLAS Control (1 thr)", PALETTE["numpy_blas_1t"], "D", ":"),
        ("spark_block2d", 4, 1, "PySpark 2D-Block (W=4, g=4, 1 thr/w)", PALETTE["spark_W4"], "P", "-"),
        ("spark_block2d", 8, 1, "PySpark 2D-Block (W=8, g=4, 1 thr/w)", PALETTE["spark_W8"], "*", "-"),
    ]

    for method, w, thr, label, color, marker, ls in series_defs:
        sub = sum_comp[
            (sum_comp["method"] == method)
            & (sum_comp["workers"] == w)
            & (sum_comp["threads_per_worker"] == thr)
        ].sort_values("matrix_size")
        ok = sub[sub["status"] == "OK"]
        if len(ok) == 0:
            continue

        # Left panel: End-to-End wall-clock time (log-log)
        ax1.errorbar(
            ok["matrix_size"], ok["median_e2e_sec"],
            yerr=ok["iqr_e2e_sec"] / 2.0,
            label=label, color=color, marker=marker, linestyle=ls,
            linewidth=1.8, markersize=6, capsize=3,
        )

        # Annotate TIMEOUT points explicitly if present
        to = sub[sub["status"] == "TIMEOUT"]
        if len(to) > 0:
            first_to = to.iloc[0]
            ax1.scatter([first_to["matrix_size"]], [120.0], color=color, marker="X", s=85, zorder=10)
            ax1.annotate(
                f"sequential_ijk\nTIMEOUT (>120 s)\nat n={int(first_to['matrix_size'])}",
                xy=(first_to["matrix_size"], 120.0),
                xytext=(1150, 38.0),
                fontsize=7.8, color=color, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=color, lw=1.0),
            )

        # Right panel: Peak Memory Footprint (distinctly labeled by tool)
        if method == "spark_block2d":
            y_mem = ok["peak_worker_container_mem_mib"]
            mem_lbl = f"PySpark W={w}: Max Worker Container (docker stats)"
        else:
            y_mem = ok["median_process_rss_mib"]
            mem_lbl = f"{label.split(' (')[0]} ({'p='+str(thr) if method=='parallel_omp' else '1t'}): Process RSS"
        ax2.plot(
            ok["matrix_size"], y_mem,
            label=mem_lbl, color=color, marker=marker, linestyle=ls,
            linewidth=1.7, markersize=5.5,
        )

    # Budget line on ax1
    ax1.axhline(120.0, color="#7f8c8d", linestyle=":", linewidth=1.2, label="Per-Run Time Budget (120 s)")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks([256, 512, 1024, 1536, 2048, 3072, 4096])
    ax1.get_xaxis().set_major_formatter(ScalarFormatter())
    ax1.tick_params(axis="x", rotation=25)
    ax1.set_xlabel("Matrix Dimension $n$ ($n \\times n$ float64)")
    ax1.set_ylabel("End-to-End Execution Time [s] (median, IQR/2 bars)")
    ax1.set_title("(a) End-to-End Runtime Across Methods (N=5, 2 Warm-ups)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    # Theoretical 3*n^2*8 B reference on ax2
    ns_ref = np.array([256, 512, 1024, 1536, 2048, 3072, 4096])
    ax2.plot(
        ns_ref, (3 * ns_ref**2 * 8) / (1024**2),
        color="black", linestyle="-.", linewidth=1.3, label="Theoretical 3 Matrices ($24n^2$ B)",
    )
    ax2.set_yscale("log")
    ax2.set_xticks([256, 512, 1024, 1536, 2048, 3072, 4096])
    ax2.tick_params(axis="x", rotation=25)
    ax2.set_xlabel("Matrix Dimension $n$ ($n \\times n$ float64)")
    ax2.set_ylabel("Peak Memory [MiB] (RSS for C/NumPy; Container for Spark)")
    ax2.set_title("(b) Peak Memory: Process RSS vs. Worker Container")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.3)

    fig.suptitle(
        "Cross-Method Comparison on Shared float64 Inputs (Local Single-Host Execution)",
        fontsize=12, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save_fig(fig, "fig1_method_comparison")


def plot_fig2_strong_scaling(sum_strong: pd.DataFrame):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.7))
    workers_ticks = [1, 2, 4, 8]

    main = sum_strong[(sum_strong["experiment"] == "strong_scaling") & (sum_strong["status"] == "OK")]
    for n_val, col, mk in [(2048, PALETTE["n2048"], "o"), (4096, PALETTE["n4096"], "s"), (6144, PALETTE["n6144"], "^")]:
        sub = main[main["matrix_size"] == n_val].sort_values("workers")
        if len(sub) == 0:
            continue
        lbl = f"n = {n_val} ({2*(n_val**3)*1e-9:.1f} GFLOP)"
        ax1.errorbar(
            sub["workers"], sub["median_e2e_sec"], yerr=sub["iqr_e2e_sec"] / 2.0,
            label=lbl, color=col, marker=mk, linewidth=2.0, markersize=6.5, capsize=3,
        )
        ax2.plot(
            sub["workers"], sub["speedup"],
            label=lbl, color=col, marker=mk, linewidth=2.0, markersize=6.5,
        )
        ax3.plot(
            sub["workers"], sub["efficiency_pct"],
            label=lbl, color=col, marker=mk, linewidth=2.0, markersize=6.5,
        )

    ax1.set_xticks(workers_ticks)
    ax1.set_xlabel("Spark Worker Containers $W$ (1 core/worker)")
    ax1.set_ylabel("End-to-End Time $T(W)$ [s] (median ± IQR/2)")
    ax1.set_title("(a) Strong-Scaling Runtime")
    ax1.legend(loc="upper right", frameon=True, fontsize=8)

    ax2.plot(workers_ticks, workers_ticks, "k--", linewidth=1.2, alpha=0.65, label="Ideal Linear $S(W) = W$")
    ax2.set_xticks(workers_ticks)
    ax2.set_xlabel("Spark Worker Containers $W$")
    ax2.set_ylabel("Speedup $S(W) = T(1) / T(W)$")
    ax2.set_title("(b) Strong-Scaling Speedup")
    ax2.legend(loc="upper left", frameon=True, fontsize=8)

    ax3.axhline(100.0, color="black", linestyle="--", linewidth=1.2, alpha=0.65, label="Ideal 100%")
    ax3.axvline(6.0, color="#7f8c8d", linestyle=":", linewidth=1.2, label="6 P-Core Boundary")
    ax3.set_xticks(workers_ticks)
    ax3.set_ylim(0, 145)
    ax3.set_xlabel("Spark Worker Containers $W$")
    ax3.set_ylabel("Parallel Efficiency $E(W) = S(W)/W$ [%]")
    ax3.set_title("(c) Strong-Scaling Efficiency")
    ax3.legend(loc="lower left", frameon=True, fontsize=8)

    fig.suptitle(
        "Apache Spark 2D-Block (g=4) Strong Scaling on Local Multi-Worker Docker Cluster (N=5, 2 Warm-ups)",
        fontsize=12, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save_fig(fig, "fig2_strong_scaling")


def plot_fig3_weak_scaling(sum_weak: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))
    workers_ticks = [1, 2, 4, 8]

    curves = [
        ("weak_scaling_n2048", "$n_1=2048$ (17.18 GFLOP/worker)", PALETTE["n2048"], "o"),
        ("weak_scaling_n3072", "$n_1=3072$ (57.98 GFLOP/worker)", PALETTE["n4096"], "s"),
    ]
    for exp_name, lbl, col, mk in curves:
        sub = sum_weak[(sum_weak["experiment"] == exp_name) & (sum_weak["status"] == "OK")].sort_values("workers")
        if len(sub) == 0:
            continue
        ax1.errorbar(
            sub["workers"], sub["median_e2e_sec"], yerr=sub["iqr_e2e_sec"] / 2.0,
            label=lbl, color=col, marker=mk, linewidth=2.0, markersize=6.5, capsize=3,
        )
        t1 = float(sub[sub["workers"] == 1]["median_e2e_sec"].iloc[0])
        ax1.axhline(t1, color=col, linestyle=":", linewidth=1.1, alpha=0.65)
        for _, r in sub.iterrows():
            ax1.annotate(
                f"n={int(r['matrix_size'])}",
                xy=(r["workers"], r["median_e2e_sec"]),
                xytext=(0, 7), textcoords="offset points",
                ha="center", fontsize=7.8, color=col, fontweight="bold",
            )

        ax2.plot(
            sub["workers"], sub["weak_efficiency_pct"],
            label=f"Weak Eff.: {lbl}", color=col, marker=mk, linewidth=2.0, markersize=6.5,
        )

    ax1.set_xticks(workers_ticks)
    ax1.set_ylim(3.5, 25.5)
    ax1.set_xlabel("Spark Worker Containers $W$ with $n(W) = \\mathrm{round}(n_1 \\cdot W^{1/3})$")
    ax1.set_ylabel("End-to-End Time $T(W, n(W))$ [s] (median ± IQR/2)")
    ax1.set_title("(a) Iso-Work Weak-Scaling Runtime (Dotted = Ideal Flat $T_1$)")
    ax1.legend(loc="upper right", frameon=True, fontsize=8.2)

    ax2.axhline(100.0, color="black", linestyle="--", linewidth=1.2, alpha=0.65, label="Ideal 100%")
    ax2.set_xticks(workers_ticks)
    ax2.set_ylim(0, 220)
    ax2.set_xlabel("Spark Worker Containers $W$ ($n(W) \\propto W^{1/3}$, Shuffle $\\propto W^{2/3}$)")
    ax2.set_ylabel("Weak-Scaling Efficiency $T_1 / T(W)$ [%]")
    ax2.set_title("(b) Weak-Scaling Efficiency & Aggregate Shuffle Growth")

    # Twin axis showing actual Spark Shuffle Write MiB for n1=3072 curve
    sub_b = sum_weak[(sum_weak["experiment"] == "weak_scaling_n3072") & (sum_weak["status"] == "OK")].sort_values("workers")
    if len(sub_b) > 0:
        ax2b = ax2.twinx()
        ax2b.bar(
            sub_b["workers"], sub_b["shuffle_write_mib"],
            width=0.45, alpha=0.22, color="#7f8c8d", label="Shuffle Write [MiB] ($n_1=3072$)",
        )
        ax2b.set_ylim(0, 2750)
        ax2b.set_ylabel("Spark Shuffle Write Volume [MiB] ($n_1=3072$)", color="#555555")
        ax2b.grid(False)
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2b.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, fontsize=7.6)
    else:
        ax2.legend(loc="lower left", frameon=True, fontsize=8)

    fig.suptitle(
        "Iso-Work Cubic Weak Scaling $n(W) = \\mathrm{round}(n_1 W^{1/3})$ on Spark 2D-Block (g=4, N=5)",
        fontsize=12, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save_fig(fig, "fig3_weak_scaling")


def plot_fig4_overhead_and_memory(sum_strong: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # Left panel: Data Transfer & Shuffle Volume (n=4096 across W=1,2,4,8)
    sub4096 = sum_strong[
        (sum_strong["experiment"] == "strong_scaling")
        & (sum_strong["matrix_size"] == 4096)
        & (sum_strong["status"] == "OK")
    ].sort_values("workers")

    x = np.arange(len(sub4096))
    bw = 0.25
    ax1.bar(x - bw, sub4096["theoretical_shuffle_mib"], width=bw, color="#95a5a6", label="Theoretical Payload $2g \\cdot 8n^2$ [MiB]")
    ax1.bar(x, sub4096["shuffle_write_mib"], width=bw, color="#2980b9", label="Measured Spark Shuffle Write [MiB]")
    ax1.bar(x + bw, sub4096["shuffle_remote_mib"], width=bw, color="#e67e22", label="Remote Cross-Container Read [MiB]")

    for idx, (_, r) in enumerate(sub4096.iterrows()):
        if not np.isnan(r["remote_shuffle_pct"]):
            ax1.text(
                idx + bw, r["shuffle_remote_mib"] + 25,
                f"{r['remote_shuffle_pct']:.0f}%",
                ha="center", va="bottom", fontsize=8, fontweight="bold", color="#d35400",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"W={int(w)}" for w in sub4096["workers"]])
    ax1.set_ylim(0, 1340)
    ax1.set_xlabel("Spark Worker Containers $W$ ($n=4096, g=4$)")
    ax1.set_ylabel("Data Volume per Multiplication [MiB]")
    ax1.set_title("(a) Spark Shuffle Volume & Remote Transfer Fraction ($n=4096$)")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.8)

    # Right panel: Per-Worker Memory Footprint by Metric & Tool across n and W
    main_ok = sum_strong[(sum_strong["experiment"] == "strong_scaling") & (sum_strong["status"] == "OK")]
    for n_val, col, mk in [(2048, PALETTE["n2048"], "o"), (4096, PALETTE["n4096"], "s"), (6144, PALETTE["n6144"], "^")]:
        sub = main_ok[main_ok["matrix_size"] == n_val].sort_values("workers")
        if len(sub) == 0:
            continue
        ax2.plot(
            sub["workers"], sub["peak_worker_container_mem_mib"],
            color=col, marker=mk, linestyle="-", linewidth=2.0, markersize=6,
            label=f"n={n_val}: Max Worker Container (docker stats)",
        )
        ax2.plot(
            sub["workers"], sub["median_worker_py_rss_mib"],
            color=col, marker=mk, linestyle="--", linewidth=1.4, markersize=5, alpha=0.85,
            label=f"n={n_val}: Worker Python Peak RSS (rusage)",
        )

    ax2.axhline(2560.0, color="#c0392b", linestyle=":", linewidth=1.4, label="Worker Container Cap (2,560 MiB)")
    ax2.set_xticks([1, 2, 4, 8])
    ax2.set_ylim(0, 2780)
    ax2.set_xlabel("Spark Worker Containers $W$")
    ax2.set_ylabel("Peak Memory per Worker [MiB]")
    ax2.set_title("(b) Per-Worker Memory: Cgroup Container vs. Python RSS")
    ax2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.90), frameon=True, framealpha=0.94, fontsize=7.2, ncol=1)

    fig.suptitle(
        "Spark Shuffle Data Transfer and Per-Worker Memory Footprint (Distinct Measurement Tools)",
        fontsize=12, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save_fig(fig, "fig4_overhead_and_memory")


def plot_fig5_nonadditive_and_grid(sum_strong: pd.DataFrame, sum_grid: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # Left panel: Non-additive / Overlapping Timing Profile (Grouped bars — NEVER stacked!)
    sub = sum_strong[
        (sum_strong["experiment"] == "strong_scaling")
        & (sum_strong["matrix_size"] == 4096)
        & (sum_strong["status"] == "OK")
    ].sort_values("workers")

    x = np.arange(len(sub))
    bw = 0.16
    ax1.bar(x - 2 * bw, sub["median_e2e_sec"], width=bw, color="#2c3e50", label="End-to-End Wall Time [s]")
    ax1.bar(x - bw, sub["mean_per_worker_exec_run_sec"], width=bw, color="#2980b9", label="Mean Executor Task Time ($\\Sigma t_{\\mathrm{exec}}/W$)")
    ax1.bar(x, sub["mean_per_worker_py_compute_sec"], width=bw, color="#27ae60", label="Mean Python BLAS Compute ($\\Sigma t_{\\mathrm{py}}/W$)")
    ax1.bar(x + bw, sub["mean_per_worker_shuf_write_sec"] + sub["mean_per_worker_fetch_wait_sec"],
            width=bw, color="#e67e22", label="Mean Shuffle Write + Fetch Wait / W")
    ax1.bar(x + 2 * bw, sub["median_driver_assemble_sec"], width=bw, color="#8e44ad", label="Driver Reassembly & Checksum [s]")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"W={int(w)}" for w in sub["workers"]])
    ax1.set_xlabel("Spark Worker Containers $W$ ($n=4096, g=4$)")
    ax1.set_ylabel("Time [s] (Grouped — Overlapping Metrics NOT Additive)")
    ax1.set_title("(a) Concurrent Spark Activity Profile (Non-Additive Breakdown)")
    ax1.legend(loc="upper right", frameon=True, fontsize=7.4)

    # Right panel: Block-Grid Granularity Trade-Off (n=2048, W=4, g in {2, 4, 8})
    sg = sum_grid[sum_grid["status"] == "OK"].sort_values("grid_g")
    if len(sg) > 0:
        gx = np.arange(len(sg))
        ax2.bar(gx - 0.18, sg["median_e2e_sec"], width=0.34, yerr=sg["iqr_e2e_sec"] / 2.0,
                capsize=4, color="#2980b9", label="End-to-End Time [s] (median ± IQR/2)")
        ax2.set_xticks(gx)
        ax2.set_xticklabels([f"g={int(g)}\n({int(g)**2} tiles)" for g in sg["grid_g"]])
        ax2.set_xlabel("2D Block-Grid Dimension $g$ ($n=2048, W=4$)")
        ax2.set_ylabel("End-to-End Execution Time [s]", color="#2980b9")

        ax2b = ax2.twinx()
        ax2b.bar(gx + 0.18, sg["shuffle_write_mib"], width=0.34, color="#e67e22", alpha=0.85,
                 label="Measured Shuffle Write [MiB]")
        ax2b.plot(gx + 0.18, sg["theoretical_shuffle_mib"], "ko--", markersize=5,
                  label="Theoretical $2g \\cdot 8n^2$ [MiB]")
        ax2b.set_ylabel("Spark Shuffle Write Volume [MiB]", color="#d35400")
        ax2b.grid(False)

        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2b.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, fontsize=7.6)
        ax2.set_title("(b) Grid Granularity Trade-Off: Parallelism vs. Shuffle ($n=2048, W=4$)")

    fig.suptitle(
        "Non-Additive Spark Execution Profile & 2D Block-Grid Granularity Diagnostic",
        fontsize=12, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save_fig(fig, "fig5_overhead_profile_and_grid")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Cross-Method Comparison Summary
    df_comp = load_raw("raw_comparison.csv")
    sum_comp = summarize_dataframe(df_comp, ["experiment", "matrix_size", "method", "grid_g", "workers", "threads_per_worker"])
    sum_comp.to_csv(RESULTS_DIR / "summary_comparison.csv", index=False)
    print(f"[OK] Saved {RESULTS_DIR / 'summary_comparison.csv'} ({len(sum_comp)} rows)")

    # 2. Strong Scaling & Limit Probe Summary
    df_strong = load_raw("raw_strong_scaling.csv")
    sum_strong = summarize_dataframe(df_strong, ["experiment", "matrix_size", "method", "grid_g", "workers", "threads_per_worker"])
    # Compute Speedup S(W) = T(1)/T(W) and Efficiency E(W) = S(W)/W using median end-to-end time
    t1_map = (
        sum_strong[(sum_strong["experiment"] == "strong_scaling") & (sum_strong["workers"] == 1) & (sum_strong["status"] == "OK")]
        .set_index("matrix_size")["median_e2e_sec"]
        .to_dict()
    )
    sum_strong["t1_baseline_sec"] = sum_strong["matrix_size"].map(t1_map)
    sum_strong["speedup"] = sum_strong["t1_baseline_sec"] / sum_strong["median_e2e_sec"]
    sum_strong["efficiency"] = sum_strong["speedup"] / sum_strong["workers"]
    sum_strong["efficiency_pct"] = sum_strong["efficiency"] * 100.0
    sum_strong.to_csv(RESULTS_DIR / "summary_strong_scaling.csv", index=False)
    print(f"[OK] Saved {RESULTS_DIR / 'summary_strong_scaling.csv'} ({len(sum_strong)} rows)")

    # 3. Weak Scaling Summary
    df_weak = load_raw("raw_weak_scaling.csv")
    sum_weak = summarize_dataframe(df_weak, ["experiment", "matrix_size", "method", "grid_g", "workers", "threads_per_worker"])
    sum_weak["gflops_per_worker"] = (2.0 * (sum_weak["matrix_size"] ** 3) * 1e-9) / sum_weak["workers"]
    t1_weak_map = (
        sum_weak[(sum_weak["workers"] == 1) & (sum_weak["status"] == "OK")]
        .set_index("experiment")["median_e2e_sec"]
        .to_dict()
    )
    sum_weak["t1_weak_sec"] = sum_weak["experiment"].map(t1_weak_map)
    sum_weak["weak_efficiency_pct"] = (sum_weak["t1_weak_sec"] / sum_weak["median_e2e_sec"]) * 100.0
    sum_weak.to_csv(RESULTS_DIR / "summary_weak_scaling.csv", index=False)
    print(f"[OK] Saved {RESULTS_DIR / 'summary_weak_scaling.csv'} ({len(sum_weak)} rows)")

    # 4. Grid Sensitivity Summary
    df_grid = load_raw("raw_grid_sensitivity.csv")
    sum_grid = summarize_dataframe(df_grid, ["experiment", "matrix_size", "method", "grid_g", "workers", "threads_per_worker"])
    sum_grid.to_csv(RESULTS_DIR / "summary_grid_sensitivity.csv", index=False)
    print(f"[OK] Saved {RESULTS_DIR / 'summary_grid_sensitivity.csv'} ({len(sum_grid)} rows)")

    # Generate all 5 high-resolution figures
    plot_fig1_comparison(sum_comp)
    plot_fig2_strong_scaling(sum_strong)
    plot_fig3_weak_scaling(sum_weak)
    plot_fig4_overhead_and_memory(sum_strong)
    plot_fig5_nonadditive_and_grid(sum_strong, sum_grid)
    print("[DONE] All statistical summaries and publication figures generated.")


if __name__ == "__main__":
    main()
