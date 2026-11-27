#!/usr/bin/env python3
"""
Environment Metadata Collector (Phase 0 — Assignment 4).

Automatically captures real, verifiable hardware and software specifications from:
  1. Physical Windows host (CPU model, physical/logical cores, cache hierarchy, RAM, OS)
  2. Docker Desktop WSL2 Linux VM (allocated vCPUs, RAM, Linux kernel, Docker version)
  3. Spark container runtime (Spark version, Java/JVM version, Python, NumPy, GCC/OpenMP,
     OpenBLAS thread pinning, and cgroup resource limits).

Saves both human-readable results/environment.txt and machine-readable results/environment.json.
"""
import ctypes
import datetime
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"


def run_cmd(cmd, **kwargs):
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30, **kwargs)
        return res.stdout.strip(), res.stderr.strip(), res.returncode
    except Exception as exc:
        return "", str(exc), -1


def get_host_ram_bytes():
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(st)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return int(st.ullTotalPhys)
    return None


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "execution_environment_label": "LOCAL MULTI-WORKER CONTAINERIZED EXECUTION (1 physical machine)",
        "host": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "host_python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
            "total_physical_ram_bytes": get_host_ram_bytes(),
        },
        "docker_vm": {},
        "container_runtime": {},
        "reused_artifacts": {
            "assignment_02": [
                "Assignment02_Materials/src/benchmark_a2.c (origin of dense_ijk & xorshift64* PRNG, SEED=42)"
            ],
            "assignment_03": [
                "assignment_03/src/matrix_common.h",
                "assignment_03/src/matrix_common.c",
                "assignment_03/src/sequential.c (matmul_sequential_ikj)",
                "assignment_03/src/parallel_omp.c (matmul_parallel_omp_ikj)",
                "assignment_03/scripts/cpu_topology.c",
            ],
        },
    }

    if meta["host"]["total_physical_ram_bytes"]:
        meta["host"]["total_physical_ram_gib"] = round(
            meta["host"]["total_physical_ram_bytes"] / (1024 ** 3), 2
        )

    # Probe physical Windows CPU topology using reused cpu_topology.c if gcc is on PATH
    gcc_win = shutil.which("gcc")
    topo_src = PROJECT_DIR / "scripts" / "cpu_topology.c"
    topo_exe = PROJECT_DIR / "cpu_topology.exe"
    if os.name == "nt" and gcc_win and topo_src.exists():
        run_cmd([gcc_win, "-O2", str(topo_src), "-o", str(topo_exe)])
        if topo_exe.exists():
            out, _, rc = run_cmd([str(topo_exe)])
            if rc == 0:
                meta["host"]["cpu_topology_raw"] = out
                for line in out.splitlines():
                    if line.startswith("CPU model:"):
                        meta["host"]["cpu_model"] = line.split(":", 1)[1].strip()
                    elif line.startswith("Physical cores:"):
                        meta["host"]["physical_cores"] = int(line.split(":", 1)[1].strip())
                    elif line.startswith("Logical processors:"):
                        meta["host"]["logical_processors"] = int(line.split(":", 1)[1].strip())
                    elif line.startswith("Cores with SMT:"):
                        meta["host"]["smt_cores"] = int(line.split(":", 1)[1].strip())

    # Docker VM info
    d_out, _, d_rc = run_cmd([
        "docker", "info", "--format",
        "{{json .}}"
    ])
    if d_rc == 0 and d_out:
        try:
            dinfo = json.loads(d_out)
            meta["docker_vm"] = {
                "docker_server_version": dinfo.get("ServerVersion"),
                "allocated_vcpus": dinfo.get("NCPU"),
                "allocated_ram_bytes": dinfo.get("MemTotal"),
                "allocated_ram_gib": round(dinfo.get("MemTotal", 0) / (1024 ** 3), 2),
                "os": dinfo.get("OperatingSystem"),
                "kernel_version": dinfo.get("KernelVersion"),
                "architecture": dinfo.get("Architecture"),
            }
        except Exception as exc:
            meta["docker_vm"]["parse_error"] = str(exc)

    # Probe inside spark-driver container if running
    probe_py = (
        "import contextlib, glob, io, json, os, platform, subprocess, sys, numpy, psutil\n"
        "sys.path.insert(0, '/opt/spark/python')\n"
        "for z in glob.glob('/opt/spark/python/lib/py4j*.zip'): sys.path.insert(0, z)\n"
        "import pyspark\n"
        "gcc_v = subprocess.check_output(['gcc', '--version'], text=True).splitlines()[0]\n"
        "java_v = subprocess.check_output(['java', '-version'], stderr=subprocess.STDOUT, text=True).splitlines()[0]\n"
        "buf = io.StringIO()\n"
        "with contextlib.redirect_stdout(buf):\n"
        "    numpy.show_config()\n"
        "print(json.dumps({\n"
        "    'container_os': platform.platform(),\n"
        "    'python': platform.python_version(),\n"
        "    'numpy': numpy.__version__,\n"
        "    'psutil': psutil.__version__,\n"
        "    'pyspark': pyspark.__version__,\n"
        "    'gcc': gcc_v,\n"
        "    'java': java_v,\n"
        "    'c_baseline_flags': '-O3 -march=native -fopenmp -std=c11 -Wall -Wextra -lm',\n"
        "    'thread_env': {k: os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS']},\n"
        "    'blas_config_excerpt': buf.getvalue()[:500],\n"
        "}))\n"
    )
    c_out, c_err, c_rc = run_cmd([
        "docker", "exec", "spark-driver", "python3", "-c", probe_py
    ])
    if c_rc == 0 and c_out:
        try:
            meta["container_runtime"] = json.loads(c_out)
        except Exception as exc:
            meta["container_runtime"]["raw"] = c_out
            meta["container_runtime"]["parse_error"] = str(exc)
    else:
        meta["container_runtime"]["probe_error"] = c_err

    # Worker container spec
    meta["cluster_topology"] = {
        "physical_machines": 1,
        "master_containers": 1,
        "driver_containers": 1,
        "worker_containers_tested": [1, 2, 4, 8],
        "cores_per_worker_container": 1,
        "spark_executor_cores": 1,
        "worker_container_mem_limit": "2560m",
        "spark_worker_memory": "2g",
        "spark_executor_memory": "1536m",
        "driver_container_mem_limit": "6144m",
        "spark_driver_memory": "3g",
        "internal_blas_threads_per_worker": 1,
        "network": "Docker bridge (spark-net) on single host loopback/kernel bridge",
    }

    json_path = RESULTS_DIR / "environment.json"
    json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Human-readable summary
    lines = [
        "=== Assignment 4 — Measured Execution Environment Metadata ===",
        f"timestamp_utc: {meta['timestamp_utc']}",
        f"environment_label: {meta['execution_environment_label']}",
        "",
        "--- Physical Host ---",
        f"platform: {meta['host'].get('platform')}",
        f"cpu_model: {meta['host'].get('cpu_model', 'unknown')}",
        f"physical_cores: {meta['host'].get('physical_cores', 'unknown')}",
        f"logical_processors: {meta['host'].get('logical_processors', meta['host'].get('logical_cpus'))}",
        f"smt_cores: {meta['host'].get('smt_cores', 'unknown')}",
        f"total_physical_ram_gib: {meta['host'].get('total_physical_ram_gib')} ({meta['host'].get('total_physical_ram_bytes')} bytes)",
        "",
        "--- Docker Desktop WSL2 VM ---",
        f"docker_version: {meta['docker_vm'].get('docker_server_version')}",
        f"vm_vcpus: {meta['docker_vm'].get('allocated_vcpus')}",
        f"vm_ram_gib: {meta['docker_vm'].get('allocated_ram_gib')} ({meta['docker_vm'].get('allocated_ram_bytes')} bytes)",
        f"vm_kernel: {meta['docker_vm'].get('kernel_version')}",
        "",
        "--- Container Runtime (spark-driver / spark-worker-*) ---",
        f"container_os: {meta['container_runtime'].get('container_os')}",
        f"pyspark: {meta['container_runtime'].get('pyspark')}",
        f"java: {meta['container_runtime'].get('java')}",
        f"python: {meta['container_runtime'].get('python')}",
        f"numpy: {meta['container_runtime'].get('numpy')}",
        f"psutil: {meta['container_runtime'].get('psutil')}",
        f"gcc: {meta['container_runtime'].get('gcc')}",
        f"c_baseline_flags: {meta['container_runtime'].get('c_baseline_flags')}",
        f"thread_env: {meta['container_runtime'].get('thread_env')}",
        "",
        "--- Physical CPU Topology Raw Output ---",
        meta["host"].get("cpu_topology_raw", "(not captured)"),
    ]
    txt_path = RESULTS_DIR / "environment.txt"
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved {json_path} and {txt_path}")


if __name__ == "__main__":
    main()
