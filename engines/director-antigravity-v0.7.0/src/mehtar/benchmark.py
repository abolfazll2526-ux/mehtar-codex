"""CPU, wall-time, and peak RAM benchmarking utilities."""

from __future__ import annotations

import os
import platform
import resource
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator


def read_proc_rss_mb() -> float | None:
    """Read current process VmRSS from /proc/self/status on Linux."""
    status_path = "/proc/self/status"
    if not os.path.exists(status_path):
        return None
    try:
        with open(status_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return round(kb / 1024.0, 3)
    except OSError:
        return None
    return None


def read_self_and_children_peak_rss_mb() -> dict[str, float]:
    """Return Linux peak RSS (MiB) for Python process and waited child processes."""
    self_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return {
        "self_peak_rss_mb": round(self_kb / 1024.0, 3),
        "children_peak_rss_mb": round(child_kb / 1024.0, 3),
        "combined_max_rss_mb": round(max(self_kb, child_kb) / 1024.0, 3),
    }


def collect_host_profile() -> dict:
    """Measure real host hardware and runtime capabilities."""
    mem_total_mb = None
    mem_avail_mb = None
    if os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    mem_total_mb = round(int(line.split()[1]) / 1024.0, 1)
                elif line.startswith("MemAvailable:"):
                    mem_avail_mb = round(int(line.split()[1]) / 1024.0, 1)

    cpu_model = None
    cpu_flags: list[str] = []
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if cpu_model is None and line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                elif not cpu_flags and line.startswith("flags"):
                    all_flags = set(line.split(":", 1)[1].strip().split())
                    cpu_flags = sorted(
                        f for f in ("sse4_2", "avx", "avx2", "fma", "f16c", "avx512f", "vnni")
                        if f in all_flags
                    )

    has_nvidia = False
    try:
        res = subprocess.run(
            ["nvidia-smi"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=3,
        )
        has_nvidia = res.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        has_nvidia = False

    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count_logical": os.cpu_count(),
        "cpu_model": cpu_model,
        "cpu_simd_flags": cpu_flags,
        "mem_total_mb": mem_total_mb,
        "mem_available_mb": mem_avail_mb,
        "gpu_detected": has_nvidia,
        "execution_mode": "CPU_ONLY" if not has_nvidia else "GPU_AVAILABLE_BUT_CPU_FIRST",
    }


@dataclass
class StageMetric:
    stage: str
    wall_sec: float = 0.0
    cpu_user_sec: float = 0.0
    cpu_sys_sec: float = 0.0
    rss_before_mb: float | None = None
    rss_after_mb: float | None = None
    self_peak_rss_mb: float = 0.0
    children_peak_rss_mb: float = 0.0
    status: str = "OK"
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "stage": self.stage,
            "wall_sec": round(self.wall_sec, 4),
            "cpu_user_sec": round(self.cpu_user_sec, 4),
            "cpu_sys_sec": round(self.cpu_sys_sec, 4),
            "rss_before_mb": self.rss_before_mb,
            "rss_after_mb": self.rss_after_mb,
            "self_peak_rss_mb": self.self_peak_rss_mb,
            "children_peak_rss_mb": self.children_peak_rss_mb,
            "status": self.status,
            "metadata": self.metadata,
        }


@contextmanager
def measure_stage(stage: str, metadata: dict | None = None) -> Iterator[StageMetric]:
    metric = StageMetric(stage=stage, metadata=dict(metadata or {}))
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    t0 = time.perf_counter()
    metric.rss_before_mb = read_proc_rss_mb()
    try:
        yield metric
    except Exception:
        metric.status = "FAILED"
        raise
    finally:
        t1 = time.perf_counter()
        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        ru_ch = resource.getrusage(resource.RUSAGE_CHILDREN)
        metric.wall_sec = t1 - t0
        metric.cpu_user_sec = ru1.ru_utime - ru0.ru_utime
        metric.cpu_sys_sec = ru1.ru_stime - ru0.ru_stime
        metric.rss_after_mb = read_proc_rss_mb()
        metric.self_peak_rss_mb = round(ru1.ru_maxrss / 1024.0, 3)
        metric.children_peak_rss_mb = round(ru_ch.ru_maxrss / 1024.0, 3)
