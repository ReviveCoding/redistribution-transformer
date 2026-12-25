"""Limit worker count by task count, CPU affinity, free RAM and cgroup headroom."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import os
import sys

MIB = 1024**2


def _mem_available():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // MIB
    except (AttributeError, OSError, ValueError):
        return None


def available_mib():
    estimates = [_mem_available()]
    groups = Path("/sys/fs/cgroup")
    for limit, current in (
        ("memory.max", "memory.current"),
        ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes"),
    ):
        try:
            free = int((groups / limit).read_text()) - int((groups / current).read_text())
            estimates.append(max(0, free // MIB))
        except (OSError, ValueError):
            pass
    return min((n for n in estimates if n is not None), default=None)


def worker_count(jobs, count, cpus, available, per_worker, budget=None):
    """A budget is a cap on worker estimates, not an OS memory limit."""
    requested = cpus if jobs == "auto" else int(jobs)
    if min(requested, cpus, per_worker) < 1 or (budget is not None and budget < 1):
        raise ValueError("positive job count and memory budget required")
    limit = min(requested, count, cpus)
    if available is not None:
        reserve = max(384, min(1024, available // 5))
        limit = min(limit, (available - reserve) // per_worker)
    elif jobs == "auto" and budget is None:
        limit = 1
    if budget is not None:
        limit = min(limit, budget // per_worker)
    return max(1, limit)


def dispatch_plan(jobs, count, cpus, available, budget, frozen):
    workers = worker_count(jobs, count, cpus, available, 64 if frozen else 256, budget)
    # Only native inference releases the GIL for most computation. With a
    # small budget, threads share the interpreter and one read-only library.
    # Never apply this policy to CatBoost training or to explicit job counts.
    if frozen and jobs == "auto" and workers < min(count, cpus, 4):
        reserve = 48
        remaining = None if budget is None else max(1, budget - reserve)
        free = None if available is None else max(1, available - reserve)
        threads = worker_count(jobs, count, min(cpus, 4), free, 16, remaining)
        if threads > workers:
            return "threads", threads
    return ("serial" if workers == 1 else "processes"), workers


def map_groups(fn, groups, *, frozen=False):
    jobs = os.environ.get("RDT_JOBS", "1")
    budget = int(os.environ["RDT_MEMORY_MIB"]) if "RDT_MEMORY_MIB" in os.environ else None
    items = list(groups)
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    available = available_mib()
    backend, workers = dispatch_plan(jobs, len(items), cpus, available, budget, frozen)
    if jobs == "auto" or budget is not None or workers < min(len(items), int(jobs)):
        print(
            f"RDT workers={workers} backend={backend} available_MiB={available} budget_MiB={budget}",
            file=sys.stderr,
        )
    if workers == 1:
        yield from map(fn, items)
        return
    if backend == "threads":
        with ThreadPoolExecutor(workers) as pool:
            yield from pool.map(fn, items)
        return
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        yield from pool.map(fn, items)
