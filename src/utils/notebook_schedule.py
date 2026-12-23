"""CPU and memory planning for independent CreditICL notebooks."""

import os
from dataclasses import dataclass

# Approximate GiB, including kernel startup, imports and temporary tables.
# Windows measured 11.48 GiB for 0.1 and 12.50 GiB for 0.2 with one draw worker.
_MEMORY = {"0.1": 13, "0.2": 14, "0.3": 6, "2.3": 3, "2.4": 3, "3.1": 4}
# Queue the longest jobs early. This changes neither report order nor random streams.
_PRIORITY = ("0.2", "0.3", "3.1", "2.4", "2.3", "0.1")


def _number(name):
    return name.split("_", 1)[0]


def priority(name):
    code = _number(name)
    return _PRIORITY.index(code) if code in _PRIORITY else len(_PRIORITY)


def memory(name):
    return _MEMORY.get(_number(name), 2)


@dataclass(frozen=True)
class Capacity:
    workers: int
    gib: float

    def choose(self, queue, running):
        """Backfill spare memory with smaller jobs. An oversized book runs alone."""
        if len(running) >= self.workers or not queue:
            return None
        free = self.gib - sum(memory(name) for name in running)
        return next((name for name in queue if memory(name) <= free), None if running else queue[0])


def capacity(count, limit=None):
    """Treat --workers as a ceiling. Respect affinity and scheduler allocations."""
    if limit is not None and limit < 1:
        raise ValueError("Worker count must be positive")
    if limit == 1 or count <= 1:
        return Capacity(1, 0)
    try:
        import psutil  # installed with the notebook kernel

        available = psutil.virtual_memory().available / 2**30
        cpus = os.cpu_count() or 1
        process = psutil.Process()
        if hasattr(process, "cpu_affinity"):
            cpus = min(cpus, len(process.cpu_affinity()))
    except (ImportError, OSError, NotImplementedError):
        return Capacity(1, 0)
    if os.environ.get("SLURM_JOB_ID"):
        cpus = min(cpus, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
        if os.environ.get("SLURM_MEM_PER_NODE"):
            available = min(available, int(os.environ["SLURM_MEM_PER_NODE"]) / 1024)
        elif os.environ.get("SLURM_MEM_PER_CPU"):
            available = min(available, cpus * int(os.environ["SLURM_MEM_PER_CPU"]) / 1024)
        else:
            return Capacity(1, 0)
    # Reserve headroom for the OS and other processes. Never nest pools in auto mode.
    budget = max(0, min(available - 2, available * 0.8))
    return Capacity(max(1, min(count, limit or count, cpus, int(budget / 2))), budget)
