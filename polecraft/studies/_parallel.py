"""Worker processes shared by the studies that run independent solves at once."""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import os
from typing import Any, Callable


def usable_cores() -> int:
    """How many cores this process may run on (logical cores)."""
    if hasattr(os, "process_cpu_count"):  # Python 3.13 and later
        return os.process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def worker_count(workers: int | None) -> int:
    """The number of workers asked for; None is every usable core.

    Raises ValueError for anything but a whole number of at least 1 or None.
    """
    if workers is None:
        return usable_cores()
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be a whole number of at least 1, or None for every core, not {workers!r}")
    return workers


def process_pool(
    workers: int, initializer: Callable[..., Any] | None = None, initargs: tuple = ()
) -> concurrent.futures.ProcessPoolExecutor:
    """A pool of spawned processes.

    Spawned, not forked: the same on every system, and safe with libraries
    that hold threads, such as Gmsh.
    """
    return concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initializer,
        initargs=initargs,
    )
