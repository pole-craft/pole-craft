"""Worker processes shared by the studies that run independent solves at once."""

from __future__ import annotations

import concurrent.futures
import contextlib
import multiprocessing
import os
import pickle
import tempfile
from concurrent.futures.process import BrokenProcessPool
from typing import Any, Callable, Iterator

# Why a pool can break before any of its work finishes.
MAIN_GUARD_HINT = (
    "the worker processes stopped before any {item} finished, and a new one could not start either. "
    "The usual cause is a script that starts a parallel run at its top level: each worker process "
    "imports the script, so the run must sit inside an 'if __name__ == \"__main__\":' block"
)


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


@contextlib.contextmanager
def shared_file(payload: object) -> Iterator[str]:
    """A temporary file holding ``payload`` for worker processes to read; removed afterwards.

    Large start-up arguments of a spawned pool are written through a pipe
    that holds little, so each process start waits until the child has
    started Python and read them, and the workers come up one after
    another. A file's path is short, so they all start at once.
    """
    handle, name = tempfile.mkstemp(prefix="polecraft-", suffix=".pickle")
    try:
        with os.fdopen(handle, "wb") as file:
            pickle.dump(payload, file, protocol=pickle.HIGHEST_PROTOCOL)
        yield name
    finally:
        with contextlib.suppress(OSError):  # a worker stopped by an interrupt may still hold it
            os.remove(name)


def read_shared(path: str) -> Any:
    """What ``shared_file`` wrote."""
    with open(path, "rb") as file:
        return pickle.load(file)


def _ready() -> bool:
    return True


def workers_start() -> bool:
    """Whether a new worker process can start and run anything at all."""
    pool = process_pool(1)
    try:
        return pool.submit(_ready).result()
    except BrokenProcessPool:
        return False
    finally:
        pool.shutdown(wait=True)
