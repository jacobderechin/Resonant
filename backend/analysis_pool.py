from __future__ import annotations

import logging
import multiprocessing
import os
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass

import psutil

from .config import system_cpu_counts
from .stem_process import ProcessJob, join_process_job


MIN_PROCESS_FILES = 512
_IDLE_SECONDS = 90
_LOG = logging.getLogger(__name__)


def _capacity(device: str) -> int:
    cores, threads = system_cpu_counts()
    free = psutil.virtual_memory().available
    memory_slots = max(0, (free - 2 * 1024**3) // (512 * 1024**2))
    cpu_slots = cores // 2 if device == "cpu" else cores - 1
    return min(cpu_slots, memory_slots, threads, 8)


def recommended_workers(device: str) -> int:
    return max(1, min(2 if device == "cpu" else 4, _capacity(device)))


def _initialize(job_name: str | None) -> None:
    join_process_job(job_name)
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"


def _ready() -> int:
    return os.getpid()


@dataclass
class _Workers:
    size: int
    job: ProcessJob
    executor: ProcessPoolExecutor

    @classmethod
    def start(cls, size: int) -> _Workers:
        job = ProcessJob()
        executor = None
        try:
            executor = ProcessPoolExecutor(
                max_workers=size, mp_context=multiprocessing.get_context("spawn"),
                initializer=_initialize, initargs=(job.name,),
            )
            executor.submit(_ready).result(timeout=20)
            return cls(size, job, executor)
        except BaseException:
            job.close()
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
            raise

    def dispose(self) -> None:
        try:
            self.executor.shutdown(wait=True, cancel_futures=True)
        finally:
            self.job.close()


class AnalysisPool:
    def __init__(self):
        self._lock = threading.Lock()
        self._workers: _Workers | None = None
        self._timer: threading.Timer | None = None
        self._closed = False
        self.active: tuple[str, int] | None = None

    def _expire(self) -> None:
        with self._lock:
            if threading.current_thread() is not self._timer:
                return
            self._timer = None
            self._dispose()

    def _dispose(self) -> None:
        workers, self._workers = self._workers, None
        if workers:
            workers.dispose()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._timer:
                self._timer.cancel()
                self._timer = None
            self._dispose()

    @contextmanager
    def executor(self, requested: int, fresh_files: int, device: str):
        size = min(requested, _capacity(device)) if fresh_files >= MIN_PROCESS_FILES else 0
        with self._lock:
            if self._closed:
                raise RuntimeError("Audio analysis has stopped")
            if self.active:
                raise RuntimeError("An audio scan is already running")
            if size >= 2:
                if self._timer:
                    self._timer.cancel()
                    self._timer = None
                if self._workers and self._workers.size != size:
                    self._dispose()
                if self._workers is None:
                    try:
                        self._workers = _Workers.start(size)
                    except (OSError, RuntimeError, ValueError, MemoryError):
                        _LOG.warning("Cannot start audio processes. Using threads.", exc_info=True)
            workers = self._workers if size >= 2 else None
            self.active = ("process", size) if workers else ("thread", min(2, requested))
        failed = False
        try:
            if workers:
                yield workers.executor, size
            else:
                with ThreadPoolExecutor(
                    max_workers=min(2, requested), thread_name_prefix="audio-analysis",
                ) as threads:
                    yield threads, min(2, requested)
        except BrokenProcessPool as exc:
            failed = True
            raise RuntimeError(
                "An audio worker stopped unexpectedly. Indexed work was preserved. Retry the scan."
            ) from exc
        finally:
            with self._lock:
                self.active = None
                if workers and self._workers is workers:
                    if failed:
                        self._dispose()
                    else:
                        self._timer = threading.Timer(_IDLE_SECONDS, self._expire)
                        self._timer.daemon = True
                        self._timer.start()
