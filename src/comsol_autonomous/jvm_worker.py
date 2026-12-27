"""Dedicated single-thread executor enforcing COMSOL/JPype JVM thread affinity."""

from __future__ import annotations

import asyncio
import functools
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, TypeVar

T = TypeVar("T")


class SingleThreadJVMWorker:
    """Serializes all MPh/JPype calls onto a single OS thread.

    COMSOL's client API and MPh's ``session.start`` enforce strict thread affinity
    (calling from a different thread raises ``Cannot access client instance from
    different thread``). All live backend work must execute through this worker.
    """

    def __init__(self, thread_name_prefix: str = "comsol-jvm") -> None:
        self._thread_name_prefix = thread_name_prefix
        self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=thread_name_prefix
        )
        self._lock = threading.Lock()
        self._worker_thread_id: int | None = None

    def _ensure_executor(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix=self._thread_name_prefix
                )
            return self._executor

    def _run_wrapped(self, fn: Callable[..., T], args: tuple[Any, ...], kwargs: dict[str, Any]) -> T:
        if self._worker_thread_id is None:
            self._worker_thread_id = threading.get_ident()
        return fn(*args, **kwargs)

    async def run(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Schedule ``fn(*args, **kwargs)`` on the dedicated JVM thread."""
        if self._worker_thread_id is not None and threading.get_ident() == self._worker_thread_id:
            return fn(*args, **kwargs)
        executor = self._ensure_executor()
        loop = asyncio.get_running_loop()
        bound = functools.partial(self._run_wrapped, fn, args, kwargs)
        return await loop.run_in_executor(executor, bound)

    def run_sync(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Synchronously execute ``fn(*args, **kwargs)`` on the dedicated JVM thread."""
        if self._worker_thread_id is not None and threading.get_ident() == self._worker_thread_id:
            return fn(*args, **kwargs)
        executor = self._ensure_executor()
        return executor.submit(self._run_wrapped, fn, args, kwargs).result()

    @property
    def thread_id(self) -> int | None:
        return self._worker_thread_id

    def shutdown(self, wait: bool = True) -> None:
        """Shut down the worker executor cleanly."""
        with self._lock:
            ex = self._executor
            self._executor = None
            self._worker_thread_id = None
        if ex is not None:
            ex.shutdown(wait=wait)
