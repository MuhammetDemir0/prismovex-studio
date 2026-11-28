"""Background jobs for the UI: one lane per key, the newest request wins.

Interactive tools fire a request for every slider move. A lane runs at most
one job at a time; a request that arrives while one is running replaces any
waiting request, and only the result of the newest request is delivered.
Results reach the UI thread through a bound method of this QObject (a lambda
has no receiver object, so its queued call would be lost).
"""

from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from diagnostics import LOGGER

Done = Callable[[Any, str], None]           # (result, error message or "")


class _Signals(QObject):
    finished = Signal(str, int, object, str)   # key, token, result, error


class _Job(QRunnable):
    def __init__(self, key: str, token: int, function: Callable[[], Any]):
        super().__init__()
        self.key, self.token, self.function = key, token, function
        self.signals = _Signals()

    def run(self):
        try:
            result = self.function()
        except Exception as exc:  # report every failure to the caller
            LOGGER.warning("Job %s failed: %s", self.key, exc)
            self.signals.finished.emit(self.key, self.token, None, str(exc) or type(exc).__name__)
            return
        self.signals.finished.emit(self.key, self.token, result, "")


class JobRunner(QObject):
    def __init__(self, parent: QObject | None = None, threads: int = 2):
        super().__init__(parent)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(threads)
        self._tokens: dict[str, int] = {}
        self._running: dict[str, _Job] = {}
        self._pending: dict[str, tuple[int, Callable[[], Any], Done | None]] = {}
        self._callbacks: dict[tuple[str, int], Done | None] = {}

    def submit(self, key: str, function: Callable[[], Any], done: Done | None = None) -> int:
        token = self._tokens.get(key, 0) + 1
        self._tokens[key] = token
        if key in self._running:
            self._pending[key] = (token, function, done)
        else:
            self._start(key, token, function, done)
        return token

    def cancel(self, key: str) -> None:
        """Forget waiting and running requests of ``key``; a running job finishes unseen."""
        self._tokens[key] = self._tokens.get(key, 0) + 1
        self._pending.pop(key, None)

    def busy(self, key: str) -> bool:
        return key in self._running or key in self._pending

    def latest(self, key: str) -> int:
        return self._tokens.get(key, 0)

    def wait(self, milliseconds: int = 30000) -> bool:
        return self.pool.waitForDone(milliseconds)

    def _start(self, key: str, token: int, function: Callable[[], Any], done: Done | None) -> None:
        job = _Job(key, token, function)
        job.setAutoDelete(False)                # kept alive in _running until it reports
        job.signals.finished.connect(self._finished)
        self._running[key] = job
        self._callbacks[(key, token)] = done
        self.pool.start(job)

    def _finished(self, key: str, token: int, result: Any, error: str) -> None:
        self._running.pop(key, None)
        done = self._callbacks.pop((key, token), None)
        waiting = self._pending.pop(key, None)
        if waiting is not None:
            self._start(key, *waiting)
        if done is not None and token == self._tokens.get(key):
            done(result, error)
