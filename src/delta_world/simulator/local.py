"""LocalBackend: Spark Connect client to the simulator, with the shim in front.

Each episode gets its own Spark Connect session on the long-lived server and its own schema.
Statements have a wall-clock timeout with server-side cancellation, and Python cells run in a
contained kernel process per episode (simulator/kernel.py).
"""

import threading
from dataclasses import asdict

from pyspark.sql import SparkSession

from delta_world.config import load
from delta_world.simulator import shim
from delta_world.simulator.base import EpisodeHandle, ExecResult
from delta_world.simulator.execute import run_cell, run_statement
from delta_world.simulator.kernel import CellKernel, Limits, episode_url
from delta_world.simulator.names import Names, physical_schema

_KERNEL_ERRORS = {"CELL_TIMEOUT", "CELL_MEMORY_LIMIT", "CELL_KERNEL_DIED"}


def default_limits() -> Limits:
    settings = load().simulator
    return Limits(timeout_s=settings.statement_timeout_s, **asdict(settings.sandbox))


class LocalBackend:
    def __init__(self, url: str, limits: Limits | None = None, sandbox: bool = True):
        """`sandbox=False` runs cells in this process (trusted code only, e.g. tests)."""
        self.url = url  # the simulator's Spark Connect endpoint, e.g. sc://localhost:15002
        self.limits = limits or default_limits()
        self.sandbox = sandbox
        self._kernels: dict[str, CellKernel] = {}
        self._lock = threading.Lock()

    def open_episode(self, episode_id: str, schema: str = "default", create: bool = True) -> EpisodeHandle:
        names = Names(schema, physical_schema(episode_id), "spark_catalog")
        session = SparkSession.builder.remote(episode_url(self.url)).create()
        if create:
            session.sql(f"CREATE SCHEMA {names.qualified}")
        session.sql(f"USE {names.qualified}")
        return EpisodeHandle(episode_id, names, session)

    def run_sql(self, h: EpisodeHandle, query: str) -> ExecResult:
        if rejected := shim.reject(query):
            return rejected

        def latest_commit(table: str) -> ExecResult:
            return run_statement(h.session, h.names, f"DESCRIBE HISTORY {table} LIMIT 1")

        return self._timed(h, lambda: shim.adjust(query, run_statement(h.session, h.names, query), latest_commit))

    def _timed(self, h: EpisodeHandle, run) -> ExecResult:
        """Runs `run` with the wall-clock limit; past it, cancels the session's work on the server."""
        box: list[ExecResult] = []
        worker = threading.Thread(target=lambda: box.append(run()), daemon=True)
        worker.start()
        worker.join(self.limits.timeout_s)
        if box:
            return box[0]
        try:
            h.session.interruptAll()
        except Exception:  # noqa: BLE001, S110 - best effort
            pass
        worker.join(10)
        message = f"Execution was cancelled after {self.limits.timeout_s:g} seconds."
        return ExecResult(ok=False, payload=message, error_class="STATEMENT_TIMEOUT", error_message=message)

    def run_python(self, h: EpisodeHandle, code: str) -> ExecResult:
        if not self.sandbox:
            return shim.map_python_error(self._timed(h, lambda: run_cell(h.session, h.names, code, guard=shim.GUARD)))
        with self._lock:
            kernel = self._kernels.get(h.episode_id)
            if kernel is None or kernel.session is not h.session:
                kernel = self._kernels[h.episode_id] = CellKernel(self.url, h.session, h.names, self.limits)
        result = kernel.run(code)
        return shim.map_python_error(result) if result.error_class not in _KERNEL_ERRORS else result

    def list_volume(self, h: EpisodeHandle, path: str) -> ExecResult:
        # Volumes are not emulated yet (docs/fidelity-table.md); this fails as LIST does locally.
        return self.run_sql(h, "LIST '{}'".format(path.replace("'", "\\'")))

    def close_episode(self, h: EpisodeHandle, drop: bool = True) -> None:
        with self._lock:
            kernel = self._kernels.pop(h.episode_id, None)
        if kernel is not None:
            kernel.close()
        try:
            if drop:
                h.session.sql(f"DROP SCHEMA IF EXISTS {h.names.qualified} CASCADE")
        finally:
            h.session.stop()
