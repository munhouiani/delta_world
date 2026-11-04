"""Running agent SQL and Python on a Spark Connect session.

Turns a statement or a cell into an ExecResult. Names are mapped logical -> physical going in and
back coming out (simulator/names.py).

A cell may run with a path guard (`run_cell(guard=...)`), as LocalBackend runs every cell
(`shim.GUARD`): its SQL statements and the file paths it hands a DataFrame reader or writer are
checked before Spark sees them. The workspace backend runs cells without one; the workspace
enforces its own rules.
"""

import contextlib
import io
from typing import Any

from pyspark.sql import Row

from delta_world.simulator.base import ExecResult
from delta_world.simulator.names import Names

# Rows that reach the client per result. The cap is applied before the collect, as a
# LIMIT the server pushes down, so a SELECT * on a large table never materializes it.
MAX_ROWS = 10_000


def plain(value: Any) -> Any:
    """Spark values as plain Python: Rows become dicts, arrays lists, maps dicts."""
    if isinstance(value, Row):
        return {k: plain(v) for k, v in value.asDict(recursive=False).items()}
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def format_table(columns: list[str], rows: list[tuple]) -> str:
    lines = [" | ".join(columns)] + [" | ".join(str(v) for v in row) for row in rows]
    return "\n".join(lines)


def error_result(e: Exception, names: Names, stdout: str = "") -> ExecResult:
    def call(attr: str) -> str | None:
        method = getattr(e, attr, None)
        return method() if callable(method) else None

    message = names.to_logical(str(e).split("JVM stacktrace:")[0].strip())
    return ExecResult(
        ok=False,
        payload=(stdout + message) if stdout else message,
        error_class=call("getCondition") or call("getErrorClass") or type(e).__name__,
        error_message=message,
        sqlstate=call("getSqlState"),
    )


def run_statement(session: Any, names: Names, sql: str) -> ExecResult:
    try:
        df = session.sql(names.to_physical(sql))
        rows = df.limit(MAX_ROWS + 1).collect()
        columns = list(rows[0].__fields__) if rows else df.columns
    except Exception as e:  # noqa: BLE001 - an error is an observation
        return error_result(e, names)
    values = [tuple(names.to_logical(plain(v)) for v in row) for row in rows[:MAX_ROWS]]
    return ExecResult(
        ok=True,
        payload=format_table(columns, values),
        columns=columns,
        rows=values,
        truncated=len(rows) > MAX_ROWS,
    )


# The objects a cell reaches DataFrames through; anything else (Columns, Rows) passes through.
_CAPPED_TYPES = {"DataFrame", "GroupedData", "DataFrameReader", "DataFrameNaFunctions", "DataFrameStatFunctions"}


_READERS = {"DataFrameReader", "DataStreamReader"}
_WRITERS = {"DataFrameWriter", "DataFrameWriterV2", "DataStreamWriter"}
_PATH_CALLS = {"save", "load", "parquet", "csv", "json", "orc", "text", "xml", "start"}
_PATH_OPTIONS = {"path", "checkpointlocation"}


def _capped(value: Any, guard: Any = None) -> Any:
    kind = type(value)
    if not kind.__module__.startswith("pyspark.sql"):
        return value
    if guard is not None and kind.__name__ in _READERS | _WRITERS:
        return GuardedIO(value, guard, write=kind.__name__ in _WRITERS)
    if kind.__name__ in _CAPPED_TYPES:
        return CappedFrame(value, guard)
    return value


def _uncapped(value: Any) -> Any:
    return value._target if isinstance(value, CappedFrame | GuardedIO) else value


class GuardedIO:
    """A DataFrame reader or writer inside a guarded cell. Every file path it is given, as the
    argument of save, load, parquet and the like or as a `path` or `checkpointLocation` option,
    goes through `guard.path` first; a refused path raises the workspace's error."""

    def __init__(self, target: Any, guard: Any, write: bool):
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_guard", guard)
        object.__setattr__(self, "_write", write)

    def __getattr__(self, attr: str) -> Any:
        value = getattr(self._target, attr)
        if not callable(value):
            return value

        def call(*args: Any, **kwargs: Any) -> Any:
            for path in _paths(attr, args, kwargs):
                if (error := self._guard.path(path, self._write)) is not None:
                    raise error
            return _capped(value(*args, **kwargs), self._guard)

        return call

    def __repr__(self) -> str:
        return repr(self._target)


def _paths(attr: str, args: tuple, kwargs: dict) -> list:
    """The file paths a reader or writer call names."""
    if attr == "option":
        key, value = (args + (None, None))[:2] if args else (kwargs.get("key"), kwargs.get("value"))
        return [value] if str(key).lower() in _PATH_OPTIONS and value is not None else []
    if attr == "options":
        given = {**{k: v for d in args if isinstance(d, dict) for k, v in d.items()}, **kwargs}
        return [v for k, v in given.items() if str(k).lower() in _PATH_OPTIONS]
    if attr in _PATH_CALLS:
        first = args[0] if args else kwargs.get("path")
        if first is None:
            return []
        return [first] if isinstance(first, str) else list(first) if isinstance(first, list | tuple) else [first]
    return []


class CappedFrame:
    """A DataFrame inside a cell, whose results reach the cell capped at MAX_ROWS.

    Transformations pass through and stay wrapped; the methods that bring rows to the client
    get a LIMIT first. A capped result prints a note, so the agent sees it was cut."""

    def __init__(self, target: Any, guard: Any = None):
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_guard", guard)

    def __getattr__(self, attr: str) -> Any:
        value = getattr(self._target, attr)
        if not callable(value):
            return _capped(value, self._guard)

        def call(*args: Any, **kwargs: Any) -> Any:
            args = tuple(_uncapped(a) for a in args)
            return _capped(value(*args, **{k: _uncapped(v) for k, v in kwargs.items()}), self._guard)

        return call

    def __getitem__(self, item: Any) -> Any:
        return _capped(self._target[_uncapped(item)], self._guard)

    def __repr__(self) -> str:
        return repr(self._target)

    def _limited(self, method: str) -> Any:
        rows = self._target.limit(MAX_ROWS + 1)
        result = getattr(rows, method)()
        if len(result) > MAX_ROWS:
            print(f"[{method}: result capped at {MAX_ROWS} rows]")
            result = result[:MAX_ROWS]
        return result

    def collect(self) -> list:
        return self._limited("collect")

    def toPandas(self) -> Any:
        return self._limited("toPandas")

    def toArrow(self) -> Any:
        return self._limited("toArrow")

    def toLocalIterator(self, *args: Any, **kwargs: Any) -> Any:
        return self._target.limit(MAX_ROWS).toLocalIterator(*args, **kwargs)

    def take(self, num: int) -> list:
        return self._target.take(min(num, MAX_ROWS))

    def head(self, n: int | None = None) -> Any:
        return self._target.head() if n is None else self._target.head(min(n, MAX_ROWS))

    def tail(self, num: int) -> list:
        return self._target.tail(min(num, MAX_ROWS))

    def show(self, n: int = 20, *args: Any, **kwargs: Any) -> None:
        self._target.show(min(n, MAX_ROWS), *args, **kwargs)


class SessionProxy:
    """`spark` inside a Python cell: the episode's session, with table names mapped, every
    DataFrame capped (CappedFrame), and, with a guard, statements and file paths checked."""

    def __init__(self, session: Any, names: Names, guard: Any = None):
        self._session = session
        self._names = names
        self._guard = guard

    def sql(self, query: str, *args: Any, **kwargs: Any) -> Any:
        if self._guard is not None and (error := self._guard.statement(query)) is not None:
            raise error
        return _capped(self._session.sql(self._names.to_physical(query), *args, **kwargs), self._guard)

    def table(self, name: str) -> Any:
        return _capped(self._session.table(self._names.to_physical(name)), self._guard)

    def __getattr__(self, attr: str) -> Any:
        return CappedFrame(self._session, self._guard).__getattr__(attr)


def run_cell(session: Any, names: Names, code: str, namespace: dict | None = None, guard: Any = None) -> ExecResult:
    """Runs a cell with `spark` bound and returns its stdout. Variables persist in `namespace`
    across cells, as in a notebook. Runs in the calling process: LocalBackend calls this inside
    the episode's contained kernel (simulator/kernel.py), with `shim.GUARD`."""
    out = io.StringIO()
    if namespace is None:
        namespace = {}
    namespace["spark"] = SessionProxy(session, names, guard)
    try:
        with contextlib.redirect_stdout(out):
            exec(compile(code, "<cell>", "exec"), namespace)  # noqa: S102
    except Exception as e:  # noqa: BLE001 - an error is an observation
        return error_result(e, names, names.to_logical(out.getvalue()))
    return ExecResult(ok=True, payload=names.to_logical(out.getvalue()))
