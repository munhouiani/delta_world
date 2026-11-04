"""Serverless restrictions, in front of LocalBackend only.

Raises the error classes and first-line messages captured from a real workspace
(`tests/fidelity/golden/restrictions.json`). Real errors continue with a logical-plan dump; that
is not reproduced, and the renderer drops it. `tests/test_fidelity.py` is this module's regression
suite.

Also emulated: INSERT and CTAS row counts, SHOW TABLES' `database` column,
engine-generated column names (`count(*)`, `count(DISTINCTx)`), and the rename error's
subclass. Default table features and the session time zone are server configuration, in
`simulator/server.py`. Everything else that differs is labelled in
`tests/fidelity/labels.json`.

File paths: only Unity Catalog volumes take path access on the workspace. A
DataFrame read or write, or a SQL LOCATION, OPTIONS (path ...), INSERT OVERWRITE DIRECTORY or
direct file query, elsewhere gets the workspace's error before Spark sees it. The errors are
those a real workspace returned (`tests/fidelity/golden/path_writes.json`, `path_reads.json`).
Locally this also keeps a cell's Spark I/O, which runs in the server rather than the contained
kernel, away from the host's files. `GUARD` carries the two checks into a cell
(`execute.run_cell`).
"""

import re
import uuid
from collections.abc import Callable
from types import SimpleNamespace

from delta_world.simulator.base import ExecResult

_LEADING_COMMENTS = re.compile(r"\A(?:\s+|--[^\n]*(?:\n|\Z)|/\*.*?\*/)*", re.DOTALL)
_SERVERLESS_ONLY = [  # statement prefix -> the name Databricks reports
    (r"CREATE\s+(?:OR\s+REPLACE\s+)?GLOBAL\s+TEMP(?:ORARY)?\s+VIEW\b", "GLOBAL TEMPORARY VIEW"),
    (r"CACHE\s+(?:LAZY\s+)?TABLE\b", "CACHE TABLE"),
    (r"UNCACHE\s+TABLE\b", "UNCACHE TABLE"),
    (r"REFRESH\s+TABLE\b", "REFRESH TABLE"),
    (r"CLEAR\s+CACHE\b", "CLEAR CACHE"),
]
_RDD_MESSAGE = (
    "[RDD_NOT_SUPPORTED] Resilient Distributed Datasets (RDDs) are not available on Standard "
    "access mode or Serverless compute. Use the DataFrame API instead, or switch to Dedicated "
    "access mode."
)
_JVM_MESSAGE = (
    "[JVM_ATTRIBUTE_NOT_SUPPORTED] Attribute `{attr}` is not available on Standard access mode "
    "or Serverless compute because it requires direct access to the Spark driver JVM. Switch "
    "to Dedicated access mode to use it."
)


def _statement(sql: str) -> str:
    return sql[_LEADING_COMMENTS.match(sql).end():]


def reject(sql: str) -> ExecResult | None:
    """The error serverless raises for this statement, or None if it may run."""
    statement = _statement(sql)
    for pattern, what in _SERVERLESS_ONLY:
        if re.match(pattern, statement, re.IGNORECASE):
            message = f"[NOT_SUPPORTED_WITH_SERVERLESS] {what} is not supported on serverless compute. SQLSTATE: 0A000"
            return ExecResult(
                ok=False,
                payload=message,
                error_class="NOT_SUPPORTED_WITH_SERVERLESS",
                error_message=message,
                sqlstate="0A000",
            )
    if (error := statement_path_error(statement)) is not None:
        return ExecResult(ok=False, payload=str(error), error_class=error.condition, error_message=str(error),
                          sqlstate=error.sqlstate)
    return None


class WorkspaceError(Exception):
    """An error the workspace raises, raised locally before Spark sees the request. It answers
    PySpark's error interface, so a cell's error observation reads like the workspace's."""

    def __init__(self, condition: str, message: str, sqlstate: str):
        super().__init__(message)
        self.condition, self.sqlstate = condition, sqlstate

    def getCondition(self) -> str:  # PySpark's name
        return self.condition

    def getSqlState(self) -> str:  # PySpark's name
        return self.sqlstate


_VOLUMES = re.compile(r"\A(?:dbfs:)?/Volumes/")
_URI = re.compile(r"\A[A-Za-z][\w+.-]*://")  # s3://, abfss://...: no local file is touched
_DBFS_DISABLED = "[DBFS_DISABLED] Public DBFS root is disabled. Access is denied on path: {} SQLSTATE: 56038"
_LOCAL_FS = ("(com.databricks.backend.daemon.driver.LocalFilesystemAccessDeniedException) Cannot access non "
             "/Workspace local filesystem path: {}")


def path_error(path: object, write: bool) -> WorkspaceError | None:
    """The workspace's error for a DataFrame read or write of `path`, or None if it may run."""
    path = str(path).strip()
    lowered = path.lower()
    if _VOLUMES.match(path) or (_URI.match(path) and not lowered.startswith(("file:", "dbfs:"))):
        return None
    if lowered.startswith("file:"):
        return WorkspaceError("LOCAL_FILESYSTEM_ACCESS_DENIED", _LOCAL_FS.format(path), "42501")
    rest = path[len("dbfs:"):] if lowered.startswith("dbfs:") else path
    absolute, target = rest.startswith("/"), "/" + rest.lstrip("/")
    if write:
        # As observed: an absolute target is reported at its Delta log, a relative one as is.
        return WorkspaceError("DBFS_DISABLED", _DBFS_DISABLED.format(target + "/_delta_log" if absolute else target),
                              "56038")
    if not absolute:
        return WorkspaceError("CLOUD_INVALID_PATH", f"Path must be absolute: {path}", "42K05")
    return WorkspaceError("DBFS_DISABLED", _DBFS_DISABLED.format(target), "56038")


_DIRECTORY = re.compile(r"\bINSERT\s+OVERWRITE\s+(?:LOCAL\s+)?DIRECTORY\s+'([^']*)'", re.IGNORECASE)
_LOCATION = re.compile(r"\bLOCATION\s+'([^']*)'|\bOPTIONS\s*\([^)]*?\bpath\s*=?\s*'([^']*)'",
                       re.IGNORECASE | re.DOTALL)
_DIRECT_QUERY = re.compile(r"\b(parquet|csv|json|orc|text|avro|binaryFile|delta)\s*\.\s*`([^`]*)`", re.IGNORECASE)


def statement_path_error(sql: str) -> WorkspaceError | None:
    """The workspace's error for a statement's file path, or None if it may run."""
    for m in _DIRECTORY.finditer(sql):
        if (error := path_error(m.group(1), write=True)) is not None:
            return error
    for m in _LOCATION.finditer(sql):
        path = m.group(1) if m.group(1) is not None else m.group(2)
        if path.lower().startswith(("file:", "dbfs:")):
            if (error := path_error(path, write=True)) is not None:
                return error
        elif not (_VOLUMES.match(path) or _URI.match(path)):
            return WorkspaceError(
                "INVALID_PARAMETER_VALUE",
                f"[RequestId={uuid.uuid4()} ErrorClass=INVALID_PARAMETER_VALUE.INVALID_PARAMETER_VALUE] "
                "Missing cloud file system scheme", "22023")
    for m in _DIRECT_QUERY.finditer(sql):
        fmt, path = m.groups()
        if not (_VOLUMES.match(path) or (_URI.match(path) and not path.lower().startswith(("file:", "dbfs:")))):
            return WorkspaceError(
                "FAILED_TO_CREATE_PLAN_FOR_DIRECT_QUERY",
                f"[FAILED_TO_CREATE_PLAN_FOR_DIRECT_QUERY] Failed to create plan for direct query on files: {fmt} "
                "SQLSTATE: 58030", "58030")
    return None


GUARD = SimpleNamespace(path=path_error, statement=statement_path_error)


_INSERT = re.compile(r"INSERT\s+(?:INTO|OVERWRITE)\s+(?:TABLE\s+)?([`\w.]+)", re.IGNORECASE)
_CTAS = re.compile(r"(?:CREATE|REPLACE)\b[^;]*?\bTABLE\b[^;]*?\bAS\s*\(?\s*(?:SELECT|WITH|VALUES|TABLE)\b",
                   re.IGNORECASE | re.DOTALL)
_COUNTS = ["num_affected_rows", "num_inserted_rows"]
_RENAME_MESSAGE = (
    "[DELTA_UNSUPPORTED_RENAME_COLUMN.ENABLE_COLUMN_MAPPING] Column rename is not supported for "
    "your Delta table. Enable Column Mapping on your Delta table with mapping mode 'name' by running:"
)


def adjust(sql: str, result: ExecResult, latest_commit: Callable[[str], ExecResult]) -> ExecResult:
    """Reshapes a local result the way serverless reports it. `latest_commit(table)` returns
    `DESCRIBE HISTORY <table> LIMIT 1`."""
    statement = _statement(sql)
    if not result.ok:
        if result.error_class == "DELTA_UNSUPPORTED_RENAME_COLUMN":
            result.error_class = "DELTA_UNSUPPORTED_RENAME_COLUMN.ENABLE_COLUMN_MAPPING"
            result.error_message = result.payload = _RENAME_MESSAGE
        return result
    if "location" in result.columns and re.match(r"DESCRIBE\s+DETAIL\b", statement, re.IGNORECASE):
        i = result.columns.index("location")  # Unity Catalog hides a managed table's storage
        result.rows = [row[:i] + ("",) + row[i + 1:] for row in result.rows]
    if not result.columns and (insert := _INSERT.match(statement)):
        commit = latest_commit(insert.group(1))
        if commit.ok and commit.rows:
            metrics = dict(zip(commit.columns, commit.rows[0])).get("operationMetrics") or {}
            n = int(metrics.get("numOutputRows", 0))
            result.columns, result.rows = list(_COUNTS), [(n, n)]
    elif not result.columns and _CTAS.match(statement):
        result.columns = list(_COUNTS)
    if re.match(r"SHOW\s+TABLES\b", statement, re.IGNORECASE):
        result.columns = ["database" if c == "namespace" else c for c in result.columns]
    result.columns = [_engine_name(c, statement) for c in result.columns]
    return result


def _engine_name(column: str, statement: str) -> str:
    """Databricks names `count(*)` as written, where Spark says `count(1)`, and drops the space
    after DISTINCT."""
    if column == "count(1)" and re.search(r"count\s*\(\s*\*\s*\)", statement, re.IGNORECASE):
        return "count(*)"
    return column.replace("(DISTINCT ", "(DISTINCT")


def map_python_error(result: ExecResult) -> ExecResult:
    """Spark Connect's client-side errors, reworded as serverless reports them."""
    message = None
    if result.error_class == "NOT_IMPLEMENTED" and "rdd is not implemented" in (result.error_message or ""):
        result.error_class, message = "RDD_NOT_SUPPORTED", _RDD_MESSAGE
    elif result.error_class == "JVM_ATTRIBUTE_NOT_SUPPORTED":
        attr = re.search(r"Attribute `(\w+)`", result.error_message or "")
        message = _JVM_MESSAGE.format(attr=attr.group(1) if attr else "sparkContext")
    if message:
        stdout = result.payload[: -len(result.error_message)] if result.error_message else ""
        result.error_message, result.payload = message, stdout + message
    return result
