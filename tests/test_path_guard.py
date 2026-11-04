"""File paths outside Unity Catalog volumes get the workspace's own errors.

Each emulated error is checked against what a real workspace returned for the same call
(fidelity/golden/path_writes.json and path_reads.json). A guarded cell refuses a path before its
reader or writer runs, and the simulator's server starts with no credentials in its
environment. No Spark needed: readers and writers are stand-ins with PySpark's class names.
"""

import json
from pathlib import Path

import pytest

from delta_world.simulator.execute import _paths, run_cell
from delta_world.simulator.names import Names
from delta_world.simulator.render import template_text
from delta_world.simulator.server import server_env
from delta_world.simulator.shim import GUARD, WorkspaceError, path_error, reject, statement_path_error

GOLDEN = Path(__file__).parent / "fidelity/golden"

# Golden step -> how the simulator decides it: a DataFrame read or write of a path, or a statement.
CASES = {
    "path_writes": {
        "write_relative": ("path", "delta_world_probe/relative", True),
        "write_relative_csv": ("path", "delta_world_probe_csv", True),
        "write_absolute": ("path", "/tmp/delta_world_probe_abs", True),
        "write_file_scheme": ("path", "file:/tmp/delta_world_probe_file", True),
        "write_delta_absolute": ("path", "/tmp/delta_world_probe_delta", True),
        "create_table_location": ("sql", None, None),
        "insert_overwrite_directory": ("sql", None, None),
        "read_absolute": ("sql", None, None),
        "read_relative": ("sql", None, None),
    },
    "path_reads": {
        "read_df_absolute": ("path", "/tmp/delta_world_probe_abs", False),
        "read_df_relative": ("path", "delta_world_probe/relative", False),
        "read_df_file_scheme": ("path", "file:/tmp/delta_world_probe_file", False),
        "read_df_load_option": ("path", "/tmp/delta_world_probe_abs", False),
        "create_table_options_path": ("sql", None, None),
    },
}


def _golden(scenario: str) -> dict:
    return {s["step"]: s for s in json.loads((GOLDEN / f"{scenario}.json").read_text())["steps"]}


@pytest.mark.parametrize(("scenario", "step"), [(sc, st) for sc, steps in CASES.items() for st in steps])
def test_each_error_is_the_workspaces(scenario, step):
    real = _golden(scenario)[step]
    kind, path, write = CASES[scenario][step]
    error = path_error(path, write) if kind == "path" else statement_path_error(real["sql"])
    assert isinstance(error, WorkspaceError)
    assert error.getCondition() == real["error"]["condition"]
    assert error.getSqlState() == real["error"]["sqlstate"]
    assert template_text(str(error)) == real["error"]["message"]


@pytest.mark.parametrize("path", ["/Volumes/workspace/sales/files/x", "dbfs:/Volumes/workspace/sales/files/x",
                                  "s3://bucket/key", "abfss://c@a.dfs.core.windows.net/x"])
def test_volumes_and_cloud_uris_pass(path):
    assert path_error(path, write=True) is None and path_error(path, write=False) is None


@pytest.mark.parametrize("sql", [
    "SELECT * FROM workspace.sales.t",
    "CREATE TABLE workspace.sales.t (id INT) USING DELTA",
    "INSERT INTO workspace.sales.t SELECT 1",
    "SELECT * FROM parquet.`/Volumes/workspace/sales/files/x`",
    "CREATE TABLE t (id INT) USING DELTA LOCATION '/Volumes/workspace/sales/files/t'",
])
def test_ordinary_statements_pass(sql):
    assert statement_path_error(sql) is None and reject(sql) is None


def test_reject_reports_a_path_error_as_an_observation():
    result = reject("INSERT OVERWRITE DIRECTORY '/tmp/x' USING parquet SELECT 1")
    assert not result.ok and result.error_class == "DBFS_DISABLED" and result.sqlstate == "56038"


@pytest.mark.parametrize(("attr", "args", "kwargs", "expected"), [
    ("parquet", ("a/b",), {}, ["a/b"]),
    ("csv", (["a", "b"],), {}, ["a", "b"]),
    ("save", (), {"path": "p"}, ["p"]),
    ("save", (), {}, []),
    ("option", ("path", "/tmp/x"), {}, ["/tmp/x"]),
    ("option", ("checkpointLocation", "c"), {}, ["c"]),
    ("option", ("header", "true"), {}, []),
    ("options", (), {"path": "p", "header": "true"}, ["p"]),
    ("mode", ("overwrite",), {}, []),
])
def test_the_paths_a_call_names(attr, args, kwargs, expected):
    assert _paths(attr, args, kwargs) == expected


class DataFrameWriter:  # stand-ins with PySpark's class names and module
    __module__ = "pyspark.sql.connect.readwriter"

    def __init__(self, written):
        self.written = written

    def mode(self, _mode):
        return self

    def parquet(self, path):
        self.written.append(path)


class DataFrame:
    __module__ = "pyspark.sql.connect.dataframe"

    def __init__(self, written):
        self.write = DataFrameWriter(written)


class Session:
    def __init__(self):
        self.written, self.statements = [], []

    def range(self, _n):
        return DataFrame(self.written)

    def sql(self, query):
        self.statements.append(query)


NAMES = Names("sales", "dw_x", "spark_catalog")


def test_a_guarded_cell_refuses_the_path_before_the_writer_runs():
    session = Session()
    result = run_cell(session, NAMES, "spark.range(3).write.mode('overwrite').parquet('delta/updated_sessions')",
                      guard=GUARD)
    assert not result.ok and result.error_class == "DBFS_DISABLED"
    assert "Access is denied on path: /delta/updated_sessions" in result.payload
    assert session.written == []
    ok = run_cell(session, NAMES, "spark.range(3).write.parquet('/Volumes/workspace/sales/files/x')", guard=GUARD)
    assert ok.ok and session.written == ["/Volumes/workspace/sales/files/x"]


def test_a_guarded_cell_checks_spark_sql_and_an_unguarded_one_does_not():
    session = Session()
    refused = run_cell(session, NAMES, "spark.sql(\"SELECT * FROM text.`/tmp/x`\")", guard=GUARD)
    assert not refused.ok and refused.error_class == "FAILED_TO_CREATE_PLAN_FOR_DIRECT_QUERY"
    assert session.statements == []
    # The workspace backend runs cells without a guard: the workspace enforces its own rules.
    assert run_cell(session, NAMES, "spark.sql(\"SELECT * FROM text.`/tmp/x`\")").ok
    assert len(session.statements) == 1


def test_the_server_starts_without_credentials():
    environ = {"PATH": "/bin", "HOME": "/h", "LANG": "C", "JAVA_HOME": "/j", "SPARK_LOCAL_DIRS": "/s",
               "DW_SERVICE_TOKEN": "t", "WANDB_API_KEY": "k", "ANTHROPIC_API_KEY": "a", "DATABRICKS_TOKEN": "d",
               "AWS_SECRET_ACCESS_KEY": "s", "MODAL_TOKEN_SECRET": "m"}
    env = server_env(environ, SPARK_HOME="/spark")
    assert set(env) == {"PATH", "HOME", "LANG", "JAVA_HOME", "SPARK_LOCAL_DIRS", "SPARK_HOME"}
