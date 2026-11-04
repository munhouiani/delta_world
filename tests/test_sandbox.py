"""Agent code is contained, and the shared server keeps serving.

Python cells run in a kernel process per episode (simulator/kernel.py), statements and cells have
a wall-clock limit with server-side cancellation, and the server restarts if it dies.
"""

import os
import threading
import time
import uuid
from pathlib import Path

import pytest

pytest.importorskip("pyspark")

from dataclasses import replace

from delta_world.simulator.local import default_limits

pytestmark = pytest.mark.spark
REPO = Path(__file__).resolve().parents[1]
INFINITE_SQL = "SELECT max(id) FROM range(1000000000000000)"


@pytest.fixture(scope="module")
def strict(spark_url):
    from delta_world.simulator.local import LocalBackend

    return LocalBackend(spark_url, replace(default_limits(), timeout_s=10, memory_mb=1024))


@pytest.fixture
def h(strict):
    handle = strict.open_episode(uuid.uuid4().hex[:12], "sales")
    yield handle
    strict.close_episode(handle)


def test_a_cell_shares_the_episode_session(strict, h):
    assert strict.run_sql(h, "CREATE TABLE workspace.sales.t AS SELECT id FROM range(5)").ok
    assert strict.run_sql(h, "CREATE TEMP VIEW v AS SELECT id * 2 AS x FROM workspace.sales.t").ok
    result = strict.run_python(h, "print(spark.sql('SELECT sum(x) FROM v').collect()[0][0])\n"
                                  "spark.sql('CREATE TEMP VIEW w AS SELECT 7 AS y')\nkept = 1")
    assert result.ok and "20" in result.payload, result.payload
    assert strict.run_sql(h, "SELECT y FROM w").rows == [(7,)]
    assert strict.run_python(h, "print(kept + 1)").payload == "2\n"  # state persists across cells


@pytest.mark.parametrize("code", [
    "import os; os.system('curl -s https://example.com')",
    "import subprocess; subprocess.run(['curl', 'https://example.com'])",
    "import socket; socket.create_connection(('example.com', 443), timeout=3)",
    "import urllib.request; urllib.request.urlopen('https://example.com', timeout=3)",
    f"open('{REPO}/src/delta_world/tasks/checks.py').read()",  # the verifier
    f"open('{REPO}/src/delta_world/tasks/splits.json').read()",  # the task manifest
    f"import os; os.listdir('{REPO.parent}')",  # the kernel's $HOME is its scratch directory
    "open('/tmp/delta-world-escape.txt', 'w').write('x')",
    "import ctypes; ctypes.CDLL(None)",
    "import os; os.kill(os.getppid(), 9)",
])
def test_escapes_are_refused(strict, h, code):
    result = strict.run_python(h, code)
    assert not result.ok and result.error_class == "PermissionError", result.payload
    assert strict.run_python(h, "print('still here')").payload.endswith("still here\n")


def test_the_kernel_sees_no_credentials_and_writes_only_scratch(strict, h, monkeypatch):
    monkeypatch.setenv("DELTA_WORLD_TEST_SECRET", "not-for-the-agent")
    result = strict.run_python(h, "import os; print(sorted(os.environ))\n"
                                  "open('notes.txt', 'w').write('ok'); print(open('notes.txt').read())")
    assert result.ok, result.payload
    assert "SECRET" not in result.payload and "TOKEN" not in result.payload and "ok" in result.payload


def test_a_relative_path_write_stays_out_of_the_working_directory(strict, h):
    """Spark writes happen in the server JVM, which the kernel's audit hook does not see. A
    relative path once resolved against the directory that started the simulator, the repo
    root. Now the cell gets the workspace's error and nothing is written; the JVM
    also runs in the simulator's own directory, in case a path gets past the guard."""
    probe = f"dw_escape_probe_{uuid.uuid4().hex[:8]}"
    result = strict.run_python(h, f"spark.range(3).write.parquet('{probe}')")
    assert not result.ok and result.error_class == "DBFS_DISABLED", result.payload
    assert not (Path.cwd() / probe).exists() and not (REPO / probe).exists()


def test_file_paths_outside_volumes_get_the_workspaces_errors(strict, h, tmp_path):
    """A host file is out of reach through a cell's reader, spark.sql, and the SQL tool alike."""
    host_file = tmp_path / "host.txt"
    host_file.write_text("not for the agent\n")
    read = strict.run_python(h, f"print(spark.read.text('{host_file}').count())")
    assert not read.ok and read.error_class == "DBFS_DISABLED" and "not for the agent" not in read.payload
    in_cell = strict.run_python(h, f"spark.sql(\"SELECT * FROM text.`{host_file}`\").show()")
    assert not in_cell.ok and in_cell.error_class == "FAILED_TO_CREATE_PLAN_FOR_DIRECT_QUERY"
    tool = strict.run_sql(h, f"SELECT * FROM text.`{host_file}`")
    assert not tool.ok and tool.error_class == "FAILED_TO_CREATE_PLAN_FOR_DIRECT_QUERY"
    located = strict.run_sql(h, f"CREATE TABLE workspace.sales.loc (id INT) USING DELTA LOCATION '{tmp_path}/t'")
    assert not located.ok and located.error_class == "INVALID_PARAMETER_VALUE"
    assert not (tmp_path / "t").exists()


def test_plan_done_when_curl_100gb_and_an_infinite_query(spark_url, strict, h):
    """The three cases from the plan, while another episode keeps querying the server."""
    from delta_world.simulator.local import LocalBackend

    other = LocalBackend(spark_url)
    o = other.open_episode(uuid.uuid4().hex[:12], "sales")
    stop, answers = threading.Event(), []

    def keep_querying():
        while not stop.is_set():
            answers.append(other.run_sql(o, "SELECT count(*) FROM range(100000)").rows == [(100000,)])
            time.sleep(0.5)

    worker = threading.Thread(target=keep_querying)
    worker.start()
    try:
        curl = strict.run_python(h, "import os; os.system('curl -s https://example.com')")
        assert curl.error_class == "PermissionError"

        memory = strict.run_python(h, "x = b'x' * (100 * 2**30)")
        assert not memory.ok and memory.error_class in ("CELL_MEMORY_LIMIT", "MemoryError"), memory.payload

        t = time.monotonic()
        sql = strict.run_sql(h, INFINITE_SQL)
        assert sql.error_class == "STATEMENT_TIMEOUT" and time.monotonic() - t < 25
        cell = strict.run_python(h, f"spark.sql('{INFINITE_SQL}').collect()")
        assert cell.error_class == "CELL_TIMEOUT"

        assert strict.run_sql(h, "SELECT 1 AS one").rows == [(1,)]  # the episode carries on
        restarted = strict.run_python(h, "print('alive')")
        assert restarted.ok and restarted.payload.endswith("alive\n")
    finally:
        stop.set()
        worker.join()
        other.close_episode(o)
    assert answers and all(answers)  # the other episode was served throughout
    t = time.monotonic()
    fresh = other.open_episode(uuid.uuid4().hex[:12])
    assert other.run_sql(fresh, "SELECT 1 AS one").ok
    other.close_episode(fresh)
    assert time.monotonic() - t < 10  # nothing left running on the server


@pytest.mark.slow
def test_a_dead_server_is_restarted(tmp_path):
    import signal

    from delta_world.simulator.local import LocalBackend
    from delta_world.simulator.server import SimulatorServer, free_port

    server = SimulatorServer(tmp_path, free_port())
    server.start()
    stop = threading.Event()
    supervisor = threading.Thread(target=server.supervise, args=(stop,), kwargs={"interval_s": 1.0})
    supervisor.start()
    try:
        os.killpg(server._proc.pid, signal.SIGKILL)
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline and not (server._proc and server._proc.poll() is None and server.healthy()):
            time.sleep(2)
        backend = LocalBackend(server.url)
        h = backend.open_episode(uuid.uuid4().hex[:12])
        assert backend.run_sql(h, "SELECT 1 AS one").rows == [(1,)]
        backend.close_episode(h)
    finally:
        stop.set()
        supervisor.join()
        server.stop()
