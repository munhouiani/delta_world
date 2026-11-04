"""Starts and health-checks the local Spark Connect + Delta Connect server.

One long-lived server; every episode gets its own Spark Connect session.
"""

import importlib.metadata
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path

import pyspark
from pyspark.sql import SparkSession

from delta_world.config import load
from delta_world.simulator.versions import PINS, check

# AQE off and fixed shuffle partitions make output ordering and file layout reproducible; ANSI and
# UTC match serverless. Locale and JVM time zone are pinned for the same reason.
SPARK_CONF = {
    "spark.sql.shuffle.partitions": "4",
    "spark.sql.adaptive.enabled": "false",
    "spark.sql.session.timeZone": "Etc/UTC",  # what serverless reports; the same zone as UTC
    "spark.sql.ansi.enabled": "true",
    # ExitOnOutOfMemoryError: a JVM out of heap exits (and is restarted, `supervise`) rather
    # than limping on for every episode.
    "spark.driver.extraJavaOptions": "-Duser.timezone=UTC -Duser.language=en -Duser.country=US "
                                     "-XX:+ExitOnOutOfMemoryError",
    "spark.sql.catalogImplementation": "in-memory",
    # Scaled-down file sizes for OPTIMIZE and liquid clustering, so family D's tables (tens of
    # thousands of rows) lay out over tens of files. Databricks targets 16-64 MB.
    "spark.databricks.delta.optimize.maxFileSize": str(32 * 1024),
    "spark.databricks.delta.optimize.clustering.mergeStrategy.minCubeSize.targetCubeSize": str(32 * 1024),
    # Bound to loopback: by default the driver binds to the machine's LAN address, so a network
    # change (Wi-Fi renewal, sleep) broke a long-lived server mid-run (RemoteClassLoaderError),
    # and the server and its UI were reachable from the LAN while running agent SQL.
    "spark.driver.host": "127.0.0.1",
    "spark.driver.bindAddress": "127.0.0.1",
    "spark.ui.enabled": "false",
    # Delta rebuilds table state in 50 partitions by default: dozens of tasks per commit for
    # tables of a few rows. One partition halves write latency (INSERT 1.4 s -> 0.5 s).
    "spark.databricks.delta.snapshotPartitions": "1",
    # Interpreted expressions, no generated Java: for tables of a few rows, compiling each new
    # plan with Janino cost more CPU than running it: throughput doubled on replayed teacher
    # episodes, and every episode still verified.
    "spark.sql.codegen.wholeStage": "false",
    "spark.sql.codegen.factoryMode": "NO_CODEGEN",
    # Hadoop's raw local filesystem: no `.crc` sidecar per file, half the file creates (each of
    # which forks `chmod` without Hadoop's native library). Delta's own checksums are unaffected.
    "spark.hadoop.fs.file.impl": "org.apache.hadoop.fs.RawLocalFileSystem",
    "spark.hadoop.fs.AbstractFileSystem.file.impl": "org.apache.hadoop.fs.local.RawLocalFs",
    # Databricks creates Delta tables when USING is omitted; OSS Spark would create Parquet ones,
    # with no history, time travel or RESTORE.
    "spark.sql.sources.default": "delta",
    "spark.sql.extensions": "io.delta.sql.DeltaSparkSessionExtension",
    "spark.sql.catalog.spark_catalog": "org.apache.spark.sql.delta.catalog.DeltaCatalog",
    "spark.connect.extensions.relation.classes":
        "org.apache.spark.sql.connect.delta.DeltaRelationPlugin",
    "spark.connect.extensions.command.classes":
        "org.apache.spark.sql.connect.delta.DeltaCommandPlugin",
    # Unity Catalog managed tables get these by default (protocol 3/7); without them DML
    # rewrites files where the real workspace writes deletion vectors (docs/fidelity-table.md).
    "spark.databricks.delta.properties.defaults.enableDeletionVectors": "true",
    "spark.databricks.delta.properties.defaults.enableRowTracking": "true",
    "spark.databricks.delta.properties.defaults.checkpointPolicy": "v2",
}


def java_home() -> Path:
    """JAVA_HOME if set, else Homebrew's openjdk@17. `/usr/libexec/java_home -v 17` is not
    used: it falls back to the newest JDK when 17 isn't registered with macOS."""
    if home := os.environ.get("JAVA_HOME"):
        return Path(home)
    brew = Path(f"/opt/homebrew/opt/openjdk@{PINS['java']}/libexec/openjdk.jdk/Contents/Home")
    if brew.exists():
        return brew
    raise RuntimeError(f"Java {PINS['java']} not found: set JAVA_HOME")


def java_version(home: Path) -> str:
    out = subprocess.run(
        [home / "bin" / "java", "-version"], capture_output=True, text=True, check=True
    ).stderr
    return re.search(r'version "([^"]+)"', out).group(1)


# What the server JVM inherits. A cell's Spark reads and writes run in the server, which the
# kernel's audit hook does not see, so the server gets no credentials: an allowlist, not the
# caller's whole environment (which holds service tokens on Modal and API keys on a laptop).
_SERVER_ENV = {"PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TZ"}


def server_env(environ: dict[str, str], **extra: str) -> dict[str, str]:
    """The server's environment: the allowlisted variables, Java's and Spark's own, and `extra`."""
    kept = {k: v for k, v in environ.items() if k in _SERVER_ENV or k.startswith(("JAVA_", "SPARK_"))}
    return {**kept, **extra}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


class SimulatorServer:
    def __init__(self, root: Path, port: int, host: str = "127.0.0.1", extra_conf: dict | None = None):
        """`host` is the address Spark Connect listens on: loopback, unless clients run on other
        machines. `extra_conf` adds or overrides Spark settings."""
        self.root = Path(root)
        self.port = port
        self.host = host
        self.url = f"sc://localhost:{port}" if host in ("127.0.0.1", "localhost") else f"sc://{host}:{port}"
        self.extra_conf = dict(extra_conf or {})
        self._proc: subprocess.Popen | None = None

    def start(self, timeout_s: float = 300) -> None:
        jhome = java_home()
        check({
            "python": platform.python_version(),
            "java": java_version(jhome),
            "spark": pyspark.__version__,
            "delta": importlib.metadata.version("delta-spark"),
        })
        spark_home = Path(pyspark.__file__).parent
        conf = {
            **SPARK_CONF,
            "spark.driver.memory": load().simulator.driver_memory,
            "spark.connect.grpc.binding.port": str(self.port),
            "spark.connect.grpc.binding.address": self.host,
            "spark.sql.warehouse.dir": str(self.root / "warehouse"),
            **self.extra_conf,
        }
        cmd = [
            str(spark_home / "bin" / "spark-submit"),
            "--class", "org.apache.spark.sql.connect.service.SparkConnectServer",
            "--name", "delta-world-simulator",
            "--packages", f"io.delta:delta-connect-server_2.13:{PINS['delta']}",
        ]
        for key, value in conf.items():
            cmd += ["--conf", f"{key}={value}"]
        self.root.mkdir(parents=True, exist_ok=True)
        env = server_env(dict(os.environ), JAVA_HOME=str(jhome), SPARK_HOME=str(spark_home), SPARK_LOCAL_IP="127.0.0.1")
        with open(self.root / "server.log", "ab") as log:
            # The JVM runs in the simulator's own directory: a model's relative path write
            # (df.write.parquet("x")) resolves against it, not against whatever directory
            # started the simulator.
            self._proc = subprocess.Popen(
                cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=self.root
            )
        deadline = time.monotonic() + timeout_s
        while not self.healthy():
            if self._proc.poll() is not None:
                raise RuntimeError(f"server exited; see {self.root / 'server.log'}")
            if time.monotonic() > deadline:
                self.stop()
                raise TimeoutError(f"server not healthy after {timeout_s}s")
            time.sleep(1)
        spark = self.session()
        try:
            check({"spark": spark.sql("SELECT version()").first()[0]})
        finally:
            spark.stop()

    def session(self) -> SparkSession:
        """A new, isolated Spark Connect session."""
        return SparkSession.builder.remote(self.url).create()

    def healthy(self) -> bool:
        try:
            socket.create_connection(("127.0.0.1" if self.host == "localhost" else self.host, self.port), timeout=1).close()
            spark = self.session()
        except Exception:  # noqa: BLE001 - any failure to connect means not healthy yet
            return False
        try:
            return spark.sql("SELECT 1").first()[0] == 1
        except Exception:  # noqa: BLE001
            return False
        finally:
            spark.stop()

    def restart(self) -> None:
        """Kills the server and starts a new one on the same port. The catalog is in memory, so
        every episode's tables are gone with it: the warehouse is cleared, and episodes in
        flight fail and must be re-run."""
        self.stop()
        shutil.rmtree(self.root / "warehouse", ignore_errors=True)
        self.start()

    def supervise(self, stop: threading.Event, interval_s: float = 5.0, failures: int = 3) -> None:
        """Restarts the server whenever it has died or failed `failures` health checks in a row. Runs until `stop` is set; meant for a background thread."""
        failed = 0
        while not stop.wait(interval_s):
            dead = self._proc is None or self._proc.poll() is not None
            failed = 0 if not dead and self.healthy() else failed + 1
            if dead or failed >= failures:
                print(f"simulator unhealthy ({'exited' if dead else 'not answering'}); restarting", flush=True)
                self.restart()
                failed = 0

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            os.killpg(self._proc.pid, signal.SIGTERM)
            try:
                self._proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(self._proc.pid, signal.SIGKILL)
        self._proc = None
