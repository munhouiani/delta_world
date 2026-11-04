"""Python cells in a contained process, one per episode.

A cell is agent code. It runs in a child process (the episode's "kernel", like a notebook's),
which attaches to the episode's Spark Connect session by its session id, so temp views, the
current schema and confs are shared with the episode's SQL. The child:

- gets rlimits (CPU seconds, open files, file size, no core dumps; address space on Linux), a
  minimal environment with no credentials, and a scratch working directory;
- installs an audit hook after its imports that refuses process creation, signals, Python-level
  sockets and name lookups, ctypes, and file access outside the Python installation and its
  scratch directory. The Spark Connect channel is gRPC's C core, which the hook does not see.

The parent enforces a wall-clock timeout per cell and a resident-memory cap (polled, since
macOS ignores RLIMIT_AS). On either, it kills the child and cancels everything still running on
the episode's server session, so a hung or runaway job does not hold server capacity. The next
cell starts a fresh kernel; the observation says the earlier variables are gone.

The audit hook is defence in depth, not a boundary: hard containment (no network egress, a
memory ceiling) comes from the container the simulator runs in.

    python -I -m delta_world.simulator.kernel    # the child; configured over stdin
"""

import json
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from delta_world.simulator.base import ExecResult
from delta_world.simulator.names import Names


@dataclass(frozen=True)
class Limits:
    timeout_s: float  # wall clock per cell
    memory_mb: int  # resident memory of the kernel
    cpu_s: int  # CPU seconds over the kernel's life
    open_files: int
    file_mb: int  # largest file it may write
    startup_s: float


_PACKAGE_ROOT = Path(__file__).resolve().parents[2]  # the directory holding delta_world/
_BOOTSTRAP = ("import sys; sys.path.insert(0, {root!r}); from delta_world.simulator import kernel; "
              "kernel._main(int(sys.argv[1]))")
# Spark Connect keys server sessions by (user id, session id). The client takes the user id
# from $USER unless told, so every episode session names it, and the kernel can attach.
USER_ID = "delta-world"


def episode_url(url: str, session_id: str | None = None) -> str:
    """The Spark Connect URL for an episode's session: a new one, or `session_id` to attach."""
    return f"{url}/;user_id={USER_ID}" + (f";session_id={session_id}" if session_id else "")

RESTARTED = "[The Python kernel was restarted: variables from earlier cells are gone.]\n"


def _rss_mb(pid: int) -> float:
    """Resident memory of `pid`, without forking (a fork per poll upsets gRPC's fork handlers)."""
    try:
        if sys.platform.startswith("linux"):
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024
            return 0.0
        return _darwin_rss(pid) / 2**20
    except (OSError, ValueError):
        return 0.0


def _darwin_rss(pid: int) -> int:
    """The physical footprint: resident plus compressed memory. macOS compresses idle pages
    (a 100 GB run of one byte compresses away), so resident size alone undercounts."""
    import ctypes

    class RUsageInfoV2(ctypes.Structure):  # struct rusage_info_v2, <sys/resource.h>
        _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in (
            "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins",
            "wired_size", "resident_size", "phys_footprint", "proc_start_abstime",
            "proc_exit_abstime", "child_user_time", "child_system_time", "child_pkg_idle_wkups",
            "child_interrupt_wkups", "child_pageins", "child_elapsed_abstime", "diskio_bytesread",
            "diskio_byteswritten")]

    global _LIBPROC
    if _LIBPROC is None:
        _LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib")
    info = RUsageInfoV2()
    if _LIBPROC.proc_pid_rusage(pid, 2, ctypes.byref(info)) != 0:  # RUSAGE_INFO_V2
        return 0
    return info.phys_footprint


_LIBPROC = None


class CellKernel:
    """The parent's handle on one episode's kernel. Not thread-safe: one cell at a time, as
    tool calls within an episode are sequential."""

    def __init__(self, url: str, session: Any, names: Names, limits: Limits):
        self.url, self.session, self.names, self.limits = url, session, names, limits
        self._proc: subprocess.Popen | None = None
        self._responses: Any = None
        self._buffer = b""
        self._scratch: Path | None = None
        self._restarted = False

    # -- lifecycle --------------------------------------------------------------------------

    def _start(self) -> None:
        self._scratch = Path(tempfile.mkdtemp(prefix="dw-kernel-"))
        read_fd, write_fd = os.pipe()
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self._scratch), "TMPDIR": str(self._scratch),
               "LANG": "C.UTF-8", "TZ": "Etc/UTC", "PYTHONDONTWRITEBYTECODE": "1"}
        with open(self._scratch / "stderr.log", "wb") as stderr:
            # No preexec_fn (unsafe with the tool server's threads): the child sets its own
            # rlimits before importing anything, then the audit hook forbids changing them.
            self._proc = subprocess.Popen(
                # Isolated mode ignores PYTHONPATH, so the package's own location is put on the
                # path explicitly: on Modal it is a source directory, not an installed package.
                [sys.executable, "-I", "-c", _BOOTSTRAP.format(root=str(_PACKAGE_ROOT)), str(write_fd)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr,
                pass_fds=(write_fd,), env=env, cwd=self._scratch, start_new_session=True,
            )
        os.close(write_fd)
        self._responses, self._buffer = read_fd, b""
        config = {"url": self.url, "session_id": self.session.session_id, "scratch": str(self._scratch),
                  "names": [self.names.schema, self.names.physical_schema, self.names.physical_catalog],
                  "limits": asdict(self.limits)}
        self._send(config)
        ready = self._receive("ready", self.limits.startup_s)
        if not isinstance(ready, dict) or not ready.get("ok"):
            detail = (self._scratch / "stderr.log").read_text(errors="replace")[-2000:]
            self.close()
            raise RuntimeError(f"kernel failed to start: {ready}\n{detail}")

    def close(self) -> None:
        """Kills the kernel, if any. The episode's server session stays open."""
        if self._proc is not None:
            try:
                os.killpg(self._proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self._proc.wait()
            self._proc = None
        if self._responses is not None:
            os.close(self._responses)
            self._responses = None
        if self._scratch is not None:
            shutil.rmtree(self._scratch, ignore_errors=True)
            self._scratch = None

    # -- protocol -----------------------------------------------------------------------------

    def _send(self, message: dict) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write((json.dumps(message) + "\n").encode())
        self._proc.stdin.flush()

    def _receive(self, nonce: str, timeout: float) -> dict | str:
        """The response tagged `nonce`, or why there is none: "timeout", "memory" or "died".
        Lines without the nonce (written by the cell to the response pipe) are ignored."""
        assert self._proc is not None
        deadline = time.monotonic() + timeout
        next_poll = 0.0
        while True:
            while b"\n" in self._buffer:
                line, self._buffer = self._buffer.split(b"\n", 1)
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                if isinstance(message, dict) and message.get("nonce") == nonce:
                    return message
            now = time.monotonic()
            if now >= deadline:
                return "timeout"
            if now >= next_poll:
                if _rss_mb(self._proc.pid) > self.limits.memory_mb:
                    return "memory"
                next_poll = now + 0.2
            ready, _, _ = select.select([self._responses], [], [], min(0.2, deadline - now))
            if ready:
                chunk = os.read(self._responses, 1 << 16)
                if not chunk:
                    self._proc.wait()
                    return "died"
                self._buffer += chunk
                if len(self._buffer) > 64 * 2**20:
                    return "memory"

    # -- cells --------------------------------------------------------------------------------

    def run(self, code: str) -> ExecResult:
        prefix = ""
        if self._proc is None:
            self._start()
            prefix, self._restarted = (RESTARTED if self._restarted else ""), False
        nonce = uuid.uuid4().hex
        self._send({"nonce": nonce, "code": code})
        response = self._receive(nonce, self.limits.timeout_s)
        if isinstance(response, dict):
            response.pop("nonce")
            result = ExecResult(**response)
            return ExecResult(**{**asdict(result), "payload": prefix + result.payload}) if prefix else result
        signum = self._proc.returncode if response == "died" else None
        self.close()
        self.cancel_server_work()
        self._restarted = True
        message = {
            "timeout": f"Execution was cancelled after {self.limits.timeout_s:g} seconds.",
            "memory": f"The Python kernel exceeded its {self.limits.memory_mb} MB memory limit and was stopped.",
            "died": f"The Python kernel exited unexpectedly (status {signum}).",
        }[response]
        error_class = {"timeout": "CELL_TIMEOUT", "memory": "CELL_MEMORY_LIMIT", "died": "CELL_KERNEL_DIED"}[response]
        return ExecResult(ok=False, payload=prefix + message, error_class=error_class, error_message=message)

    def cancel_server_work(self) -> None:
        """Server-side cancellation of everything running on the episode's session."""
        try:
            self.session.interruptAll()
        except Exception:  # noqa: BLE001, S110 - best effort; the session may be gone
            pass


# -- the child --------------------------------------------------------------------------------

_BLOCKED = {
    "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty", "os.kill",
    "os.killpg", "signal.pthread_kill", "subprocess.Popen", "pty.spawn", "resource.setrlimit",
    "socket.__new__", "socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg",
    "socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr",
    "ctypes.dlopen", "ctypes.dlsym", "ctypes.call_function", "ctypes.cdata",
    "sys.addaudithook", "sys.settrace", "sys.setprofile", "webbrowser.open", "urllib.Request",
    "http.client.connect", "ftplib.connect", "smtplib.connect", "imaplib.open", "poplib.connect",
    "os.chroot", "os.setuid", "os.setgid",
}
_PATH_EVENTS = {  # event -> index of the path argument; writes need the scratch directory
    "os.listdir": (0, False), "os.scandir": (0, False), "glob.glob": (0, False),
    "os.remove": (0, True), "os.rmdir": (0, True), "os.mkdir": (0, True), "os.rename": (0, True),
    "os.chmod": (0, True), "os.chown": (0, True), "os.symlink": (1, True), "os.link": (1, True),
    "os.truncate": (0, True), "os.utime": (0, True), "os.chdir": (0, False),
    "shutil.rmtree": (0, True), "shutil.copyfile": (1, True), "shutil.move": (1, True),
}
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


def _guard(scratch: str) -> None:
    """Installs the audit hook. Reads are allowed under the Python installation and system
    zoneinfo, writes only under `scratch`."""
    readable = tuple({os.path.realpath(p) + os.sep for p in
                      (sys.prefix, sys.base_prefix, sys.exec_prefix, scratch, "/usr/share/zoneinfo")})
    readable_files = {"/dev/null", "/dev/urandom", "/etc/localtime", os.path.realpath("/etc/localtime")}
    writable = os.path.realpath(scratch) + os.sep

    def allowed(path: Any, write: bool) -> bool:
        if isinstance(path, int):
            return True  # an already-open descriptor
        if path is None:
            return not write
        real = os.path.realpath(os.fsdecode(path))
        if write:
            return (real + os.sep).startswith(writable)
        return real in readable_files or any((real + os.sep).startswith(root) for root in readable)

    def hook(event: str, args: tuple) -> None:
        if event in _BLOCKED or event.startswith("ctypes."):
            raise PermissionError(f"{event} is not allowed here")
        if event == "open":
            path, mode, flags = (args + (None, None, 0))[:3]
            write = bool(flags & _WRITE_FLAGS) or (isinstance(mode, str) and any(c in mode for c in "wax+"))
            if not allowed(path, write):
                raise PermissionError(f"access to {path!r} is not allowed here")
        elif event in _PATH_EVENTS:
            index, write = _PATH_EVENTS[event]
            if len(args) > index and not allowed(args[index], write):
                raise PermissionError(f"access to {args[index]!r} is not allowed here")

    sys.addaudithook(hook)


def _contain(limits: Limits) -> None:
    import resource

    def cap(kind: int, value: int) -> None:
        try:
            resource.setrlimit(kind, (value, value))
        except (ValueError, OSError):
            pass  # not supported here (RLIMIT_AS on macOS); the parent polls memory instead

    cap(resource.RLIMIT_CPU, limits.cpu_s)
    cap(resource.RLIMIT_NOFILE, limits.open_files)
    cap(resource.RLIMIT_FSIZE, limits.file_mb * 2**20)
    cap(resource.RLIMIT_CORE, 0)
    if sys.platform.startswith("linux"):
        cap(resource.RLIMIT_AS, 4 * limits.memory_mb * 2**20)  # address space, well above RSS


def _main(response_fd: int) -> None:
    out = os.fdopen(response_fd, "w")
    config = json.loads(sys.stdin.readline())
    _contain(Limits(**config["limits"]))
    try:
        from pyspark.sql import SparkSession

        from delta_world.simulator.execute import run_cell
        from delta_world.simulator.shim import GUARD

        session = SparkSession.builder.remote(episode_url(config["url"], config["session_id"])).create()
        names = Names(*config["names"])
        # Warm the lazy imports a cell uses, before the guard makes them slower to load.
        warm = run_cell(session, names, "spark.range(1).count(); spark.sql('SELECT 1 AS a').collect(); "
                                        "spark.range(1).toPandas(); spark.range(1).toArrow()", guard=GUARD)
        if not warm.ok:
            raise RuntimeError(warm.error_message)
    except Exception as e:  # noqa: BLE001
        out.write(json.dumps({"nonce": "ready", "ok": False, "error": repr(e)}) + "\n")
        out.flush()
        return
    os.chdir(config["scratch"])
    _guard(config["scratch"])
    out.write(json.dumps({"nonce": "ready", "ok": True}) + "\n")
    out.flush()
    namespace: dict = {}  # the cells' variables, kept across cells
    for line in sys.stdin:
        request = json.loads(line)
        result = run_cell(session, names, request["code"], namespace, guard=GUARD)
        out.write(json.dumps({"nonce": request["nonce"], **asdict(result)}, default=str) + "\n")
        out.flush()
    os._exit(0)  # never session.stop(): that would release the episode's server session


if __name__ == "__main__":
    _main(int(sys.argv[1]))
