"""Start the local Spark Connect + Delta Connect simulator and keep it up until interrupted.

    uv run python scripts/serve_simulator.py

Episodes (tasks/taskset.py) and the tool server (simulator/tools.py) connect to it at
`simulator.url`; one warm server serves every episode, and is restarted if it dies.
"""

import argparse
import signal
import threading
from pathlib import Path

from delta_world.config import load
from delta_world.simulator.server import SimulatorServer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    settings = load().simulator
    parser.add_argument("--port", type=int, default=settings.port)
    parser.add_argument("--root", type=Path, default=Path(settings.root))
    args = parser.parse_args()
    # sigwait only receives blocked signals; unblocked, SIGTERM would kill this process before
    # `finally` runs and orphan the JVM, which runs in its own session.
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
    server = SimulatorServer(args.root, args.port)
    server.start()
    print(f"simulator ready at {server.url} (logs: {args.root / 'server.log'})", flush=True)
    stop = threading.Event()
    supervisor = threading.Thread(target=server.supervise, args=(stop,), daemon=True)
    supervisor.start()  # restarts the server if it dies
    try:
        signal.sigwait({signal.SIGINT, signal.SIGTERM})
    finally:
        stop.set()
        supervisor.join()
        server.stop()


if __name__ == "__main__":
    main()
