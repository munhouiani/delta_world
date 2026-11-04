"""The simulator and its HTTP adapter in one CPU container, for training (delta_world/rl/service.py).

Episode state lives in this container's memory, so it must be the only one: it is sized rather
than scaled out. scripts/run.py deploys one per arm, under `DW_SERVICE_APP`, and stops it afterwards.
"""

import os
import subprocess
import time
from pathlib import Path

import modal

from modal_app.common import HF_CACHE, config, hf_cache, secret, simulator_image

settings = config.episode_service
app = modal.App(os.environ.get("DW_SERVICE_APP", settings.app), image=simulator_image("rl"))


@app.function(cpu=settings.cpu, memory=settings.memory_mb, max_containers=1, timeout=settings.timeout_s,
              scaledown_window=settings.scaledown_s, secrets=[secret(config.modal.secrets.service)],
              volumes={HF_CACHE: hf_cache})
@modal.concurrent(max_inputs=settings.max_concurrent_requests)
@modal.web_server(settings.port, startup_timeout=settings.startup_timeout_s)
def serve() -> None:
    from concurrent.futures import ThreadPoolExecutor

    from delta_world.simulator.server import SimulatorServer

    servers = [SimulatorServer(Path(f"/tmp/sim{i}"), config.simulator.port + i) for i in range(settings.simulators)]
    with ThreadPoolExecutor(len(servers)) as pool:
        list(pool.map(lambda server: server.start(), servers))
    env = {**os.environ, "DW_SPARK_URL": ",".join(server.url for server in servers)}
    subprocess.Popen(["uvicorn", "delta_world.rl.service:app", "--host", "0.0.0.0", "--port", str(settings.port),
                      "--timeout-keep-alive", "120"], env=env)
    time.sleep(1)
