"""Step 1: Claude's demonstrations on the simulator. Resumes from the episodes already on the volume.

    modal run -m modal_app.teacher [--limit 2]
"""

import subprocess
import sys
from pathlib import Path

import modal

from modal_app.common import RUNS, committing, config, runs, secret, simulator_image, start_simulator, volumes

settings = config.teacher
TRACES = Path(RUNS) / config.sft.traces_file
app = modal.App("delta-world-teacher", image=simulator_image("teacher"))


@app.function(cpu=settings.cpu, memory=settings.memory_mb, timeout=settings.timeout_s, volumes=volumes,
              secrets=[secret(config.modal.secrets.anthropic)])
def traces(limit: int = 0) -> None:
    server = start_simulator()
    try:
        with committing(runs):
            subprocess.run([sys.executable, "-m", "delta_world.sft.teacher", "--out", str(TRACES), "--spark-url", server.url,
                            *(["--limit", str(limit)] if limit else [])], check=True)
    finally:
        server.stop()

