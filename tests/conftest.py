import os
import uuid
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def spark_url():
    """One simulator for the whole test session; starting one takes ~25 s."""
    pytest.importorskip("pyspark")
    from delta_world.simulator.server import SimulatorServer, free_port

    server = SimulatorServer(Path(os.environ.get("TMPDIR", "/tmp")) / f"sim-{uuid.uuid4().hex[:8]}", free_port())
    server.start()
    yield server.url
    server.stop()


@pytest.fixture(scope="session")
def local(spark_url):
    from delta_world.simulator.local import LocalBackend

    return LocalBackend(spark_url)


def episode(backend, instance, act) -> float:
    """Sets up `instance`, runs `act(backend, h)` as the agent, and returns the verdict."""
    h = backend.open_episode(uuid.uuid4().hex[:12], instance.schema)
    try:
        state = instance.setup(backend, h)
        act(backend, h)
        return float(instance.verifier(backend, h, state))
    finally:
        backend.close_episode(h)
