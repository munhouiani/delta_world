"""What every Modal app shares. Each image carries the package and the resolved config, so a
container sees the settings the run was launched with (delta_world/config.py)."""

import contextlib
import threading
from pathlib import Path

import modal

from delta_world.config import as_json, load

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "/work/src"  # where the package lives in every image
RUNS, HF_CACHE = "/runs", "/hf"  # volume mounts
NEMO_RL = "/opt/nemo-rl"
WORKER_VENV = "/opt/ray_venvs/nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker"

config = load()
runs = modal.Volume.from_name(config.modal.volumes.runs, create_if_missing=True)
hf_cache = modal.Volume.from_name(config.modal.volumes.hf_cache, create_if_missing=True)
volumes = {RUNS: runs, HF_CACHE: hf_cache}


def secret(name: str) -> modal.Secret:
    return modal.Secret.from_name(name)


def tracking_secrets() -> list[modal.Secret]:
    return [secret(config.modal.secrets.wandb)] if config.tracking.enabled else []


def with_source(image: modal.Image) -> modal.Image:
    """Adds the package and the config. The whole directory: `add_local_python_source` would drop
    its data files."""
    return (image.add_local_dir(ROOT / "src" / "delta_world", f"{SOURCE}/delta_world", copy=True,
                                ignore=["**/__pycache__"])
            .env({"PYTHONPATH": SOURCE, "HF_HOME": HF_CACHE, "DW_CONFIG_JSON": as_json(config)}))


def simulator_image(*extras: str) -> modal.Image:
    """Python, Java and the simulator's stack, with Delta Connect's jars in the image."""
    fetch_jars = ("python -c \"from pathlib import Path; from delta_world.config import load; "
                  "from delta_world.simulator.server import SimulatorServer as S; "
                  "s = S(Path('/tmp/warm'), load().simulator.port); s.start(); s.stop()\"")
    base = (modal.Image.debian_slim(python_version=config.modal.python)
            .apt_install("openjdk-17-jre-headless", "git", "procps")
            .env({"JAVA_HOME": config.modal.java_home})
            .uv_sync(str(ROOT), extras=["sim", *extras]))
    return with_source(base).run_commands(fetch_jars)


def nemo_image() -> modal.Image:
    """NeMo RL's image, with ECHO's start-up hook in the Megatron workers' venv. The hook is idle
    unless DW_ECHO=1."""
    hook = (f"printf '{SOURCE}\\nimport delta_world.rl.echo_hook\\n' > "
            f"$(ls -d {WORKER_VENV}/lib/python3*/site-packages)/delta_world_echo.pth")
    return with_source(modal.Image.from_registry(config.modal.nemo_rl_image).run_commands(hook))


def vllm_image(**env: str) -> modal.Image:
    base = (modal.Image.debian_slim(python_version=config.modal.python)
            .uv_pip_install(f"vllm=={config.vllm.version}")
            .env({"VLLM_USE_FLASHINFER_SAMPLER": "0", **env}))
    return with_source(base)


def start_simulator(root: str = "/tmp/sim"):
    from delta_world.simulator.server import SimulatorServer

    server = SimulatorServer(Path(root), config.simulator.port)
    server.start()
    return server


@contextlib.contextmanager
def committing(volume: modal.Volume, every_s: int = 60):
    """Commits `volume` periodically and at the end, so a preempted run keeps its checkpoints."""
    stop = threading.Event()

    def loop() -> None:
        while not stop.wait(every_s):
            volume.commit()

    threading.Thread(target=loop, daemon=True).start()
    try:
        yield
    finally:
        stop.set()
        volume.commit()
