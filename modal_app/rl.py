"""Step 4: GRPO and ECHO from S0. Each arm talks to its own episode service.

    modal run -m modal_app.rl::check --service-url <url>   # CPU, before any GPU is rented
    modal run -m modal_app.rl::train --arm echo-020 --service-url <url>
"""

import glob
import os
import subprocess

import modal

from delta_world.recipes import grpo_overrides, hf_dir, logging, paths
from modal_app.common import (
    NEMO_RL,
    WORKER_VENV,
    committing,
    config,
    nemo_image,
    runs,
    secret,
    tracking_secrets,
    volumes,
)

settings = config.rl
app = modal.App("delta-world-rl", image=nemo_image())
service_secret = secret(config.modal.secrets.service)

CHECK = """
import os, sys
from omegaconf import OmegaConf
from nemo_rl.utils.config import load_config, parse_hydra_overrides, register_omegaconf_resolvers
from delta_world.rl.train_grpo import datums
register_omegaconf_resolvers()
config = parse_hydra_overrides(load_config(sys.argv[1]), sys.argv[3:])
print(OmegaConf.to_yaml({k: config[k] for k in ("grpo", "loss_fn")}))
for d in datums(sys.argv[2], os.environ["DW_SERVICE_TOKEN"], 2, 0):
    print("datum", d["extra_env_info"]["family"], d["length"])
"""


@app.function(cpu=2, volumes=volumes, secrets=[service_secret], timeout=900)
def check(service_url: str) -> None:
    """The config parses, S0 is on the volume, the worker hook is installed, the service answers."""
    start = hf_dir(config.sft.run)
    assert os.path.exists(f"{start}/config.json"), f"no converted checkpoint at {start}"
    assert glob.glob(f"{WORKER_VENV}/lib/python3*/site-packages/delta_world_echo.pth"), "no ECHO hook"
    subprocess.run(["uv", "run", "python", "-c", CHECK, settings.nemo_config, service_url, *grpo_overrides(config)],
                   check=True, cwd=NEMO_RL)


@app.function(gpu=f"{settings.gpu}:{settings.gpus}", volumes=volumes, secrets=[service_secret, *tracking_secrets()],
              timeout=settings.timeout_s)
def train(arm: str, service_url: str) -> None:
    ce_weight = settings.arms[arm].ce_weight
    tags = ["framework:nemo-rl", f"arm:{arm}", f"ce_weight:{ce_weight}", f"seed:{settings.seed}"]
    cmd = ["uv", "run", "python", "-m", "delta_world.rl.train_grpo", "--config", settings.nemo_config,
           "--service-url", service_url, "--ce-weight", str(ce_weight),
           "--concurrency", str(settings.concurrent_episode_steps),
           *grpo_overrides(config), *paths(arm), *logging(config, arm, "rl", tags)]
    with committing(runs):
        subprocess.run(cmd, check=True, cwd=NEMO_RL, env=dict(os.environ))
