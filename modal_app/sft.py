"""Step 3: S0, the policy every arm starts from. Also converts any run's checkpoint to Hugging Face.

    modal run -m modal_app.sft::check      # CPU: the overrides parse and the dataset loads
    modal run -m modal_app.sft::train
    modal run -m modal_app.sft::convert --run sft-d25
"""

import glob
import os
import re
import shutil
import subprocess

import modal

from delta_world.recipes import logging, paths, run_dir, sft_overrides
from modal_app.common import NEMO_RL, RUNS, WORKER_VENV, committing, config, nemo_image, runs, tracking_secrets, volumes

settings = config.sft
app = modal.App("delta-world-sft", image=nemo_image())

CHECK = """
import sys
from omegaconf import OmegaConf
from nemo_rl.utils.config import load_config, parse_hydra_overrides, register_omegaconf_resolvers
from nemo_rl.data.datasets.response_datasets.oai_format_dataset import OpenAIFormatDataset
register_omegaconf_resolvers()
config = parse_hydra_overrides(load_config(sys.argv[1]), sys.argv[3:])
print(OmegaConf.to_yaml(config.data))
data = OpenAIFormatDataset(data_path=sys.argv[2], use_preserving_dataset=True, tool_key='tools')
row = data.dataset[0]
print('rows', len(data.dataset), 'keys', sorted(row), 'messages', len(row['messages']))
"""


@app.function(cpu=2, volumes=volumes, timeout=600)
def check() -> None:
    train_file = f"{RUNS}/{settings.dataset_dir}/train.jsonl"
    subprocess.run(["uv", "run", "python", "-c", CHECK, settings.nemo_config, train_file, *sft_overrides(config)],
                   check=True, cwd=NEMO_RL)


@app.function(gpu=f"{settings.gpu}:{settings.gpus}", volumes=volumes, secrets=tracking_secrets(), timeout=settings.timeout_s)
def train() -> None:
    cmd = ["uv", "run", "python", "examples/run_sft.py", "--config", settings.nemo_config, *sft_overrides(config),
           *paths(settings.run), *logging(config, settings.run, "sft", ["framework:nemo-rl", "stage:sft"])]
    with committing(runs):
        subprocess.run(cmd, check=True, cwd=NEMO_RL, env=dict(os.environ))


@app.function(gpu=config.rl.convert_gpu, volumes=volumes, timeout=config.rl.convert_timeout_s)
def convert(run: str, step: int = 0, out: str = "hf") -> str:
    """A step's Megatron checkpoint as a Hugging Face model at <run>/<out>. Step 0 means the newest."""
    runs.reload()
    root = f"{run_dir(run)}/ckpt"
    steps = sorted(int(m.group(1)) for d in glob.glob(f"{root}/step_*") if (m := re.search(r"step_(\d+)$", d)))
    chosen = step or steps[-1]
    weights = max(glob.glob(f"{root}/step_{chosen}/policy/weights/iter_*"))
    target = f"{run_dir(run)}/{out}"
    shutil.rmtree(target, ignore_errors=True)  # a partial conversion must not block a retry
    # The model's generation_config.json sets top_p without do_sample, which current transformers
    # refuses to save strictly; save it as is (it is metadata for vLLM).
    wrapper = ("import runpy, sys; from transformers import GenerationConfig as G; v = G.validate; "
               "G.validate = lambda self, strict=False: v(self, strict=False); sys.argv = sys.argv[1:]; "
               "runpy.run_path(sys.argv[0], run_name='__main__')")
    # Megatron-Bridge lives in the Megatron worker's venv, not the base environment.
    subprocess.run([f"{WORKER_VENV}/bin/python", "-c", wrapper, "examples/converters/convert_megatron_to_hf.py",
                    "--config", f"{root}/step_{chosen}/config.yaml", "--megatron-ckpt-path", weights,
                    "--hf-ckpt-path", target], check=True, cwd=NEMO_RL, env={**os.environ, "PYTHONPATH": NEMO_RL})
    runs.commit()
    return f"step {chosen} of {steps} -> {target}"
