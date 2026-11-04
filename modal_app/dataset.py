"""Steps 1 and 2 without Claude: demonstrations from Hugging Face, or the dataset built from traces.

    modal run -m modal_app.dataset::fetch     # traces and dataset from Hugging Face, onto the volume
    modal run -m modal_app.dataset::build     # the dataset, from the traces on the volume
"""

import shutil
from pathlib import Path

import modal

from modal_app.common import RUNS, config, runs, simulator_image, volumes

settings = config.huggingface
TRACES = Path(RUNS) / config.sft.traces_file
DATASET = Path(RUNS) / config.sft.dataset_dir
app = modal.App("delta-world-dataset", image=simulator_image("rl"))


@app.function(cpu=2, timeout=settings.timeout_s, volumes=volumes)
def fetch() -> None:
    from huggingface_hub import snapshot_download

    if not settings.namespace:
        raise SystemExit("set huggingface.namespace in config.yaml")
    source = Path(snapshot_download(f"{settings.namespace}/{settings.dataset_repo}", repo_type="dataset"))
    TRACES.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(source / "traces.jsonl", TRACES)
    shutil.copytree(source / "dataset", DATASET, dirs_exist_ok=True)
    runs.commit()


@app.function(cpu=2, timeout=600, volumes=volumes)
def build() -> None:
    from delta_world.sft.dataset import build as build_dataset

    runs.reload()
    print(build_dataset(TRACES, DATASET))
    runs.commit()
