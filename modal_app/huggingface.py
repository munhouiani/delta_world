"""Publishing the dataset and the weights. Needs `huggingface.namespace` and a write token.

    modal run -m modal_app.huggingface

New repositories start private unless `huggingface.private` is false.
"""

from pathlib import Path

import modal

from delta_world.hub import dataset_card, model_card
from delta_world.recipes import hf_dir, run_dir
from modal_app.common import RUNS, config, runs, secret, volumes, with_source

settings = config.huggingface
image = with_source(modal.Image.debian_slim(python_version=config.modal.python)
                    .uv_pip_install(f"huggingface_hub=={settings.hub_version}"))
app = modal.App("delta-world-huggingface", image=image)
token = secret(config.modal.secrets.huggingface)
TRACES = Path(RUNS) / config.sft.traces_file
DATASET = Path(RUNS) / config.sft.dataset_dir


def repo_id(name: str) -> str:
    if not settings.namespace:
        raise SystemExit("set huggingface.namespace in config.yaml")
    return f"{settings.namespace}/{name}"


@app.function(volumes=volumes, secrets=[token], timeout=settings.timeout_s)
def publish_dataset() -> str:
    from huggingface_hub import HfApi

    runs.reload()
    repo = repo_id(settings.dataset_repo)
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=settings.private, exist_ok=True)
    api.upload_file(path_or_fileobj=dataset_card(config).encode(), path_in_repo="README.md", repo_id=repo, repo_type="dataset")
    api.upload_file(path_or_fileobj=str(TRACES), path_in_repo="traces.jsonl", repo_id=repo, repo_type="dataset")
    api.upload_folder(folder_path=str(DATASET), path_in_repo="dataset", repo_id=repo, repo_type="dataset")
    return repo


@app.function(volumes=volumes, secrets=[token], timeout=settings.timeout_s)
def publish_model(name: str, run: str) -> str:
    from huggingface_hub import HfApi

    runs.reload()
    repo = repo_id(name)
    api = HfApi()
    api.create_repo(repo, private=settings.private, exist_ok=True)
    api.upload_file(path_or_fileobj=model_card(config, name, run).encode(), path_in_repo="README.md", repo_id=repo)
    api.upload_folder(folder_path=hf_dir(run), repo_id=repo, ignore_patterns=["README.md"])
    gguf = Path(run_dir(run)) / "gguf"
    if gguf.exists():
        api.upload_folder(folder_path=str(gguf), path_in_repo="gguf", repo_id=repo)
    return repo


@app.local_entrypoint()
def publish() -> None:
    print(publish_dataset.remote())
    for repo in publish_model.starmap(settings.models.items()):
        print(repo)
