"""Step 6: a run's Hugging Face checkpoint as a BF16 GGUF, for llama.cpp.

    modal run -m modal_app.gguf::convert --run sft-d25

Writes <file_stem>-<run>-bf16.gguf to <run>/gguf on the runs volume.

NeMo RL's conversion writes `tokenizer_config.json` in transformers v5's format, which the
converter's pinned transformers cannot load, so the checkpoint is staged with the base model's
tokenizer config. `tokenizer.json` and `chat_template.jinja` are byte-identical to the base model's.
The config's embedded chat template is dropped, so `chat_template.jinja` is the only one.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import modal

from delta_world.recipes import hf_dir, run_dir
from modal_app.common import config, runs, volumes, with_source

settings = config.gguf
LLAMA = "/llama"
image = with_source(
    modal.Image.debian_slim(python_version=config.modal.python)
    .apt_install("git")
    .run_commands(
        f"git init {LLAMA} && cd {LLAMA} && git remote add origin https://github.com/ggml-org/llama.cpp "
        f"&& git fetch --depth 1 origin {settings.llama_cpp_commit} && git checkout FETCH_HEAD",
        f"pip install -r {LLAMA}/requirements/requirements-convert_hf_to_gguf.txt huggingface_hub",
    ))
app = modal.App("delta-world-gguf", image=image)


def stage(run: str, target: Path) -> None:
    from huggingface_hub import hf_hub_download

    target.mkdir(parents=True)
    for item in Path(hf_dir(run)).iterdir():
        (target / item.name).symlink_to(item)
    (target / "tokenizer_config.json").unlink()
    base = config.model.base
    tokenizer = json.loads(Path(hf_hub_download(base, "tokenizer_config.json")).read_text())
    tokenizer.pop("chat_template", None)
    (target / "tokenizer_config.json").write_text(json.dumps(tokenizer, indent=2))
    shutil.copy(hf_hub_download(base, "special_tokens_map.json"), target / "special_tokens_map.json")


@app.function(cpu=settings.cpu, memory=settings.memory_mb, timeout=settings.timeout_s, volumes=volumes)
def convert(run: str, out: str = "gguf") -> str:
    runs.reload()
    staged = Path("/tmp/staged")
    stage(run, staged)
    directory = Path(run_dir(run)) / out
    directory.mkdir(parents=True, exist_ok=True)
    full = directory / f"{settings.file_stem}-{run}-bf16.gguf"
    subprocess.run(["python", f"{LLAMA}/convert_hf_to_gguf.py", str(staged), "--outtype", "bf16", "--outfile", str(full),
                    "--model-name", f"{settings.file_stem}-{run}"],  # else it is named after the staging folder
                   check=True, env=dict(os.environ))
    runs.commit()
    return str(full)
