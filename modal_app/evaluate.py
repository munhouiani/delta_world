"""Step 5: a served model on the frozen splits, each split in its own CPU container with its own
simulator. Results land in <evaluation.output_dir>/<prefix>-<split>/.

    modal run -m modal_app.evaluate --model <served name> --base-url <url>/v1 --prefix <run>
"""

import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import modal

from modal_app.common import HF_CACHE, config, hf_cache, secret, simulator_image, start_simulator

settings = config.evaluation
app = modal.App("delta-world-evaluate", image=simulator_image())


@app.function(cpu=settings.cpu, memory=settings.memory_mb, timeout=settings.timeout_s, volumes={HF_CACHE: hf_cache},
              secrets=[secret(config.modal.secrets.service)])
def evaluate(argv: list[str], name: str) -> tuple[int, str, bytes]:
    """One `run_eval` against a fresh simulator: its exit code, the tail of its output, and its
    output directory as a gzipped tar."""
    server = start_simulator()
    try:
        proc = subprocess.run([sys.executable, "-m", "delta_world.evaluation.run_eval", *argv, "--spark-url", server.url,
                               "--out", "/tmp/eval", "--name", name], cwd="/root", capture_output=True, text=True,
                              check=False)
    finally:
        server.stop()
    buf = io.BytesIO()
    if Path(f"/tmp/eval/{name}").exists():
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            tar.add(f"/tmp/eval/{name}", arcname=name)
    return proc.returncode, (proc.stdout + proc.stderr)[-4000:], buf.getvalue()


@app.local_entrypoint()
def main(model: str, base_url: str, prefix: str) -> None:
    out = Path(settings.output_dir)
    jobs = []
    for split in settings.splits:
        name = f"{prefix}-{split}"
        argv = ["--model", model, "--base-url", base_url, "--api-key-var", "DW_SERVICE_TOKEN", "--split", split]
        jobs.append((name, evaluate.spawn(argv, name)))
    failed = False
    for name, call in jobs:
        code, tail, blob = call.get()
        target = out / name
        if blob:
            shutil.rmtree(target, ignore_errors=True)
            out.mkdir(parents=True, exist_ok=True)
            with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
                tar.extractall(out, filter="data")
        if code == 0 and (target / "summary.json").exists():
            summary = json.loads((target / "summary.json").read_text())
            print(name, json.dumps({"pass@1": summary["overall"]["pass@1"], "errored": summary["errored_rollouts"],
                                    "by_family": {f: b["pass@1"] for f, b in summary["by_family"].items()}}))
        else:
            failed = True
            print(name, f"FAILED (exit {code})\n{tail}")
    if failed:
        raise SystemExit(1)
