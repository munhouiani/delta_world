"""The pipeline, from config.yaml to trained weights. Every step runs on Modal.

    uv run python scripts/run.py all                              # data through gguf, in order
    uv run python scripts/run.py train echo-020                   # one step, one arm
    uv run python scripts/run.py train echo-020 --set rl.steps=2  # any setting, for this run
    uv run python scripts/run.py all --dry-run                    # print the commands

Steps:
    data             the demonstrations: fetched from Hugging Face when `huggingface.namespace` is
                     set, otherwise generated with Claude (needs the anthropic secret)
    sft              S0: fine-tunes the base model and converts the checkpoint
    train [arm...]   GRPO and ECHO from S0, each with its own episode service
    evaluate [run...] each run on the frozen splits, behind its own vLLM server
    observation-ce [run...]   held-out observation CE, from the evaluations' dev rollouts
    gguf [run...]    a BF16 GGUF of each run, for llama.cpp
    download [run...]   optional: each run's Hugging Face weights and GGUF, to `modal.download_dir`
    publish          optional: the dataset and every model to Hugging Face

`--set` values reach every container: they travel in the config baked into each image. Training
resumes: a re-run picks up each arm's newest checkpoint. Parallel steps log to data/logs/.
"""

import argparse
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from delta_world.config import Config, as_json, override, parse, read
from delta_world.recipes import hf_dir, volume_path

LOGS = Path("data/logs")


def web_url(app: str) -> str:
    import modal

    return modal.Function.from_name(app, "serve").get_web_url()


def wait_healthy(url: str, timeout_s: int) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=170) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass  # a cold start: Modal answers slow requests with a redirect, then an error
        if time.monotonic() > deadline:
            raise TimeoutError(f"{url} not healthy after {timeout_s} s")
        time.sleep(10)


class Pipeline:
    def __init__(self, config: Config, dry_run: bool):
        self.config, self.dry_run = config, dry_run
        self.env = {**os.environ, "DW_CONFIG_JSON": as_json(config)}

    def modal(self, *args: str, env: dict | None = None, log: str | None = None) -> None:
        cmd = [sys.executable, "-m", "modal", *args]
        print("+", *(f"{k}={v}" for k, v in (env or {}).items()), "modal", *args, flush=True)
        if self.dry_run:
            return
        environment = {**self.env, **(env or {})}
        if log is None:
            subprocess.run(cmd, check=True, env=environment)
            return
        LOGS.mkdir(parents=True, exist_ok=True)
        with open(LOGS / f"{log}.log", "a") as out:
            subprocess.run(cmd, check=True, env=environment, stdout=out, stderr=subprocess.STDOUT)

    def stop(self, app: str) -> None:
        print("+ modal app stop", app, flush=True)
        if not self.dry_run:
            subprocess.run([sys.executable, "-m", "modal", "app", "stop", app, "--yes"], env=self.env, check=False)

    def parallel(self, step, names: list[str]) -> None:
        with ThreadPoolExecutor(max(len(names), 1)) as pool:
            for result in [pool.submit(step, name) for name in names]:
                result.result()

    def url(self, app: str, timeout_s: int) -> str:
        if self.dry_run:
            return f"https://{app}.example"
        url = web_url(app)
        wait_healthy(url, timeout_s)
        return url

    # -- steps ------------------------------------------------------------------------------------

    def data(self) -> None:
        if self.config.huggingface.namespace:
            self.modal("run", "-m", "modal_app.dataset::fetch")
        else:
            self.modal("run", "-m", "modal_app.teacher")
            self.modal("run", "-m", "modal_app.dataset::build")

    def sft(self) -> None:
        self.modal("run", "-m", "modal_app.sft::check")
        self.modal("run", "-m", "modal_app.sft::train")
        self.modal("run", "-m", "modal_app.sft::convert", "--run", self.config.sft.run)

    def train_arm(self, arm: str) -> None:
        settings = self.config.episode_service
        service = f"{settings.app}-{arm}"
        self.modal("deploy", "-m", "modal_app.service", env={"DW_SERVICE_APP": service}, log=arm)
        try:
            url = self.url(service, settings.health_timeout_s)
            self.modal("run", "-m", "modal_app.rl::check", "--service-url", url, log=arm)
            self.modal("run", "-m", "modal_app.rl::train", "--arm", arm, "--service-url", url, log=arm)
        finally:
            self.stop(service)
        self.modal("run", "-m", "modal_app.sft::convert", "--run", arm, log=arm)

    def train(self, arms: list[str]) -> None:
        self.parallel(self.train_arm, arms or list(self.config.rl.arms))

    def evaluate_run(self, run: str) -> None:
        settings = self.config.vllm
        app = f"{settings.app}-{run}"
        env = {"DW_VLLM_APP": app, "DW_VLLM_MODEL": hf_dir(run), "DW_VLLM_NAME": run}
        self.modal("deploy", "-m", "modal_app.vllm", env=env, log=f"evaluate-{run}")
        try:
            url = self.url(app, settings.health_timeout_s)
            self.modal("run", "-m", "modal_app.evaluate", "--model", run, "--base-url", f"{url}/v1", "--prefix", run,
                       log=f"evaluate-{run}")
        finally:
            self.stop(app)

    def runs(self) -> list[str]:
        return [self.config.sft.run, *self.config.rl.arms]

    def evaluate(self, runs: list[str]) -> None:
        self.parallel(self.evaluate_run, runs or self.runs())

    def observation_ce(self, runs: list[str]) -> None:
        self.modal("run", "-m", "modal_app.observation_ce", "--models", ",".join(runs or self.runs()))

    def gguf(self, runs: list[str]) -> None:
        for run in runs or self.runs():
            self.modal("run", "-m", "modal_app.gguf::convert", "--run", run)

    def download(self, runs: list[str]) -> None:
        modal = self.config.modal
        for run in runs or self.runs():
            target = Path(modal.download_dir) / run
            if not self.dry_run:
                target.mkdir(parents=True, exist_ok=True)
            for kind in ("hf", "gguf"):
                self.modal("volume", "get", "--force", modal.volumes.runs, f"{volume_path(run)}/{kind}", str(target))

    def publish(self) -> None:
        self.modal("run", "-m", "modal_app.huggingface")

    def all(self) -> None:
        self.data()
        self.sft()
        self.train([])
        self.evaluate([])
        self.observation_ce([])
        self.gguf([])


def main() -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a setting")
    common.add_argument("--dry-run", action="store_true", help="print the commands")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    for name in ("all", "data", "sft", "publish"):
        steps.add_parser(name, parents=[common])
    for name in ("train", "evaluate", "observation-ce", "gguf", "download"):
        steps.add_parser(name, parents=[common]).add_argument("names", nargs="*", help="default: all of them")
    args = parser.parse_args()

    raw = read()
    for assignment in args.set:
        override(raw, assignment)
    pipeline = Pipeline(parse(raw), args.dry_run)
    step = getattr(pipeline, args.step.replace("-", "_"))
    step(args.names) if hasattr(args, "names") else step()


if __name__ == "__main__":
    main()
