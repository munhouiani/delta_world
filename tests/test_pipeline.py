"""The runner's order of work, without touching Modal."""

import importlib.util
import json
import os
from pathlib import Path

import pytest

from delta_world.config import load, parse, read

SCRIPT = Path(__file__).parents[1] / "scripts/run.py"


@pytest.fixture
def run():
    spec = importlib.util.spec_from_file_location("run", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def commands(capsys) -> list[str]:
    return [line.removeprefix("+ ") for line in capsys.readouterr().out.splitlines()]


def test_a_train_step_stops_its_service_before_converting(run, capsys):
    run.Pipeline(load(), dry_run=True).train(["echo-020"])
    lines = commands(capsys)
    assert [line.split()[-1] if "app stop" in line else line.split()[3] for line in lines if line] == [
        "-m", "modal_app.rl::check", "modal_app.rl::train", "delta-world-episodes-echo-020", "modal_app.sft::convert"]
    assert lines[0].startswith("DW_SERVICE_APP=delta-world-episodes-echo-020 modal deploy")


def test_evaluation_serves_the_converted_run(run, capsys):
    run.Pipeline(load(), dry_run=True).evaluate(["grpo"])
    lines = commands(capsys)
    assert "DW_VLLM_MODEL=/runs/nemo-rl/grpo/hf" in lines[0] and "DW_VLLM_NAME=grpo" in lines[0]
    assert lines[-1] == "modal app stop delta-world-vllm-grpo"


def test_data_comes_from_the_hub_once_a_namespace_is_set(run, capsys):
    raw = read()
    raw["huggingface"]["namespace"] = None
    run.Pipeline(parse(raw), dry_run=True).data()
    assert commands(capsys) == ["modal run -m modal_app.teacher", "modal run -m modal_app.dataset::build"]
    raw["huggingface"]["namespace"] = "someone"
    run.Pipeline(parse(raw), dry_run=True).data()
    assert commands(capsys) == ["modal run -m modal_app.dataset::fetch"]


def test_download_fetches_both_formats_of_a_run(run, capsys):
    run.Pipeline(load(), dry_run=True).download(["grpo"])
    modal = load().modal
    target = f"{modal.download_dir}/grpo"
    assert commands(capsys) == [f"modal volume get --force {modal.volumes.runs} nemo-rl/grpo/{kind} {target}"
                                for kind in ("hf", "gguf")]


def test_overrides_travel_in_the_environment_of_every_command(run):
    raw = read()
    raw["rl"]["steps"] = 2
    pipeline = run.Pipeline(parse(raw), dry_run=True)
    assert json.loads(pipeline.env["DW_CONFIG_JSON"])["rl"]["steps"] == 2
    assert os.environ.get("DW_CONFIG_JSON") != pipeline.env["DW_CONFIG_JSON"]
