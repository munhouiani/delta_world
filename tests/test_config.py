"""config.yaml, the loader, and the way settings reach a container."""

import json

import pytest

from delta_world.config import ConfigError, as_json, load, override, parse, read


def test_the_file_is_complete():
    assert load().rl.steps == 90


def test_a_missing_setting_is_refused():
    raw = read()
    del raw["rl"]["steps"]
    with pytest.raises(ConfigError, match=r"missing settings in config.rl: \['steps'\]"):
        parse(raw)


def test_an_unknown_setting_is_refused():
    raw = read()
    raw["sampling"]["top_k"] = 40
    with pytest.raises(ConfigError, match="unknown settings in config.sampling"):
        parse(raw)


def test_a_setting_of_the_wrong_type_is_refused():
    raw = read()
    raw["rl"]["steps"] = "ninety"
    with pytest.raises(ConfigError, match="config.rl.steps must be a int"):
        parse(raw)


def test_override_reaches_nested_settings():
    raw = read()
    override(raw, "rl.steps=2")
    override(raw, "rl.arms.echo-020.ce_weight=0.05")
    override(raw, "tracking.entity=someone")
    config = parse(raw)
    assert (config.rl.steps, config.rl.arms["echo-020"].ce_weight, config.tracking.entity) == (2, 0.05, "someone")


@pytest.mark.parametrize("assignment", ["rl.stepz.deep=1", "nope.key=1", "no-equals-sign"])
def test_override_refuses_what_it_cannot_place(assignment):
    with pytest.raises(ConfigError):
        override(read(), assignment)


def test_the_json_a_container_gets_round_trips():
    assert parse(json.loads(as_json())) == load()


def test_no_secret_lives_in_the_config():
    text = as_json().lower()
    assert "sk-ant" not in text and "hf_" not in text.replace("hf_cache", "")
    assert load().tracking.entity is None
