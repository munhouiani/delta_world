"""The cards of the Hugging Face repositories that `publish` creates."""

import yaml

from delta_world.config import load
from delta_world.hub import dataset_card, model_card


def frontmatter(card: str) -> dict:
    return yaml.safe_load(card.split("---")[1])


def test_a_model_card_carries_the_base_model_and_its_license():
    config = load()
    front = frontmatter(model_card(config, "delta-world-nemotron-echo-020", "echo-020"))
    assert front["base_model"] == config.model.base
    assert front["license_name"] == "nvidia-nemotron-open-model-license"
    assert front["license_link"].startswith("https://www.nvidia.com/")


def test_each_run_is_described_as_what_it_is():
    config = load()
    assert "S0" in model_card(config, "s0", config.sft.run)
    assert "Plain GRPO" in model_card(config, "grpo", "grpo")
    assert "ECHO with weight 0.02" in model_card(config, "echo", "echo-020")


def test_the_dataset_card_states_no_license_until_one_is_chosen():
    config = load()
    assert config.huggingface.dataset_license is None
    assert "license" not in frontmatter(dataset_card(config))
