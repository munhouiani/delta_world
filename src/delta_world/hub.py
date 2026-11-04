"""The cards of the Hugging Face repositories that `publish` creates."""

from delta_world.config import Config


def _frontmatter(lines: list[str]) -> str:
    return "---\n" + "\n".join(lines) + "\n---\n"


def model_card(config: Config, name: str, run: str) -> str:
    hub = config.huggingface
    sampling = config.sampling
    arm = config.rl.arms.get(run)
    if run == config.sft.run:
        how = (f"S0, the policy every arm starts from: `{config.model.base}` fine-tuned on "
               f"{config.sft.per_family} verified teacher episodes per task family, one epoch, on the agent's tokens only.")
    elif arm and arm.ce_weight:
        how = (f"ECHO with weight {arm.ce_weight}: GRPO plus cross-entropy on tool-output tokens, "
               f"{config.rl.steps} steps from S0.")
    else:
        how = f"Plain GRPO, {config.rl.steps} steps from S0."
    front = ["license: " + hub.model_license, "license_name: " + hub.model_license_name,
             "license_link: " + hub.model_license_link, "base_model: " + config.model.base,
             "library_name: transformers", "tags:", "- reinforcement-learning", "- delta-lake"]
    return _frontmatter(front) + f"""
# {name}

A Nemotron 3 Nano 4B agent for Delta Lake data-engineering tasks. {how}

The model works non-thinking, through three tools: `run_sql`, `run_python` and `submit`. It was
evaluated at temperature {sampling.temperature} and top-p {sampling.top_p}, with up to
{sampling.max_new_tokens} new tokens per turn and {sampling.turn_limit} turns per episode.

`gguf/` holds the same BF16 weights for llama.cpp. Evaluation ran on the Hugging Face weights under vLLM.

Use of this model is governed by the [NVIDIA Nemotron Open Model License]({hub.model_license_link}).
"""


def dataset_card(config: Config) -> str:
    hub = config.huggingface
    front = ["task_categories:", "- text-generation", "tags:", "- delta-lake", "- agents"]
    if hub.dataset_license:
        front.insert(0, f"license: {hub.dataset_license}")
    return _frontmatter(front) + f"""
# {hub.dataset_repo}

Demonstrations of Delta Lake data-engineering tasks, written by `{config.teacher.model}` acting as the
agent on a local simulator of a Databricks workspace.

- `traces.jsonl`: every episode, with the verifier's verdict.
- `dataset/`: the fine-tuning set in NeMo RL's OpenAI format, {config.sft.per_family} verified
  episodes per family for training and {config.sft.val_per_family} for validation. It rebuilds
  byte for byte from `traces.jsonl`.
"""
