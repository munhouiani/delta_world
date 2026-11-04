"""The NeMo RL settings that produced the project's weights.

These lists are what the runs resolved to. They were checked against each run's saved config. If
one of these tests fails, config.yaml no longer reproduces the project's weights.
"""

import re

from delta_world.config import load
from delta_world.recipes import grpo_overrides, logging, paths, sft_overrides


def normalized(overrides: list[str]) -> list[str]:
    """Floats compare by value: Hydra reads 5e-06 and 5.0e-6 alike."""
    return [re.sub(r"=(\d+(?:\.\d+)?e-?\d+)$", lambda m: f"={float(m[1])!r}", item) for item in overrides]


SFT = [
    "cluster.num_nodes=1", "cluster.gpus_per_node=2",
    "policy.model_name=nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16", "policy.tokenizer.name=nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
    "policy.tokenizer.chat_template=default", "policy.tokenizer.chat_template_kwargs={enable_thinking:false}",
    "policy.megatron_cfg.tensor_model_parallel_size=1",
    "policy.megatron_cfg.bias_activation_fusion=false", "policy.sequence_packing.enabled=false",
    "policy.make_sequence_length_divisible_by=8", "policy.max_total_sequence_length=8192",
    "policy.train_global_batch_size=8", "policy.train_micro_batch_size=1",
    "policy.megatron_cfg.optimizer.lr=5e-06", "policy.megatron_cfg.optimizer.min_lr=5e-07",
    "policy.megatron_cfg.scheduler.lr_warmup_init=5e-07", "policy.megatron_cfg.scheduler.lr_warmup_iters=1",
    "sft.max_num_epochs=1", "sft.max_num_steps=1000", "sft.val_period=10", "sft.val_at_start=true",
    "~data.train",
    ("++data.train={dataset_name:openai_format,data_path:'/runs/sft/d25/train.jsonl',use_preserving_dataset:true,"
     "tool_key:tools,chat_key:messages}"),
    ("++data.validation={dataset_name:openai_format,data_path:'/runs/sft/d25/val.jsonl',use_preserving_dataset:true,"
     "tool_key:tools,chat_key:messages}"),
    "data.default.prompt_file=null", "data.add_generation_prompt=false",
    "checkpointing.enabled=true", "checkpointing.save_period=20",
]

GRPO = [
    "policy.generation.vllm_cfg.async_engine=true",
    "cluster.num_nodes=1", "cluster.gpus_per_node=1",
    "policy.model_name=/runs/nemo-rl/sft-d25/hf", "policy.tokenizer.name=/runs/nemo-rl/sft-d25/hf",
    "policy.tokenizer.chat_template_kwargs={enable_thinking:false}",
    "policy.megatron_cfg.tensor_model_parallel_size=1",
    "policy.megatron_cfg.bias_activation_fusion=false", "policy.sequence_packing.enabled=false",
    "policy.max_total_sequence_length=8192", "policy.generation.max_new_tokens=1024",
    "policy.generation.temperature=0.6", "policy.generation.top_p=1.0",
    "policy.generation.vllm_cfg.max_model_len=8192", "policy.generation.vllm_kwargs.max_num_seqs=64",
    "policy.train_global_batch_size=64", "policy.train_micro_batch_size=1",
    "grpo.num_prompts_per_step=8", "grpo.num_generations_per_prompt=8", "grpo.max_rollout_turns=16",
    "grpo.max_num_steps=90", "grpo.seed=42", "grpo.val_period=25", "grpo.val_at_start=false",
    "grpo.max_val_samples=20", "grpo.val_batch_size=20",
    "checkpointing.enabled=true", "checkpointing.save_period=10", "checkpointing.metric_name=null",
    "checkpointing.checkpoint_must_save_by=00:23:30:00",
    "loss_fn.reference_policy_kl_penalty=0", "loss_fn.token_level_loss=false",
    "++policy.generation.vllm_cfg.enable_prefix_caching=false", "++policy.generation.vllm_cfg.enforce_eager=true",
]


def test_sft_is_what_produced_s0():
    assert normalized(sft_overrides(load())) == normalized(SFT)


def test_grpo_is_what_produced_the_arms():
    assert grpo_overrides(load()) == GRPO


def test_the_arms_differ_only_in_their_weight():
    assert {arm: settings.ce_weight for arm, settings in load().rl.arms.items()} == {
        "grpo": 0.0, "echo-005": 0.005, "echo-020": 0.02}


def test_tracking_is_optional():
    from dataclasses import replace

    config = load()
    off = replace(config, tracking=replace(config.tracking, enabled=False))
    assert logging(off, "grpo", "rl", ["a:b"]) == ["logger.wandb_enabled=false", "logger.tensorboard_enabled=false"]
    named = replace(config, tracking=replace(config.tracking, entity="someone"))
    assert "++logger.wandb.entity=someone" in logging(named, "grpo", "rl", ["a:b"])
    assert not any("entity" in item for item in logging(config, "grpo", "rl", ["a:b"]))


def test_a_run_owns_its_paths():
    assert paths("echo-020") == ["checkpointing.checkpoint_dir=/runs/nemo-rl/echo-020/ckpt",
                                 "logger.log_dir=/runs/nemo-rl/echo-020/logs"]
