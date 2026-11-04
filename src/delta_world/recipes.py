"""NeMo RL's Hydra overrides, built from config.yaml. Pure functions, so a test can pin them.

NeMo RL runs from one of its own YAML recipes (`sft.nemo_config`, `rl.nemo_config`). These lists
are everything Delta-World changes in them. The first group of each is what Nemotron-H needs,
as NeMo RL's nano-v2 recipe sets it: squared-ReLU MLPs (no bias-activation fusion) and no
sequence packing (Mamba layers). `tests/test_recipes.py` holds the lists that produced the
project's weights.
"""

from delta_world.config import Config

RUNS = "/runs/nemo-rl"  # where each run lives on the runs volume


def run_dir(run: str) -> str:
    return f"{RUNS}/{run}"


def volume_path(run: str) -> str:
    """A run's directory as the volume names it from outside a container."""
    return run_dir(run).removeprefix("/runs/")


def hf_dir(run: str) -> str:
    """A run's checkpoint converted to Hugging Face format: what vLLM serves and GRPO starts from."""
    return f"{run_dir(run)}/hf"


def _flag(value: bool) -> str:
    return str(value).lower()  # Hydra spells booleans in lower case


def logging(config: Config, run: str, group: str, tags: list[str]) -> list[str]:
    tracking = config.tracking
    if not tracking.enabled:
        return ["logger.wandb_enabled=false", "logger.tensorboard_enabled=false"]
    quoted = ",".join(f'"{tag}"' for tag in tags)
    entity = [f"++logger.wandb.entity={tracking.entity}"] if tracking.entity else []
    return ["logger.wandb_enabled=true", "logger.tensorboard_enabled=false", f"logger.wandb.project={tracking.project}",
            f"logger.wandb.name={run}", *entity, f"++logger.wandb.group={group}", f"++logger.wandb.tags=[{quoted}]",
            f"++logger.wandb.id={run}", "++logger.wandb.resume=allow"]


def paths(run: str) -> list[str]:
    return [f"checkpointing.checkpoint_dir={run_dir(run)}/ckpt", f"logger.log_dir={run_dir(run)}/logs"]


def sft_data(config: Config) -> list[str]:
    template = "{{dataset_name:openai_format,data_path:'/runs/{}/{}.jsonl',use_preserving_dataset:true," \
               "tool_key:tools,chat_key:messages}}"
    directory = config.sft.dataset_dir
    return [
        # The base config's data section is OpenMathInstruct's: replace it whole, drop its math
        # prompt, and end each conversation at its last turn (no trailing generation prompt).
        "~data.train",
        f"++data.train={template.format(directory, 'train')}",
        f"++data.validation={template.format(directory, 'val')}",
        "data.default.prompt_file=null",
        "data.add_generation_prompt=false",
    ]


def sft_overrides(config: Config) -> list[str]:
    """Everything an SFT run sets, except its paths and logging."""
    sft, model = config.sft, config.model
    return [
        "cluster.num_nodes=1", f"cluster.gpus_per_node={sft.gpus}",
        f"policy.model_name={model.base}", f"policy.tokenizer.name={model.base}",
        "policy.tokenizer.chat_template=default",  # the model's own template, tool calls included
        "policy.tokenizer.chat_template_kwargs={enable_thinking:false}",
        "policy.megatron_cfg.tensor_model_parallel_size=1",
        "policy.megatron_cfg.bias_activation_fusion=false", "policy.sequence_packing.enabled=false",
        "policy.make_sequence_length_divisible_by=8",
        f"policy.max_total_sequence_length={model.max_sequence_tokens}",
        f"policy.train_global_batch_size={sft.batch_size}", f"policy.train_micro_batch_size={sft.micro_batch_size}",
        f"policy.megatron_cfg.optimizer.lr={sft.learning_rate}",
        f"policy.megatron_cfg.optimizer.min_lr={sft.min_learning_rate}",
        # Warm up from below the lowered peak: the base config starts warm-up at 2e-5.
        f"policy.megatron_cfg.scheduler.lr_warmup_init={sft.warmup_init_learning_rate}",
        f"policy.megatron_cfg.scheduler.lr_warmup_iters={sft.warmup_steps}",
        f"sft.max_num_epochs={sft.max_epochs}", f"sft.max_num_steps={sft.max_steps}",
        f"sft.val_period={sft.val_period}", "sft.val_at_start=true",
        *sft_data(config),
        "checkpointing.enabled=true", f"checkpointing.save_period={sft.save_period}",
    ]


def grpo_overrides(config: Config) -> list[str]:
    """Everything a GRPO or ECHO run sets, except its paths and logging. Every arm shares these."""
    rl, sampling, model = config.rl, config.sampling, config.model
    start = hf_dir(config.sft.run)
    return [
        # Per-sample rollouts: no turn barrier, so a slow episode holds up only itself.
        "policy.generation.vllm_cfg.async_engine=true",
        "cluster.num_nodes=1", f"cluster.gpus_per_node={rl.gpus}",
        f"policy.model_name={start}", f"policy.tokenizer.name={start}",
        "policy.tokenizer.chat_template_kwargs={enable_thinking:false}",
        "policy.megatron_cfg.tensor_model_parallel_size=1",
        "policy.megatron_cfg.bias_activation_fusion=false", "policy.sequence_packing.enabled=false",
        f"policy.max_total_sequence_length={model.max_sequence_tokens}",
        f"policy.generation.max_new_tokens={sampling.max_new_tokens}",
        f"policy.generation.temperature={sampling.temperature}", f"policy.generation.top_p={sampling.top_p}",
        f"policy.generation.vllm_cfg.max_model_len={model.max_sequence_tokens}",
        f"policy.generation.vllm_kwargs.max_num_seqs={rl.max_concurrent_sequences}",
        f"policy.train_global_batch_size={rl.prompts_per_step * rl.rollouts_per_prompt}",
        f"policy.train_micro_batch_size={rl.micro_batch_size}",
        f"grpo.num_prompts_per_step={rl.prompts_per_step}",
        f"grpo.num_generations_per_prompt={rl.rollouts_per_prompt}",
        f"grpo.max_rollout_turns={sampling.turn_limit}",
        f"grpo.max_num_steps={rl.steps}", f"grpo.seed={rl.seed}", f"grpo.val_period={rl.val_period}",
        "grpo.val_at_start=false",
        f"grpo.max_val_samples={rl.val_samples}", f"grpo.val_batch_size={rl.val_samples}",
        "checkpointing.enabled=true", f"checkpointing.save_period={rl.save_period}", "checkpointing.metric_name=null",
        f"checkpointing.checkpoint_must_save_by={rl.checkpoint_deadline}",
        f"loss_fn.reference_policy_kl_penalty={rl.reference_kl_penalty:g}",
        f"loss_fn.token_level_loss={_flag(rl.token_level_loss)}",
        f"++policy.generation.vllm_cfg.enable_prefix_caching={_flag(rl.vllm_prefix_caching)}",
        f"++policy.generation.vllm_cfg.enforce_eager={_flag(rl.vllm_enforce_eager)}",
    ]
