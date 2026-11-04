"""GRPO and ECHO on Delta-World with NeMo RL v0.7.0. Runs in NeMo RL's image (`modal_app/rl.py`):

    python -m delta_world.rl.train_grpo --config <recipe.yaml> --service-url <url> \\
        --ce-weight 0.02 --concurrency 32 [hydra overrides...]

The environment is the episode service (`service.py`) through a thin Ray client (`ray_env.py`).
Prompts come from the service too (`/datum`), rendered by the same renderer that renders the
observations: training sees the token layout inference sees. Instances are the `train` split's
seeds, interleaved across families.

ECHO (`--ce-weight` above 0) adds three things to NeMo RL; GRPO (0) runs it unchanged:
1. `EchoLossFn` replaces the loss (clipped PG + λ · CE on observation tokens, echo.py);
2. after each rollout, the environment's keep-masks go onto the observation messages
   (`attach_ce_masks`), and the flattened `ce_mask` and `ce_denom` are added to the training
   batch, past `grpo_train`'s key whitelist;
3. `DW_ECHO=1` makes the Megatron workers add the per-global-batch CE normalizer (`echo_hook.py`,
   a `.pth` file in their venv; `init_ray` passes the environment on).

This module takes everything by argument: config.yaml is read by the Modal app that launches it.
"""

import argparse
import itertools
import os
import pprint
import random
import time
import urllib.error

import torch
from nemo_rl.algorithms import grpo as grpo_module
from nemo_rl.algorithms.grpo import MasterConfig, grpo_train, setup
from nemo_rl.algorithms.utils import get_tokenizer, set_seed
from nemo_rl.distributed.virtual_cluster import init_ray
from nemo_rl.models.generation import configure_generation_config
from nemo_rl.utils.config import load_config, parse_hydra_overrides, register_omegaconf_resolvers
from nemo_rl.utils.logger import get_next_experiment_dir
from omegaconf import OmegaConf

from delta_world.rl.ray_env import DeltaWorldEnvironment, call, send_token_ids

TASK = "delta_world"
TRAIN_SEEDS = (0, 100_000)  # the train split's range (splits.py)
FAMILIES = ("A", "B", "C", "D", "E")


def datums(url: str, token: str, count: int, seed: int) -> list[dict]:
    """`count` NeMo RL datums: train-split instances, families interleaved, prompts from the
    service."""
    rng = random.Random(seed)
    seeds = rng.sample(range(*TRAIN_SEEDS), k=-(-count // len(FAMILIES)))
    out = []
    for i, (s, family) in enumerate(itertools.islice(itertools.product(seeds, FAMILIES), count)):
        d = _datum(url, {"family": family, "seed": s}, token)
        ids = torch.tensor(d["prompt_ids"], dtype=torch.int64)
        out.append({"message_log": [{"role": "user", "content": d["prompt"], "token_ids": ids}],
                    "length": len(ids), "extra_env_info": d["metadata"], "loss_multiplier": 1.0,
                    "idx": i, "task_name": TASK, "stop_strings": None})
    return out


def _datum(url: str, body: dict, token: str, attempts: int = 6) -> dict:
    """One /datum call, retried: it only renders a prompt, so a retry is safe. The episode
    service's container can be preempted mid-request. Episode steps are not retried here: a step advances an
    episode, and a failed one already ends only its own episode (ray_env.py)."""
    for attempt in range(attempts):
        try:
            return call(url, "/datum", body, token)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            client_error = isinstance(e, urllib.error.HTTPError) and e.code < 500
            if client_error or attempt == attempts - 1:
                raise
            time.sleep(min(60, 5 * 2 ** attempt))
    raise AssertionError("unreachable")


class Datums(torch.utils.data.Dataset):
    """Prepared NeMo RL datums, for the trainer's dataloader."""

    def __init__(self, items: list[dict]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]


def install_echo(ce_weight: float, master_config, policy):
    """The driver half of ECHO (points 1 and 2 above); returns the loss to train with."""
    from delta_world.rl.echo import EchoLossFn, attach_ce_masks

    flatten = grpo_module.batched_message_log_to_flat_message
    last = {}

    def with_masks(rollout):
        def rollout_with_masks(*args, **kwargs):
            batch, metrics = rollout(*args, **kwargs)
            attach_ce_masks(batch)
            return batch, metrics

        return rollout_with_masks

    def flatten_keeping_ce(*args, **kwargs):
        flat, lengths = flatten(*args, **kwargs)
        for key in ("ce_mask", "ce_denom"):
            if key in flat:
                last[key] = flat[key]
        return flat, lengths

    train = policy.train

    def train_with_ce(data, *args, **kwargs):
        mask = last.get("ce_mask")
        if mask is None or mask.shape != data["input_ids"].shape:
            raise AssertionError("ECHO: no ce_mask aligned with this training batch")
        denom = last.get("ce_denom")
        if denom is None or denom.shape != mask.shape:
            raise AssertionError("ECHO: no ce_denom aligned with this training batch")
        data["ce_mask"], data["ce_denom"] = mask, denom
        return train(data, *args, **kwargs)

    grpo_module.run_async_multi_turn_rollout = with_masks(grpo_module.run_async_multi_turn_rollout)
    grpo_module.batched_message_log_to_flat_message = flatten_keeping_ce
    policy.train = train_with_ce
    return EchoLossFn(master_config.loss_fn, ce_weight)


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--service-url", required=True)
    parser.add_argument("--ce-weight", type=float, required=True, help="ECHO's λ; 0 is plain GRPO")
    parser.add_argument("--concurrency", type=int, required=True, help="parallel episode steps")
    return parser


def main() -> None:
    args, overrides = arguments().parse_known_args()

    register_omegaconf_resolvers()
    config = load_config(args.config)
    if overrides:
        config = parse_hydra_overrides(config, overrides)
    config = MasterConfig(**OmegaConf.to_container(config, resolve=True))
    config.logger["log_dir"] = get_next_experiment_dir(config.logger["log_dir"])
    pprint.pprint({"ce_weight": args.ce_weight, "service": args.service_url})

    if args.ce_weight > 0:
        os.environ["DW_ECHO"] = "1"  # before init_ray, which passes the environment to workers
    init_ray()
    set_seed(config.grpo["seed"])
    tokenizer = get_tokenizer(config.policy["tokenizer"])
    config.policy["generation"] = configure_generation_config(config.policy["generation"], tokenizer)

    token = os.environ["DW_SERVICE_TOKEN"]
    needed = config.grpo["num_prompts_per_step"] * config.grpo["max_num_steps"]
    train = datums(args.service_url, token, needed, config.grpo["seed"])
    val = datums(args.service_url, token, config.grpo["max_val_samples"], config.grpo["seed"] + 1)
    # Per-sample rollouts call step once per sample: the actor takes them concurrently,
    # and its pool bounds the requests the service sees.
    env = DeltaWorldEnvironment.options(num_gpus=0, max_concurrency=256).remote(
        {"service_url": args.service_url, "concurrency": args.concurrency})
    task_to_env = {TASK: env}
    send_token_ids()  # the environment parses exact completion ids (ray_env.py)

    (policy, generation, _gym, _cluster, dataloader, val_dataloader, loss_fn, logger, checkpointer,
     state, master_config, *_rest) = setup(config, tokenizer, Datums(train), Datums(val))
    if args.ce_weight > 0:
        loss_fn = install_echo(args.ce_weight, master_config, policy)
    grpo_train(policy, generation, dataloader, val_dataloader, tokenizer, loss_fn, task_to_env, task_to_env,
               logger, checkpointer, state, master_config)


if __name__ == "__main__":
    main()

