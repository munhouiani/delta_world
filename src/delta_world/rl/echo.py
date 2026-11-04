"""The ECHO loss in NeMo RL v0.7.0. Container only: imports nemo_rl and torch.

ECHO adds λ · CE on observation tokens. This is the authors' released loss (microsoft/echo-rl,
`world_modeling/loss.py` with `loss_reduction: sequence_mean` and `world_loss_normalization:
full_observation_tokens`). It takes every tool-body token. Each sample's CE sum is divided by that
sample's whole observation length |O| + 1e-3, and the result is averaged over the global batch's
sequences.

NeMo RL has no hook for a second loss stream, so three pieces carry it:

1. `attach_ce_masks` (driver). After a rollout, the per-turn keep-masks the environment computed
   (`rl/env.py`, in `extra_env_info["keep_masks"]`) go onto the observation messages as `ce_mask`;
   every other message gets zeros. The masks were computed over the same tokenization NeMo RL gave
   those messages. Every message also gets `ce_denom`, filled with the sample's |O|
   (`extra_env_info["obs_tokens"]`).
2. `with_ce_global_toks` (policy workers). NeMo RL computes `global_valid_toks` per global batch in
   `process_global_batch`, all-reduced over data-parallel ranks. The wrapper does the same for the
   CE mask and stores the count on the batch as `ce_global_toks`, so the per-token CE metric has
   its global normalizer in every microbatch.
3. `EchoLossFn`, the clipped policy-gradient loss plus λ times the CE term. Selected-then-multiplied,
   so a -inf logprob on a masked-out token never reaches the sum. It uses the log-probabilities
   NeMo RL gives the policy loss, which are temperature-scaled (`models/megatron/train.py`), as the
   released code's are (SkyRL `model_wrapper.py`).

`rl/train_grpo.py` installs 1 and 3 in the driver, and `rl/echo_hook.py` installs 2 in the workers.
"""

from typing import Any

import torch
from nemo_rl.algorithms.loss.loss_functions import ClippedPGLossFn
from nemo_rl.algorithms.utils import masked_mean

OBSERVATION_ROLES = ("tool", "environment")


class EchoLossFn(ClippedPGLossFn):
    """Clipped PG on action tokens + λ · CE on the kept observation tokens."""

    def __init__(self, cfg: Any, ce_weight: float):
        super().__init__(cfg)
        self.ce_weight = float(ce_weight)

    def __call__(self, next_token_logprobs, data, global_valid_seqs, global_valid_toks):
        rl_loss, metrics = super().__call__(next_token_logprobs, data, global_valid_seqs, global_valid_toks)
        ce_mask = data["ce_mask"][:, 1:] * data["sample_mask"].unsqueeze(-1)
        selected = torch.where(ce_mask.bool(), -next_token_logprobs, torch.zeros_like(next_token_logprobs))
        # A metric: the mean NLL per CE token over the global batch, comparable across runs. A
        # global batch with no CE tokens adds 0, not 0/0.
        per_token = masked_mean(selected, ce_mask, global_normalization_factor=torch.clamp(data["ce_global_toks"][0], min=1))
        # Per sample, the CE sum over its whole observation length |O|, then the mean over the
        # global batch's sequences (sample_mask already zeroes masked samples).
        denom = data["ce_denom"][:, 1:].to(selected.dtype) + 1e-3
        ce_loss = (selected / denom).sum() / torch.clamp(global_valid_seqs, min=1)
        if not (torch.isfinite(rl_loss) and torch.isfinite(ce_loss)):
            raise FloatingPointError(f"non-finite loss: rl={rl_loss.item()} ce={ce_loss.item()}")
        metrics = {**metrics, "loss_rl": rl_loss.item(), "loss_ce": ce_loss.item(), "ce_per_token": per_token.item(),
                   "ce_tokens": ce_mask.sum().item()}
        return rl_loss + self.ce_weight * ce_loss, metrics


def attach_ce_masks(batch: dict) -> None:
    """Puts each sample's keep-masks on its observation messages, in order, as `ce_mask`, and
    its |O| on every message as `ce_denom`."""
    for message_log, info in zip(batch["message_log"], batch["extra_env_info"]):
        masks = list((info or {}).get("keep_masks", []))
        obs_tokens = int((info or {}).get("obs_tokens", 0))
        observations = [m for m in message_log if m["role"] in OBSERVATION_ROLES]
        for message in message_log:
            message["ce_mask"] = torch.zeros_like(message["token_ids"])
            message["ce_denom"] = torch.full_like(message["token_ids"], obs_tokens)
        for message, mask in zip(observations, masks):
            if len(mask) != len(message["token_ids"]):
                raise AssertionError(f"keep-mask covers {len(mask)} tokens, observation has {len(message['token_ids'])}")
            message["ce_mask"] = torch.tensor(mask, dtype=message["token_ids"].dtype)


def ce_global_toks(batch: dict, dp_group: Any = None) -> torch.Tensor:
    """The global batch's CE token count across data-parallel ranks, as NeMo RL counts
    `global_valid_toks` (shifted by one, times the sample mask)."""
    local = torch.sum(batch["ce_mask"][:, 1:] * batch["sample_mask"].unsqueeze(-1)).float()
    if dp_group is not None and torch.distributed.is_initialized():
        local = local.to("cuda" if torch.cuda.is_available() else "cpu")
        torch.distributed.all_reduce(local, group=dp_group)
    return local


def with_ce_global_toks(process_global_batch):
    """Wraps nemo_rl's `process_global_batch` to also store the CE normalizer on the batch."""

    def wrapped(data, loss_fn, dp_group, *, batch_idx, batch_size):
        result = process_global_batch(data, loss_fn, dp_group, batch_idx=batch_idx, batch_size=batch_size)
        batch = result["batch"]
        if "ce_mask" in batch:
            total = ce_global_toks(batch, dp_group)
            batch["ce_global_toks"] = total.expand(batch["sample_mask"].shape[0]).clone().to(batch["sample_mask"].device)
        return result

    return wrapped


def install_worker_patches() -> None:
    """Run in every policy worker process (a Ray worker_process_setup_hook)."""
    from nemo_rl.models.policy.workers import megatron_policy_worker

    if not getattr(megatron_policy_worker.process_global_batch, "_echo", False):
        wrapped = with_ce_global_toks(megatron_policy_worker.process_global_batch)
        wrapped._echo = True
        megatron_policy_worker.process_global_batch = wrapped
