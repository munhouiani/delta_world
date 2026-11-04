"""The Delta-World environment inside NeMo RL: a thin client of the episode service.

Runs in NeMo RL v0.7.0's own Python; its only imports are NeMo RL's, torch and the standard
library. Each `step` sends every active sample's last completion to the service
(`service.py`) concurrently and returns the observations, which are the chat-template bridges
the service rendered, plus rewards and terminations, in NeMo RL's `EnvironmentReturn`. The
service URL and token come from the environment config: the token from the
`DW_SERVICE_TOKEN` environment variable, set by the Modal secret.

NeMo RL's `calculate_rewards` hands an environment only each message's role and content. The
service parses the completion's exact token ids (re-tokenizing the text need not give them
back), so the driver calls `send_token_ids()` first, which adds `token_ids` to that one call.

A step the service cannot answer (an error, or no reply in 300 s) ends that episode with reward
0 and an `env_error` in its metadata, and is counted in `env_errors`; the batch and the run go
on. The service also caps each step at 120 s (`service.STEP_BUDGET_S`).
"""

import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import ray
import torch
from nemo_rl.environments.interfaces import EnvironmentInterface, EnvironmentReturn

OBSERVATION_ROLE = "tool"


def send_token_ids() -> None:
    """Makes `calculate_rewards` pass each message's `token_ids` too. Idempotent."""
    from nemo_rl.experience import rollouts

    original = rollouts.get_keys_from_message_log
    if getattr(original, "_dw_token_ids", False):
        return

    def with_token_ids(message_log, keys):
        if list(keys) == ["role", "content"]:  # calculate_rewards' call, and only that one
            keys = [*keys, "token_ids"]
        return original(message_log, keys)

    with_token_ids._dw_token_ids = True
    rollouts.get_keys_from_message_log = with_token_ids


def call(url: str, path: str, body: dict, token: str, timeout: float = 300.0) -> dict:
    request = urllib.request.Request(
        f"{url.rstrip('/')}{path}", data=json.dumps(body).encode(), method="POST",
        headers={"content-type": "application/json", "authorization": f"Bearer {token}"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


@ray.remote(max_restarts=-1, max_task_retries=-1)  # pragma: no cover - runs in the trainer
class DeltaWorldEnvironment(EnvironmentInterface):
    def __init__(self, cfg: dict[str, Any]):
        self.url = cfg["service_url"]
        self.token = os.environ.get("DW_SERVICE_TOKEN", "")
        self.pool = ThreadPoolExecutor(int(cfg.get("concurrency", 64)))
        self.errors = 0  # steps the service could not answer, since the last metrics call

    def step(self, message_log_batch, metadata):
        def one(log, meta):
            completion = log[-1]["token_ids"]
            ids = completion.tolist() if isinstance(completion, torch.Tensor) else list(completion)
            try:
                return call(self.url, "/step", {"completion_ids": ids, "metadata": meta}, self.token)
            except Exception as e:  # noqa: BLE001 - one failed episode must not end the run
                self.errors += 1
                return {"observation": "", "reward": 0.0, "terminated": True,
                        "metadata": {**meta, "verified": False, "env_error": repr(e)[:300]}}

        results = list(self.pool.map(one, message_log_batch, metadata))
        return EnvironmentReturn(
            observations=[{"role": OBSERVATION_ROLE, "content": r["observation"]} for r in results],
            metadata=[r["metadata"] for r in results],
            next_stop_strings=[None] * len(results),
            rewards=torch.tensor([float(r["reward"]) for r in results]),
            terminateds=torch.tensor([bool(r["terminated"]) for r in results]),
            answers=None,
        )

    def global_post_process_and_metrics(self, batch):
        rewards = batch.get("total_reward")
        metrics = {"accuracy": float(rewards.float().mean())} if rewards is not None else {}
        metrics["env_errors"], self.errors = self.errors, 0
        return batch, metrics
