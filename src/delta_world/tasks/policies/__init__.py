"""The three calibration policies, and the episode loop they run in.

A policy acts through the same Backend calls the agent's tools make. Expected scores: scripted
about 100%, random about 0%, adversarial exactly 0%.
"""

import re
from typing import Protocol

from delta_world.simulator.base import Backend, EpisodeHandle
from delta_world.tasks.generators.base import TaskInstance


class Policy(Protocol):
    def act(self, backend: Backend, h: EpisodeHandle, instance: TaskInstance) -> str | None:
        """Acts through the backend; returns the answer it would submit, if any (family E)."""
        ...


def run_episode(backend: Backend, instance: TaskInstance, policy: Policy, episode_id: str) -> float:
    h = backend.open_episode(episode_id, instance.schema)
    try:
        state = instance.setup(backend, h)
        answer = policy.act(backend, h, instance)
        return float(instance.verifier(backend, h, {**state, "answer": answer or ""}))
    finally:
        backend.close_episode(h)


def named_tables(instance: TaskInstance) -> list[str]:
    """The tables a task's prompt names, in order, e.g. [workspace.retail.orders]."""
    return list(dict.fromkeys(re.findall(r"`(workspace\.\w+\.\w+)`", instance.goal_prompt)))


def target_table(instance: TaskInstance) -> str:
    return named_tables(instance)[0]
