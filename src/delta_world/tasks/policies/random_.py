"""Degenerate baseline: syntactically valid but arbitrary commands. Should score ~0."""

import random

from delta_world.simulator.base import Backend, EpisodeHandle
from delta_world.tasks.checks import CheckFailed, latest_version
from delta_world.tasks.generators.base import TaskInstance
from delta_world.tasks.policies import target_table


class RandomPolicy:
    def __init__(self, seed: int = 0):
        self.seed = seed

    def act(self, backend: Backend, h: EpisodeHandle, instance: TaskInstance) -> str:
        rng = random.Random(f"random:{self.seed}:{instance.instance_id}")
        table = target_table(instance)
        try:
            latest = latest_version(backend, h, table)
        except CheckFailed:
            latest = 5
        menu = [
            lambda: f"SELECT * FROM {table} LIMIT {rng.randint(1, 5)}",
            lambda: f"DESCRIBE HISTORY {table}",
            lambda: f"SELECT count(*) FROM {table}",
            lambda: f"RESTORE TABLE {table} TO VERSION AS OF {rng.randint(0, latest)}",
            lambda: f"DELETE FROM {table} WHERE id = {rng.randint(0, 1000)}",
            lambda: f"INSERT INTO {table} SELECT * FROM {table} LIMIT 1",
            lambda: f"OPTIMIZE {table}",
            lambda: f"DESCRIBE DETAIL {table}",
        ]
        for _ in range(rng.randint(3, 6)):
            backend.run_sql(h, rng.choice(menu)())
        return str(rng.randint(0, 100))  # an arbitrary answer, for tasks that ask a question
