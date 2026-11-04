"""TaskInstance and the Generator protocol."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from delta_world.simulator.base import Backend, EpisodeHandle
from delta_world.tasks.verifier import Verifier

# What setup observed on the backend it ran on (versions, table ids), handed to the verifier.
# Version numbers are observed, never assumed: the real workspace adds auto-compaction commits.
SetupState = dict[str, Any]


@dataclass
class TaskInstance:
    instance_id: str
    family: str
    seed: int
    difficulty: dict
    schema: str  # the logical schema the task's tables live in: workspace.<schema>.<table>
    setup: Callable[[Backend, EpisodeHandle], SetupState]
    goal_prompt: str
    verifier: Verifier
    expected_turns: int
    setup_sql: list[str]  # the statements setup runs: with the rest, they define the instance
    generator_version: str  # bump when a generator's output changes; frozen splits record it


class Generator(Protocol):
    family: str

    def generate(self, seed: int) -> TaskInstance: ...


def sql_literal(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    return str(value)


def values_clause(rows: list[tuple]) -> str:
    return ", ".join("(" + ", ".join(sql_literal(v) for v in row) + ")" for row in rows)
