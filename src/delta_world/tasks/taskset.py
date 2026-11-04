"""The Delta-World taskset: per-rollout episodes, setup, verification and reward.

A task carries only (family, seed); the rollout host regenerates the instance from them, since
an instance's setup is code. `setup` opens the episode's namespace and builds the damaged state;
the agent works through the shared tool server (simulator/tools.py), which attaches to the episode
named in the rollout state; `finalize` runs the verifier in its own session, before the
namespace is dropped, and records the verdict and the observation spans in `trace.info`, which
is serialized with the trace (the state is not).
"""

import asyncio
import uuid

import verifiers.v1 as vf
from pydantic import Field

from delta_world.config import load
from delta_world.simulator import connect
from delta_world.simulator.tools import DeltaWorldState, DeltaWorldToolset, DeltaWorldToolsetConfig
from delta_world.tasks import splits
from delta_world.tasks.generators.base import TaskInstance

SYSTEM_PROMPT = """\
You are a data engineer working in a Databricks workspace: serverless compute and Unity Catalog, \
with the catalog `workspace`. Tables are Delta tables, addressed as workspace.<schema>.<table>.

Tools:
- run_sql(query): run one SQL statement and see its result or error.
- run_python(code): run Python with a Spark Connect session bound to `spark`; print what you want to see.
- submit(): call this once the task is done.

Inspect before you change anything, and check your work before you submit."""


class DeltaWorldData(vf.TaskData):
    family: str
    seed: int


class DeltaWorldTaskConfig(vf.TaskConfig):
    """Configure under `--env.taskset.task.*`; the tool server gets the same backend settings."""

    spark_url: str = Field(default_factory=lambda: load().simulator.url)
    max_turns: int = Field(default_factory=lambda: load().sampling.turn_limit)
    # test-ood-hard's generator settings (splits.HARD); run_eval sets it for that split.
    hard: bool = False


class DeltaWorldTask(vf.Task[DeltaWorldData, DeltaWorldState, DeltaWorldTaskConfig]):
    @property
    def key(self) -> str:
        return f"{self.data.family}-s{self.data.seed}"

    def instance(self) -> TaskInstance:
        return splits.instance(self.data.family, self.data.seed, self.config.hard)

    async def setup(self, trace: vf.Trace, runtime) -> None:
        await asyncio.to_thread(self._setup, trace)

    def _setup(self, trace: vf.Trace) -> None:
        instance = self.instance()
        backend = connect(self.config.spark_url)
        episode_id = uuid.uuid4().hex[:16]
        h = backend.open_episode(episode_id, instance.schema)
        try:
            setup_state = instance.setup(backend, h)
        except Exception:
            backend.close_episode(h, drop=True)
            raise
        backend.close_episode(h, drop=False)
        trace.state.episode_id = episode_id
        trace.state.schema_name = instance.schema
        trace.state.prompt = instance.goal_prompt
        trace.info["delta_world"] = {
            "instance_id": instance.instance_id,
            "difficulty": instance.difficulty,
            "episode_id": episode_id,
            "setup": setup_state,
        }

    async def finalize(self, trace: vf.Trace, runtime) -> None:
        await asyncio.to_thread(self._finalize, trace)

    def _finalize(self, trace: vf.Trace) -> None:
        info = trace.info.get("delta_world")
        if not info:
            return
        backend = connect(self.config.spark_url)
        h = backend.open_episode(info["episode_id"], trace.state.schema_name, create=False)
        try:
            state = {**info["setup"], "answer": trace.state.answer}
            info["verified"] = bool(self.instance().verifier(backend, h, state))
        finally:
            backend.close_episode(h, drop=True)
        info["answer"] = trace.state.answer
        info["observations"] = trace.state.observations

    @vf.stop
    async def done(self, trace: vf.Trace) -> bool:
        return trace.state.submitted or trace.num_turns >= self.config.max_turns

    @vf.reward(weight=1.0)
    async def solved(self, trace: vf.Trace) -> float:
        return float(trace.info.get("delta_world", {}).get("verified", False))


class DeltaWorldConfig(vf.TasksetConfig):
    families: list[str] = Field(default_factory=lambda: ["A"])
    seed_start: int = 0
    num_tasks: int = 100
    """Tasks per family, from seeds seed_start .. seed_start + num_tasks."""
    task: DeltaWorldTaskConfig = DeltaWorldTaskConfig()
    tools: DeltaWorldToolsetConfig = DeltaWorldToolsetConfig()


class DeltaWorldTaskset(vf.Taskset[DeltaWorldTask, DeltaWorldConfig]):
    @classmethod
    def toolsets(cls, config: DeltaWorldConfig) -> list[vf.Toolset]:
        return [DeltaWorldToolset(config.tools.model_copy(update={"spark_url": config.task.spark_url}))]

    def load(self) -> list[DeltaWorldTask]:
        tasks = []
        for family in self.config.families:
            for seed in range(self.config.seed_start, self.config.seed_start + self.config.num_tasks):
                instance = splits.instance(family, seed, self.config.task.hard)
                data = DeltaWorldData(family=family, seed=seed, prompt=instance.goal_prompt,
                                      system_prompt=SYSTEM_PROMPT)
                tasks.append(DeltaWorldTask(data, self.config.task))
        return tasks
