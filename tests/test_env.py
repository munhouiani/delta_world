"""The taskset and tool server wired to the simulator, driven without a model.

The rollout calls Task.setup, the agent's tool calls reach the shared tool server (which sees the
rollout state), then Task.finalize and the reward. Here the test plays the agent and hands the
tool server the rollout state directly.
"""

import asyncio

import pytest

pytest.importorskip("pyspark")

from delta_world.simulator.tools import DeltaWorldState
from delta_world.tasks.taskset import DeltaWorldConfig, DeltaWorldTaskConfig, DeltaWorldTaskset

pytestmark = pytest.mark.spark


class Trace:
    """The parts of vf.Trace the task's hooks use."""

    def __init__(self):
        self.state = DeltaWorldState()
        self.info: dict = {}
        self.num_turns = 0


async def episode(spark_url: str, seed: int, agent) -> tuple[Trace, float]:
    config = DeltaWorldConfig(seed_start=seed, num_tasks=1, task=DeltaWorldTaskConfig(spark_url=spark_url))
    taskset = DeltaWorldTaskset(config)
    (task,) = taskset.load()
    (tools,) = taskset.toolsets(config)
    await tools.setup()
    trace = Trace()
    await task.setup(trace, None)
    tools._inert_state = trace.state  # the rollout state the server sees on each call
    try:
        await agent(tools, trace.info["delta_world"]["setup"])
    finally:
        tools.close()
    await task.finalize(trace, None)
    return trace, await task.solved(trace)


def test_restore_through_the_tools_scores_1(spark_url):
    async def agent(tools, setup):
        history = await tools.run_sql(f"DESCRIBE HISTORY {setup['table']}")
        assert "version | timestamp" in history
        await tools.run_sql(f"RESTORE TABLE {setup['table']} TO VERSION AS OF {setup['good_version']}")
        assert await tools.submit() == "Submitted."

    trace, reward = asyncio.run(episode(spark_url, 0, agent))
    assert reward == 1.0
    assert trace.state.submitted
    observations = trace.info["delta_world"]["observations"]
    assert [o["obs_type"] for o in observations] == ["history", "dml_metrics"]
    for o in observations:
        assert o["spans"][0][0] == 0 and o["spans"][-1][1] == len(o["text"])
        assert all(a[1] == b[0] for a, b in zip(o["spans"], o["spans"][1:]))
        assert "dw_" not in o["text"] and "spark_catalog" not in o["text"]


def test_doing_nothing_scores_0(spark_url):
    async def agent(tools, setup):
        await tools.submit()

    _, reward = asyncio.run(episode(spark_url, 1, agent))
    assert reward == 0.0


def test_session_state_persists_across_tool_calls(spark_url):
    async def agent(tools, setup):
        await tools.run_sql(f"CREATE TEMP VIEW recent AS SELECT * FROM {setup['table']} LIMIT 1")
        assert "id" in await tools.run_sql("SELECT * FROM recent")
        assert "hello" in await tools.run_python("print('hello')")

    asyncio.run(episode(spark_url, 2, agent))
