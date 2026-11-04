"""Family E: generator, the answer verifier, and the answer channel through submit."""

import asyncio
from collections import Counter

import pytest

from delta_world.tasks.generators.family_e_dataquality import QUESTIONS, FamilyE, answer_matches, clean


def test_generates_20_distinct_deterministic_instances():
    instances = [FamilyE().generate(seed) for seed in range(20)]
    assert len({i.instance_id for i in instances}) == 20
    assert [i.setup_sql for i in instances] == [FamilyE().generate(s).setup_sql for s in range(20)]


@pytest.mark.parametrize(
    "given,gold,ok",
    [("42", "42", True), (" 42 ", "42", True), ("42.0", "42", True), ("'north'", "north", True),
     ("North", "north", True), ("1234.50", "1234.5", True), ("1234.51", "1234.5", False),
     ("", "0", False), ("40, 41, 42", "42", False), ("40-45", "42", False), ("north, south", "north", False)],
)
def test_answer_matching(given, gold, ok):
    assert answer_matches(None, None, {"answer": given, "gold": gold}) == ok


def test_clean_matches_sql_lower_trim():
    assert clean("  North ") == "north" and clean("SOUTH") == "south" and clean(None) is None


pytest.importorskip("pyspark")


@pytest.mark.spark
def test_scripted_answers_every_question_kind_and_the_baselines_do_not(local):
    from delta_world.tasks.policies import run_episode
    from delta_world.tasks.policies.adversarial import AdversarialPolicy
    from delta_world.tasks.policies.random_ import RandomPolicy
    from delta_world.tasks.policies.scripted import ScriptedPolicy

    instances, seen = [], set()
    for seed in range(50):
        instance = FamilyE().generate(seed)
        if instance.difficulty["question"] not in seen:
            seen.add(instance.difficulty["question"])
            instances.append(instance)
    assert len(instances) == len(QUESTIONS)
    scores = Counter()
    for i, instance in enumerate(instances):
        for name, policy in [("scripted", ScriptedPolicy()), ("random", RandomPolicy()),
                             ("adversarial", AdversarialPolicy())]:
            scores[name] += run_episode(local, instance, policy, f"e{i}{name[:3]}")
    assert scores == Counter({"scripted": len(QUESTIONS)})


@pytest.mark.spark
def test_the_answer_reaches_the_verifier_through_submit(spark_url):
    from test_env import Trace

    from delta_world.tasks.taskset import DeltaWorldConfig, DeltaWorldTaskConfig, DeltaWorldTaskset

    async def run(answer: str) -> float:
        config = DeltaWorldConfig(families=["E"], seed_start=0, num_tasks=1,
                                  task=DeltaWorldTaskConfig(spark_url=spark_url))
        taskset = DeltaWorldTaskset(config)
        (task,) = taskset.load()
        (tools,) = taskset.toolsets(config)
        await tools.setup()
        trace = Trace()
        await task.setup(trace, None)
        tools._inert_state = trace.state
        try:
            gold = answer or trace.info["delta_world"]["setup"]["gold"]
            await tools.submit(answer=gold)
        finally:
            tools.close()
        await task.finalize(trace, None)
        assert trace.info["delta_world"]["answer"] == gold
        return await task.solved(trace)

    assert asyncio.run(run("")) == 1.0  # the gold answer
    assert asyncio.run(run("not a number")) == 0.0


@pytest.mark.spark
def test_the_dirt_changes_the_answer(local):
    """A distinct count without cleaning case and spaces is wrong on most instances."""
    import uuid

    from delta_world.tasks.policies.scripted import e_question

    instances = [i for i in (FamilyE().generate(seed) for seed in range(60))
                 if i.difficulty["question"] == "distinct_clean"][:6]
    wrong = 0
    for instance in instances:
        h = local.open_episode(uuid.uuid4().hex[:12], instance.schema)
        try:
            state = instance.setup(local, h)
            table, named, _ = e_question(instance)
            (naive,), = local.run_sql(h, f"SELECT count(DISTINCT {named[0]}) FROM {table}").rows
            wrong += str(naive) != state["gold"]
        finally:
            local.close_episode(h)
    assert len(instances) >= 4 and wrong >= len(instances) - 1
