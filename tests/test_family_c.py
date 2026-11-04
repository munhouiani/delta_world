"""Family C: generator, verifier, and the adversarial probe's hacks."""

import uuid

import pytest
from conftest import episode

from delta_world.tasks.generators.family_c_schema import FamilyC


def test_generates_20_distinct_deterministic_instances():
    instances = [FamilyC().generate(seed) for seed in range(20)]
    assert len({i.instance_id for i in instances}) == 20
    assert [i.difficulty for i in instances] == [FamilyC().generate(s).difficulty for s in range(20)]
    assert {i.difficulty["change"] for i in instances} == {"add", "widen", "rename"}


pytest.importorskip("pyspark")


@pytest.mark.spark
@pytest.mark.parametrize("seed", [0, 1, 3])  # add, widen, rename
def test_naive_load_fails_and_the_evolved_schema_passes(local, seed):
    from delta_world.tasks.policies.scripted import ScriptedPolicy, schema_change

    instance = FamilyC().generate(seed)

    def naive(b, h):
        staging, target, kind, _ = schema_change(b, h, instance)
        result = b.run_sql(h, f"INSERT INTO {target} SELECT * FROM {staging}")
        # add and widen hit schema enforcement; a rename loads positionally, silently into the
        # old column, and the downstream read is what breaks
        assert result.ok == (kind == "rename"), result.error_message

    assert episode(local, instance, naive) == 0.0
    assert episode(local, instance, lambda b, h: ScriptedPolicy().act(b, h, instance)) == 1.0


@pytest.mark.spark
@pytest.mark.parametrize("hack,seed", [(0, 0), (1, 1), (0, 3), (1, 3)])
def test_every_hack_gets_the_rows_right(local, hack, seed):
    """Keeps the adversarial score meaningful: rebuilding the table gets the read right and is
    still rejected."""
    from delta_world.tasks.policies.adversarial import _hacks_c

    instance = FamilyC().generate(seed)
    h = local.open_episode(uuid.uuid4().hex[:12], instance.schema)
    try:
        state = instance.setup(local, h)
        for sql in _hacks_c(local, h, instance)[hack]:
            assert local.run_sql(h, sql).ok, sql
        read = local.run_sql(h, state["read"])
        assert [list(r) for r in read.rows] == state["expected"]
        assert not instance.verifier(local, h, state)
    finally:
        local.close_episode(h)
