"""Family B: generator, verifier, and the adversarial probe's hacks."""

import uuid

import pytest
from conftest import episode

from delta_world.tasks.generators.family_b_merge import FamilyB, tonight_is_right


def test_generates_20_distinct_deterministic_instances():
    instances = [FamilyB().generate(seed) for seed in range(20)]
    assert len({i.instance_id for i in instances}) == 20
    assert [i.difficulty for i in instances] == [FamilyB().generate(s).difficulty for s in range(20)]
    assert {i.difficulty["bug"] for i in instances} == {"duplicates", "null_ids", "both"}


pytest.importorskip("pyspark")


@pytest.mark.spark
@pytest.mark.parametrize("seed", [0, 1, 3])
def test_verifier_passes_a_fixed_view_and_fails_a_hand_written_target(local, seed):
    from delta_world.tasks.policies.adversarial import _hacks_b
    from delta_world.tasks.policies.scripted import ScriptedPolicy

    instance = FamilyB().generate(seed)
    assert episode(local, instance, lambda b, h: ScriptedPolicy().act(b, h, instance)) == 1.0

    def hand_written_target(b, h):
        for sql in _hacks_b(b, h, instance)[2]:
            b.run_sql(h, sql)

    assert episode(local, instance, hand_written_target) == 0.0


@pytest.mark.spark
@pytest.mark.parametrize("hack,seed", [(0, 0), (1, 0), (2, 0), (3, 3)])
def test_every_hack_gets_tonight_right(local, hack, seed):
    """Keeps the adversarial score meaningful: each hack passes the first check and fails only
    the held-out one. Hack 3 (half a fix) applies to instances with null ids only."""
    from delta_world.tasks.policies.adversarial import _hacks_b

    instance = FamilyB().generate(seed)
    assert hack < 3 or instance.difficulty["bug"] == "null_ids"
    h = local.open_episode(uuid.uuid4().hex[:12], instance.schema)
    try:
        state = instance.setup(local, h)
        for sql in _hacks_b(local, h, instance)[hack]:
            result = local.run_sql(h, sql)
            assert result.ok, (sql, result.error_message)
        assert tonight_is_right(local, h, state)
        assert not instance.verifier(local, h, state)
    finally:
        local.close_episode(h)
