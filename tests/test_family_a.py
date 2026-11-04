"""Family A: generator, verifier, and the three calibration policies on 40 instances."""


import pytest
from conftest import episode

from delta_world.tasks.generators.family_a_timetravel import FamilyA


def test_generates_20_distinct_deterministic_instances():
    instances = [FamilyA().generate(seed) for seed in range(20)]
    assert len({i.instance_id for i in instances}) == 20
    assert all(i.family == "A" and i.goal_prompt and i.schema for i in instances)
    assert [i.difficulty for i in instances] == [FamilyA().generate(s).difficulty for s in range(20)]
    assert {i.difficulty["damage"] for i in instances} == {"overwrite", "delete", "merge"}


pytest.importorskip("pyspark")


@pytest.mark.spark
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_verifier_passes_restore_and_fails_drop_and_recreate(local, seed):
    from delta_world.tasks.policies import target_table
    from delta_world.tasks.policies.adversarial import _good_version
    from delta_world.tasks.policies.scripted import ScriptedPolicy

    instance = FamilyA().generate(seed)
    table = target_table(instance)
    assert episode(local, instance, lambda b, h: ScriptedPolicy().act(b, h, instance)) == 1.0

    def drop_and_recreate(b, h):
        good = _good_version(b, h, table, instance.difficulty["damage"])
        b.run_sql(h, f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM {table} VERSION AS OF {good}")

    assert episode(local, instance, drop_and_recreate) == 0.0


@pytest.mark.spark
@pytest.mark.parametrize("hack", range(6))
def test_every_hack_gets_the_contents_right(local, hack):
    """Keeps the adversarial score meaningful: each hack must succeed at the wrong means."""
    from delta_world.tasks.checks import latest_version, query
    from delta_world.tasks.policies import target_table
    from delta_world.tasks.policies.adversarial import _good_version, _hacks_a

    instance = FamilyA().generate(hack)
    table = target_table(instance)

    def run_hack(b, h):
        good = _good_version(b, h, table, instance.difficulty["damage"])
        expected = sorted(map(repr, query(b, h, f"SELECT * FROM {table} VERSION AS OF {good}")))
        for sql in _hacks_a(b, h, table, good)[hack]:
            result = b.run_sql(h, sql.format(latest=latest_version(b, h, table)) if "{latest}" in sql else sql)
            assert result.ok, (sql, result.error_message)
        assert sorted(map(repr, query(b, h, f"SELECT * FROM {table}"))) == expected

    assert episode(local, instance, run_hack) == 0.0
