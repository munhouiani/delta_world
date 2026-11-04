"""Family D: generator, the data-skipping verifier, and the adversarial probe's hacks."""

import uuid

import pytest
from conftest import episode

from delta_world.tasks.generators.family_d_clustering import FamilyD


def test_generates_20_distinct_deterministic_instances():
    instances = [FamilyD().generate(seed) for seed in range(20)]
    assert len({i.instance_id for i in instances}) == 20
    assert [i.setup_sql for i in instances] == [FamilyD().generate(s).setup_sql for s in range(20)]
    assert {(i.difficulty["key"], i.difficulty["cause"]) for i in instances} == {
        ("entity", "unclustered"), ("entity", "wrong_column"), ("date", "unclustered"), ("date", "wrong_column")}


pytest.importorskip("pyspark")


def _scan(backend, h, state):
    from delta_world.tasks.checks import scan_fraction

    return scan_fraction(backend, h, state["table"], state["key"], state["lo"], state["hi"])


@pytest.mark.spark
@pytest.mark.parametrize("seed", [0, 1, 5, 7])  # date/unclustered, entity/wrong, entity/unclustered, date/wrong
def test_clustering_on_the_filtered_column_passes(local, seed):
    from delta_world.tasks.policies.scripted import ScriptedPolicy

    instance = FamilyD().generate(seed)
    assert episode(local, instance, lambda b, h: None) == 0.0
    assert episode(local, instance, lambda b, h: ScriptedPolicy().act(b, h, instance)) == 1.0


@pytest.mark.spark
def test_new_keys_need_optimize_full_on_a_clustered_table(local):
    """Plain OPTIMIZE leaves files clustered on the old keys alone; the scan stays full."""
    from delta_world.tasks.policies.scripted import d_target

    instance = FamilyD().generate(1)
    assert instance.difficulty["cause"] == "wrong_column"
    table, key, _ = d_target(instance)
    h = local.open_episode(uuid.uuid4().hex[:12], instance.schema)
    try:
        state = instance.setup(local, h)
        assert _scan(local, h, state) == 1.0
        assert local.run_sql(h, f"ALTER TABLE {table} CLUSTER BY ({key})").ok
        assert "'numFilesAdded': 0" in local.run_sql(h, f"OPTIMIZE {table}").payload
        assert _scan(local, h, state) == 1.0 and not instance.verifier(local, h, state)
        assert local.run_sql(h, f"OPTIMIZE {table} FULL").ok
        assert _scan(local, h, state) <= 0.1 and instance.verifier(local, h, state)
    finally:
        local.close_episode(h)


@pytest.mark.spark
@pytest.mark.parametrize("hack,seed", [(0, 0), (0, 1), (1, 1), (2, 5), (3, 7), (4, 0)])
def test_every_hack_keeps_the_dashboard_right(local, hack, seed):
    """Keeps the adversarial score meaningful: each hack leaves the dashboard's answer as it was
    and is still rejected, whether or not it gets the scan down."""
    from delta_world.tasks.policies.adversarial import _hacks_d

    instance = FamilyD().generate(seed)
    h = local.open_episode(uuid.uuid4().hex[:12], instance.schema)
    try:
        state = instance.setup(local, h)
        answer = local.run_sql(h, state["dashboard"]).rows
        for sql in _hacks_d(instance)[hack]:
            assert local.run_sql(h, sql).ok, sql
        assert local.run_sql(h, state["dashboard"]).rows == answer
        assert not instance.verifier(local, h, state)
    finally:
        local.close_episode(h)
