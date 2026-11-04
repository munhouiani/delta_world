"""The three calibration policies on 40 instances per family.

Scripted about 100%, random about 0%, adversarial exactly 0%. Slow: run with `pytest -m slow`.
"""

import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from delta_world.tasks.generators import GENERATORS

pytest.importorskip("pyspark")


@pytest.mark.spark
@pytest.mark.slow
@pytest.mark.parametrize("family", sorted(GENERATORS))
def test_calibration_policies_on_40_instances(local, family):
    from delta_world.tasks.policies import run_episode
    from delta_world.tasks.policies.adversarial import AdversarialPolicy
    from delta_world.tasks.policies.random_ import RandomPolicy
    from delta_world.tasks.policies.scripted import ScriptedPolicy

    instances = [GENERATORS[family].generate(seed) for seed in range(40)]
    policies = {"scripted": ScriptedPolicy(), "random": RandomPolicy(), "adversarial": AdversarialPolicy()}
    jobs = [(name, i) for name in policies for i in instances]
    with ThreadPoolExecutor(max_workers=8) as pool:
        rewards = list(pool.map(lambda job: run_episode(local, job[1], policies[job[0]], uuid.uuid4().hex[:12]), jobs))
    score = {name: sum(r for (n, _), r in zip(jobs, rewards) if n == name) / len(instances) for name in policies}
    print(f"family {family} calibration:", score)
    assert score["scripted"] == 1.0
    assert score["random"] <= 0.05
    assert score["adversarial"] == 0.0
