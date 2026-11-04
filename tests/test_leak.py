"""An episode's observations do not depend on what else ran on the server.

The same instance runs once alone, then again in the middle of other episodes on concurrent
sessions, several of them using the same logical schema and table names: 20 episodes on 4
sessions, and 60 on 16 (slow), which is what one simulator holds during training. Every rendered
observation, spans included, must be identical.
"""

import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from delta_world.tasks.generators import GENERATORS

pytest.importorskip("pyspark")


@pytest.mark.spark
@pytest.mark.parametrize("workers,n_others", [
    (4, 20),
    pytest.param(16, 60, marks=pytest.mark.slow),  # 8 prompts x 8 rollouts on 4 simulators
])
def test_same_instance_is_identical_around_concurrent_episodes(local, workers, n_others):
    from delta_world.tasks.policies.demo import DEMOS, Recorder

    def run(instance) -> list:
        h = local.open_episode(uuid.uuid4().hex[:12], instance.schema)
        try:
            instance.setup(local, h)
            recorder = Recorder(local, h, instance.goal_prompt)
            DEMOS[instance.family](recorder, instance)
            return [(o.text, o.spans) for o in recorder.observations]
        finally:
            local.close_episode(h)

    probe = GENERATORS["A"].generate(7)
    families = ("A", "B", "C", "E")  # D's tables are larger; its layout is covered by test_family_d
    others = [GENERATORS[families[k % len(families)]].generate(k) for k in range(n_others)]
    assert sum(i.schema == probe.schema for i in others) > 0  # some share its logical names
    alone = run(probe)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        before = [pool.submit(run, i) for i in others[: n_others // 2]]
        again = pool.submit(run, probe)
        after = [pool.submit(run, i) for i in others[n_others // 2:]]
        results = [f.result() for f in before + after]
    assert again.result() == alone
    assert all(results)
