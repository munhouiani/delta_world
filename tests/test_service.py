"""The episode service: token-guarded, and over HTTP an episode matches the
adapter called directly."""

import pytest

pytest.importorskip("renderers")
pytest.importorskip("pyspark")

from starlette.testclient import TestClient

pytestmark = pytest.mark.spark
TOKEN = "test-token"


@pytest.fixture
def client(spark_url, monkeypatch):
    from delta_world.rl import service

    monkeypatch.setenv("DW_SERVICE_TOKEN", TOKEN)
    monkeypatch.setenv("DW_SPARK_URL", spark_url)
    service.environment.cache_clear()
    with TestClient(service.app) as c:
        yield c
    service.environment().close()
    service.environment.cache_clear()


def test_requests_without_the_token_are_refused(client):
    assert client.get("/health").json()["ok"] is True  # health only
    assert client.post("/datum", json={"family": "A", "seed": 7}).status_code == 401
    bad = {"authorization": "Bearer nope"}
    assert client.post("/step", json={}, headers=bad).status_code == 401
    assert client.get("/metrics", headers=bad).status_code == 401


def test_an_episode_over_http_scores_like_the_adapter(client, local):
    """The adapter test's script, through the service; setup is deterministic per seed, so the
    good version comes from a direct setup of the same instance."""
    import uuid

    from test_rl_env import _completion, _renderer, _script

    from delta_world.tasks.generators import GENERATORS

    instance = GENERATORS["A"].generate(7)
    h = local.open_episode(uuid.uuid4().hex[:12], instance.schema)
    try:
        setup = instance.setup(local, h)
    finally:
        local.close_episode(h)
    _, renderer = _renderer()
    auth = {"authorization": f"Bearer {TOKEN}"}
    metadata = client.post("/datum", json={"family": "A", "seed": 7}, headers=auth).json()["metadata"]
    observations = []
    for call in _script(setup):
        out = client.post("/step", json={"completion_ids": _completion(renderer, call), "metadata": metadata},
                          headers=auth).json()
        metadata = out["metadata"]
        if not out["terminated"]:
            observations.append(out["observation"])
    assert out["terminated"] and out["reward"] == 1.0
    assert len(observations) == len(_script(setup)) - 1 and all("<tool_response>" in o for o in observations)
    stats = client.get("/metrics", headers=auth).json()
    assert stats["episodes_started"] == 1 and stats["episodes_finished"] == 1 and stats["step_p50_s"] > 0


def test_a_step_past_its_budget_ends_the_episode_instead_of_hanging(monkeypatch):
    """A hung step must not hold the trainer's batch: past the budget it returns a terminal,
    zero-reward result (a /step once hung for 900 s and held the whole batch)."""
    import time

    from delta_world.rl import service

    class SlowEnv:
        def __init__(self):
            self.episodes = {}

        def step(self, completion_ids, metadata):
            time.sleep(3)

    def fake_environment():
        return SlowEnv()

    fake_environment.cache_info = lambda: type("Info", (), {"currsize": 1})()
    fake_environment.cache_clear = lambda: None
    monkeypatch.setattr(service, "environment", fake_environment)
    monkeypatch.setattr(service, "STEP_BUDGET_S", 0.3)
    monkeypatch.setenv("DW_SERVICE_TOKEN", TOKEN)
    with TestClient(service.app) as c:
        start = time.monotonic()
        body = c.post("/step", json={"completion_ids": [1], "metadata": {"episode_id": None, "turns": 0}},
                      headers={"authorization": f"Bearer {TOKEN}"}).json()
        assert time.monotonic() - start < 2
        assert c.get("/metrics", headers={"authorization": f"Bearer {TOKEN}"}).json()["steps_over_budget"] >= 1
    assert body["terminated"] and body["reward"] == 0.0 and "exceeded" in body["metadata"]["env_error"]
