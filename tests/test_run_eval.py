"""The harness reads vf-eval traces and scores pass@k per family."""

import json

import pytest

from delta_world.evaluation.run_eval import rollouts, score


def _episode(instance_id: str, solved: bool, ok: bool = True) -> dict:
    return {"ok": ok, "errors": [] if ok else ["boom"], "is_timeout": False, "traces": [{
        "info": {"delta_world": {"instance_id": instance_id, "family": instance_id[0]}},
        "rewards": {"solved": {"score": 1.0 if solved else 0.0}}, "num_turns": 3}]}


@pytest.fixture
def traces(tmp_path):
    rows = [("A-s1", True), ("A-s1", False), ("A-s1", False), ("A-s1", True),
            ("A-s2", False), ("A-s2", False), ("A-s2", False), ("A-s2", False),
            ("B-s1", True), ("B-s1", True), ("B-s1", True), ("B-s1", True)]
    path = tmp_path / "traces.jsonl"
    path.write_text("".join(json.dumps(_episode(i, s)) + "\n" for i, s in rows))
    return path


def test_pass_at_1_and_4_per_family(traces):
    result = score(rollouts(traces), k=4)
    assert result["by_family"]["A"]["pass@1"] == pytest.approx((0.5 + 0.0) / 2)
    assert result["by_family"]["A"]["pass@4"] == pytest.approx(0.5)
    assert result["by_family"]["B"]["pass@1"] == 1.0
    assert result["overall"]["pass@1"] == pytest.approx((0.5 + 0 + 1) / 3)
    assert result["errored_rollouts"] == 0 and result["rollouts"] == 12


def test_errored_rollouts_are_counted_and_scored_as_failures(tmp_path):
    path = tmp_path / "traces.jsonl"
    path.write_text(json.dumps(_episode("C-s1", False, ok=False)) + "\n")
    result = score(rollouts(path), k=1)
    assert result["errored_rollouts"] == 1 and result["overall"]["pass@1"] == 0.0


def test_a_missing_sample_is_an_error(traces):
    records = rollouts(traces)[:-1]
    with pytest.raises(ValueError, match="exactly k=4"):
        score(records, k=4)


def test_hard_flag_reaches_the_taskset():
    """test-ood-hard must score hard instances: the taskset builds them from splits.HARD."""
    from delta_world.tasks import splits
    from delta_world.tasks.taskset import DeltaWorldConfig, DeltaWorldTaskConfig, DeltaWorldTaskset

    seed = splits.split("test-ood-hard").seed_start
    for hard in (False, True):
        config = DeltaWorldConfig(families=["A"], seed_start=seed, num_tasks=1, task=DeltaWorldTaskConfig(hard=hard))
        task = DeltaWorldTaskset(config).load()[0]
        assert task.instance().instance_id == splits.instance("A", seed, hard).instance_id
    assert splits.instance("A", seed, True).difficulty != splits.instance("A", seed, False).difficulty


def test_a_rollout_that_failed_before_setup_still_counts_for_its_instance(tmp_path):
    """vf-eval leaves `info` empty when the model call fails first; the task key names it."""
    import json

    from delta_world.evaluation.run_eval import rollouts

    failed = {"ok": False, "errors": [], "task": {"key": "A-s100008", "data": {"family": "A", "seed": 100008}},
              "traces": [{"info": {}, "rewards": {}}]}
    path = tmp_path / "traces.jsonl"
    path.write_text(json.dumps(failed) + "\n")
    [r] = rollouts(path)
    assert (r["instance_id"], r["family"], r["solved"], r["errored"]) == ("A-s100008", "A", False, True)


def test_the_sampler_reaches_vf_eval(monkeypatch, tmp_path, capsys):
    """Evaluation samples as training did: the settings come from `sampling` in config.yaml."""
    from delta_world.config import load
    from delta_world.evaluation import run_eval

    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd

    def fake_score(*args):
        return {"overall": {}, "by_family": {}, "errored_rollouts": 0, "rollouts": 0, "instances": {}}

    monkeypatch.setattr(run_eval.subprocess, "run", fake_run)
    monkeypatch.setattr(run_eval, "rollouts", lambda path: [])
    monkeypatch.setattr(run_eval, "score", fake_score)
    monkeypatch.setattr(run_eval.splits, "verify", lambda: None)
    (tmp_path / "m-dev").mkdir()
    monkeypatch.setattr("sys.argv", ["run_eval", "--model", "m", "--base-url", "http://x/v1", "--out", str(tmp_path)])
    run_eval.main()
    sampling, cmd = load().sampling, seen["cmd"]
    assert cmd[cmd.index("--sampling.top-p") + 1] == str(sampling.top_p)
    assert cmd[cmd.index("--sampling.temperature") + 1] == str(sampling.temperature)
    assert cmd[cmd.index("--sampling.max-tokens") + 1] == str(sampling.max_new_tokens)
    assert cmd[cmd.index("--env.taskset.task.max-turns") + 1] == str(sampling.turn_limit)
    assert (tmp_path / "m-dev" / "summary.json").exists()
