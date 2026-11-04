"""Held-out observation CE reads vf-eval traces and compares models on the same tokens."""

import json

import pytest

from delta_world.evaluation.obs_ce import ce, episodes, paired_bootstrap, score


def _record(instance_id: str, ok: bool = True) -> dict:
    return {"ok": ok, "errors": [] if ok else ["boom"], "traces": [{
        "nodes": [{"message": {"role": "user", "content": "hi", "tool_calls": None}},
                  {"message": {"role": "assistant", "content": "", "tool_calls": [
                      {"id": "c1", "type": "function", "name": "run_sql", "arguments": "{}"}]}}],
        "info": {"delta_world": {"instance_id": instance_id, "observations": [{"text": "x", "spans": [], "obs_type": "error"}]}}}]}


def test_first_rollout_per_instance_without_errors(tmp_path):
    path = tmp_path / "traces.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in [_record("A-s1"), _record("A-s1"), _record("B-s1", ok=False)]))
    out = episodes(path)
    assert [e["instance_id"] for e in out] == ["A-s1"]
    call = out[0]["messages"][1]["tool_calls"][0]
    assert call["function"] == {"name": "run_sql", "arguments": "{}"}  # the renderer's (OpenAI) shape
    assert "tool_calls" not in out[0]["messages"][0]


def test_ce_is_token_weighted_and_keep_selects_the_training_target():
    items = [{"instance_id": "A-s1", "positions": [(5, 0, "error", True), (6, 0, "error", False)]},
             {"instance_id": "B-s1", "positions": [(9, 0, "query_result", True)]}]
    tokens = score(items, [[-1.0, -3.0], [-2.0]])
    assert ce(tokens, keep_only=True) == pytest.approx(1.5)
    assert ce(tokens, keep_only=False) == pytest.approx(2.0)


def test_paired_bootstrap_sign_is_b_minus_a():
    a = [{"instance_id": f"I{i}", "keep": True, "nll": 2.0} for i in range(20)]
    b = [{**t, "nll": 1.5} for t in a]
    est, lo, hi = paired_bootstrap(a, b, keep_only=True, reps=200)
    assert est == pytest.approx(-0.5) and lo == pytest.approx(-0.5) and hi == pytest.approx(-0.5)
