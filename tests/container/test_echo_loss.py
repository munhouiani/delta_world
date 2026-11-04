"""The ECHO loss, inside NeMo RL's image (`modal_app/container_tests.py`).

The loss must equal the authors' formula (microsoft/echo-rl, `world_modeling/loss.py`,
re-implemented below), sum correctly over microbatches, and at weight 0 equal ClippedPGLossFn under
per-token and per-sequence aggregation. The mask must be covered (CE only on kept observation
tokens, never on action or scaffold), and a -inf logprob on a masked-out token must leave the loss
finite.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nemo_rl")

from nemo_rl.algorithms.loss.loss_functions import ClippedPGLossConfig, ClippedPGLossFn

from delta_world.rl.echo import EchoLossFn, attach_ce_masks, ce_global_toks

T = 12


def _config(token_level_loss: bool = True) -> ClippedPGLossConfig:
    return ClippedPGLossConfig(
        reference_policy_kl_penalty=0.0, ratio_clip_min=0.2, ratio_clip_max=0.2, ratio_clip_c=None,
        use_on_policy_kl_approximation=False, use_importance_sampling_correction=False,
        token_level_loss=token_level_loss,
    )


def _batch(token_mask, ce_mask, seed=0):
    g = torch.Generator().manual_seed(seed)
    b = len(token_mask)
    data = {
        "token_mask": torch.tensor(token_mask, dtype=torch.float32),
        "ce_mask": torch.tensor(ce_mask, dtype=torch.float32),
        "sample_mask": torch.ones(b),
        "advantages": torch.randn(b, T, generator=g),
        "prev_logprobs": -torch.rand(b, T, generator=g),
        "generation_logprobs": -torch.rand(b, T, generator=g),
        "input_ids": torch.zeros(b, T, dtype=torch.long),
    }
    data["ce_global_toks"] = ce_global_toks(data).expand(b).clone()
    data["ce_denom"] = torch.full((b, T), 2.0)
    logprobs = -torch.rand(b, T - 1, generator=g)
    return data, logprobs


def _globals(data):
    toks = torch.sum(data["token_mask"][:, 1:] * data["sample_mask"].unsqueeze(-1))
    return torch.sum(data["sample_mask"]), toks


ROW_RL = [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1]
ROW_CE = [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0]


def test_the_per_token_metric_is_the_mean_nll_of_the_kept_tokens_only():
    data, lp = _batch([ROW_RL], [ROW_CE])
    seqs, toks = _globals(data)
    _, metrics = EchoLossFn(_config(), ce_weight=1.0)(lp, data, seqs, toks)
    kept = torch.tensor(ROW_CE[1:], dtype=torch.bool)
    assert metrics["ce_per_token"] == pytest.approx((-lp[0][kept]).mean().item(), rel=1e-5)
    assert metrics["ce_tokens"] == sum(ROW_CE[1:])



def test_a_batch_with_no_ce_tokens_is_plain_clipped_pg():
    data, lp = _batch([ROW_RL], [[0] * T])
    seqs, toks = _globals(data)
    base, _ = ClippedPGLossFn(_config())(lp, data, seqs, toks)
    echo, metrics = EchoLossFn(_config(), ce_weight=0.03)(lp, data, seqs, toks)
    assert torch.equal(base, echo) and metrics["loss_ce"] == 0 and metrics["ce_tokens"] == 0


def test_the_per_token_metric_is_unchanged_when_unrelated_rl_tokens_join_the_batch():
    one, lp_one = _batch([ROW_RL], [ROW_CE])
    _, ce_one = EchoLossFn(_config(), ce_weight=1.0)(lp_one, one, *_globals(one))
    extra_rl = [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0]  # a second sample with RL tokens, no CE tokens
    two, lp_two = _batch([ROW_RL, extra_rl], [ROW_CE, [0] * T])
    lp_two[0] = lp_one[0]
    two["advantages"][0], two["prev_logprobs"][0], two["generation_logprobs"][0] = (
        one["advantages"][0], one["prev_logprobs"][0], one["generation_logprobs"][0])
    _, ce_two = EchoLossFn(_config(), ce_weight=1.0)(lp_two, two, *_globals(two))
    assert ce_two["ce_per_token"] == pytest.approx(ce_one["ce_per_token"], rel=1e-6)
    assert ce_two["loss_rl"] != pytest.approx(ce_one["loss_rl"])


def test_a_neg_inf_logprob_outside_the_masks_stays_out():
    data, lp = _batch([ROW_RL], [ROW_CE])
    lp[0, 0] = float("-inf")  # position 1: neither RL nor CE
    loss, _ = EchoLossFn(_config(), ce_weight=1.0)(lp, data, *_globals(data))
    assert torch.isfinite(loss)


def test_attach_ce_masks_puts_keep_masks_on_observations_in_order():
    ids = lambda n: torch.arange(n)
    log = [{"role": "user", "token_ids": ids(5)}, {"role": "assistant", "token_ids": ids(3)},
           {"role": "tool", "token_ids": ids(4)}, {"role": "assistant", "token_ids": ids(2)},
           {"role": "tool", "token_ids": ids(3)}]
    batch = {"message_log": [log], "extra_env_info": [{"keep_masks": [[0, 1, 1, 0], [1, 0, 0]]}]}
    attach_ce_masks(batch)
    assert [m["ce_mask"].tolist() for m in log] == [[0] * 5, [0] * 3, [0, 1, 1, 0], [0] * 2, [1, 0, 0]]
    batch["extra_env_info"][0]["keep_masks"][1] = [1, 0]
    with pytest.raises(AssertionError):
        attach_ce_masks(batch)


def test_the_worker_patch_adds_the_ce_normalizer_per_global_batch():
    from delta_world.rl.echo import with_ce_global_toks

    batch = {"ce_mask": torch.tensor([ROW_CE, [0] * T], dtype=torch.float32),
             "token_mask": torch.tensor([ROW_RL, ROW_RL], dtype=torch.float32), "sample_mask": torch.tensor([1.0, 0.0])}

    def original(data, loss_fn, dp_group, *, batch_idx, batch_size):
        return {"batch": dict(data), "global_valid_seqs": torch.tensor(1.0), "global_valid_toks": torch.tensor(5.0)}

    result = with_ce_global_toks(original)(batch, None, None, batch_idx=0, batch_size=2)
    assert result["batch"]["ce_global_toks"].tolist() == [2.0, 2.0]  # sample 2 is masked out
    assert result["global_valid_toks"].item() == 5.0  # the RL normalizer is untouched


def test_the_worker_patch_installs_on_the_megatron_worker():
    try:
        from nemo_rl.models.policy.workers import megatron_policy_worker
    except Exception as e:  # noqa: BLE001 - Megatron may need a GPU to import
        pytest.skip(f"megatron worker does not import here: {e!r}")
    from delta_world.rl.echo import install_worker_patches

    install_worker_patches()
    install_worker_patches()  # idempotent
    assert getattr(megatron_policy_worker.process_global_batch, "_echo", False)


def test_the_ray_environment_gets_completion_ids_through_calculate_rewards():
    """Through NeMo RL's own calculate_rewards, which strips messages to role and content
    unless send_token_ids() is installed (the first shakedown failed on exactly this)."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    ray = pytest.importorskip("ray")
    from nemo_rl.environments.interfaces import EnvironmentReturn

    seen = []

    class Stub(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            seen.append((self.path, self.headers["authorization"], body["completion_ids"]))
            if body["completion_ids"] == [9]:  # the service fails this one
                self.send_response(500)
                self.send_header("content-length", "0")
                self.end_headers()
                return
            done = body["metadata"]["turns"] >= 1
            reply = {"observation": "" if done else "<obs>", "observation_ids": [], "reward": 1.0 if done else 0.0,
                     "terminated": done, "metadata": {**body["metadata"], "turns": body["metadata"]["turns"] + 1}}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    import os

    os.environ["DW_SERVICE_TOKEN"] = "t0k"
    ray.init(num_cpus=2, include_dashboard=False, ignore_reinit_error=True,
             runtime_env={"env_vars": {"DW_SERVICE_TOKEN": "t0k"}})
    try:
        from nemo_rl.experience.rollouts import calculate_rewards

        from delta_world.rl.ray_env import DeltaWorldEnvironment, send_token_ids

        send_token_ids()
        send_token_ids()  # idempotent
        env = DeltaWorldEnvironment.remote({"service_url": f"http://127.0.0.1:{server.server_port}"})
        logs = [[{"role": "user", "content": "go", "token_ids": torch.tensor([1, 2])},
                 {"role": "assistant", "content": "a", "token_ids": torch.tensor([5, 6, 7])}],
                [{"role": "user", "content": "go", "token_ids": torch.tensor([1, 2])},
                 {"role": "assistant", "content": "b", "token_ids": torch.tensor([8])}],
                [{"role": "user", "content": "go", "token_ids": torch.tensor([1, 2])},
                 {"role": "assistant", "content": "c", "token_ids": torch.tensor([9])}]]
        batch = {"message_log": logs, "task_name": ["delta_world"] * 3,
                 "extra_env_info": [{"turns": 0}, {"turns": 1}, {"turns": 0}]}
        out = calculate_rewards(batch, {"delta_world": env})
        assert isinstance(out, EnvironmentReturn)
        # The failed call ends only its own episode, with reward 0; the others are untouched.
        assert out.terminateds.tolist() == [False, True, True] and out.rewards.tolist() == [0.0, 1.0, 0.0]
        assert "env_error" in out.metadata[2]
        _, metrics = ray.get(env.global_post_process_and_metrics.remote({"total_reward": out.rewards}))
        assert metrics["env_errors"] == 1
        assert out.observations[0] == {"role": "tool", "content": "<obs>"}
        assert sorted(s[2] for s in seen) == [[5, 6, 7], [8], [9]] and {s[1] for s in seen} == {"Bearer t0k"}
    finally:
        ray.shutdown()
        server.shutdown()


def test_arguments_leave_the_hydra_overrides_alone():
    from delta_world.rl.train_grpo import arguments

    args, overrides = arguments().parse_known_args(
        ["--config", "c.yaml", "--service-url", "u", "--ce-weight", "0.02", "--concurrency", "32",
         "cluster.gpus_per_node=1", "grpo.max_num_steps=40"])
    assert (args.ce_weight, args.concurrency) == (0.02, 32)
    assert overrides == ["cluster.gpus_per_node=1", "grpo.max_num_steps=40"]



ROWS_CE = [ROW_CE, [0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0], [0] * T]  # the third sample has no CE tokens
OBS = [5.0, 9.0, 4.0]  # each sample's |O|: all its tool-content tokens, so at least its CE tokens


def _full_batch(seed=0):
    data, lp = _batch([ROW_RL] * 3, ROWS_CE, seed)
    data["ce_denom"] = torch.tensor([[o] * T for o in OBS])
    return data, lp


def _reference(lp, ce_mask, obs):
    """microsoft/echo-rl `compute_world_model_loss` with loss_reduction "sequence_mean" and
    world_loss_normalization "full_observation_tokens", times the worker's world_loss_weight of
    1/len(data): per sample, sum(-logprob * mask) / (|O| + 1e-3), summed, over the batch size."""
    mask = torch.tensor(ce_mask, dtype=torch.float32)[:, 1:]
    denom = torch.tensor(obs).unsqueeze(-1) + 1e-3
    return ((-lp * mask) / denom).sum() / len(obs)


@pytest.mark.parametrize("token_level_loss", [True, False])
def test_zero_weight_is_clipped_pg_exactly(token_level_loss):
    data, lp = _full_batch()
    seqs, toks = _globals(data)
    base, _ = ClippedPGLossFn(_config(token_level_loss))(lp, data, seqs, toks)
    echo, metrics = EchoLossFn(_config(token_level_loss), ce_weight=0.0)(lp, data, seqs, toks)
    assert torch.equal(base, echo) and metrics["loss_ce"] > 0


def test_ce_is_the_authors_formula():
    data, lp = _full_batch()
    loss, metrics = EchoLossFn(_config(False), ce_weight=1.0)(lp, data, *_globals(data))
    assert metrics["loss_ce"] == pytest.approx(_reference(lp, ROWS_CE, OBS).item(), rel=1e-5)
    assert loss.item() == pytest.approx(metrics["loss_rl"] + metrics["loss_ce"], rel=1e-5)
    kept = torch.tensor(ROWS_CE, dtype=torch.bool)[:, 1:]
    assert metrics["ce_per_token"] == pytest.approx((-lp[kept]).mean().item(), rel=1e-5)


def test_microbatches_sum_to_the_full_batch():
    """NeMo RL sums per-microbatch losses, each normalized by global counts."""
    data, lp = _full_batch()
    seqs, toks = _globals(data)
    loss_fn = EchoLossFn(_config(False), ce_weight=1.0)
    _, whole = loss_fn(lp, data, seqs, toks)
    parts = 0.0
    for i in range(len(OBS)):
        micro = {k: (v[i:i + 1] if torch.is_tensor(v) and v.dim() > 0 else v) for k, v in data.items()}
        _, m = loss_fn(lp[i:i + 1], micro, seqs, toks)
        parts += m["loss_ce"]
    assert parts == pytest.approx(whole["loss_ce"], rel=1e-5)


def test_masked_out_samples_add_nothing():
    data, lp = _full_batch()
    data["sample_mask"] = torch.tensor([1.0, 0.0, 1.0])
    seqs, toks = _globals(data)
    _, metrics = EchoLossFn(_config(False), ce_weight=1.0)(lp, data, seqs, toks)
    expected = _reference(lp[[0]], [ROWS_CE[0]], [OBS[0]]).item() / 2  # one of two valid sequences
    assert metrics["loss_ce"] == pytest.approx(expected, rel=1e-5)


def test_attach_ce_masks_puts_the_observation_length_on_every_message():
    ids = lambda n: torch.arange(n)
    log = [{"role": "user", "token_ids": ids(5)}, {"role": "assistant", "token_ids": ids(3)},
           {"role": "tool", "token_ids": ids(4)}]
    batch = {"message_log": [log], "extra_env_info": [{"keep_masks": [[0, 1, 1, 0]], "obs_tokens": 3}]}
    attach_ce_masks(batch)
    assert [m["ce_denom"].tolist() for m in log] == [[3] * 5, [3] * 3, [3] * 4]
