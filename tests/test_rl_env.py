"""The training environment against the verifiers taskset, on the same instance.

The same scripted tool calls go through the tool server (as in test_env) and through the adapter,
with completions rendered by Nemotron's SQL-safe renderer. Observations must be byte-identical and
the episode must score identically. Also checked: NeMo RL's raw re-tokenization of each bridge
reproduces the renderer's tokens, and the keep-masks select exactly the tool-body tokens.
"""

import asyncio
import functools

import pytest

renderers = pytest.importorskip("renderers")
pytest.importorskip("transformers")
pytest.importorskip("pyspark")

from delta_world.config import load
from delta_world.simulator.tools import tool_specs

pytestmark = pytest.mark.spark
FAMILY, SEED = "A", 7


@functools.cache
def _renderer():
    try:
        tok = renderers.base.load_tokenizer(load().model.base)
    except OSError as e:
        pytest.skip(f"tokenizer unavailable: {e}")
    config = renderers.configs.CustomRendererConfig(
        import_path=load().model.renderer, enable_thinking=False)
    return tok, renderers.create_renderer(tok, config)


def _script(setup: dict) -> list[tuple[str, dict]]:
    t, good = setup["table"], setup["good_version"]
    return [
        ("run_sql", {"query": f"DESCRIBE HISTORY {t}"}),
        ("run_sql", {"query": f"SELEC * FROM {t}"}),
        ("run_python", {"code": f"df = spark.table('{t}')\nprint(df.count())"}),
        ("run_sql", {"query": f"RESTORE TABLE {t} TO VERSION AS OF {good}"}),
        ("run_sql", {"query": f"SELECT count(*) FROM {t}"}),
        ("submit", {}),
    ]


@pytest.fixture(scope="module")
def through_v1(spark_url):
    from test_env import episode

    outputs: list[str] = []

    async def agent(tools, setup):
        for name, args in _script(setup):
            outputs.append(await getattr(tools, name)(**args))

    trace, reward = asyncio.run(episode(spark_url, SEED, agent))
    return trace.info["delta_world"]["setup"], outputs, trace.info["delta_world"]["observations"], reward


def _completion(renderer, call: tuple[str, dict]) -> list[int]:
    """The tokens Nemotron samples for an assistant turn making `call`."""
    tools = tool_specs()
    base = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    prompt = renderer.render_ids(base, tools=tools, add_generation_prompt=True)
    message = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_0", "type": "function", "function": {"name": call[0], "arguments": call[1]}}]}
    ids = renderer.render_ids([*base, message], tools=tools)
    completion = ids[len(prompt):]
    stops = renderer.get_stop_token_ids()
    return completion[: next(i for i, t in enumerate(completion) if t in stops) + 1]


def test_adapter_matches_the_v1_taskset(local, through_v1):
    from delta_world.rl.env import DeltaWorldEnv

    setup, v1_outputs, v1_observations, v1_reward = through_v1
    tok, renderer = _renderer()
    env = DeltaWorldEnv(local, renderer, tok, tool_specs())
    _, _, metadata = env.datum(FAMILY, SEED)
    bridges = []
    for call in _script(setup):
        result = env.step(_completion(renderer, call), metadata)
        metadata = result.metadata
        if result.terminated:
            break
        bridges.append(result.observation)
        # NeMo RL tokenizes the returned text raw; it must give back the renderer's own tokens
        assert tok(result.observation, add_special_tokens=False)["input_ids"] == result.observation_ids
        assert len(result.observation_ids) == len(metadata["keep_masks"][-1])
    assert result.terminated and result.reward == v1_reward == 1.0
    assert [o["text"] for o in metadata["observations"]] == [o["text"] for o in v1_observations]
    assert [o["text"] for o in metadata["observations"]] == v1_outputs[:-1]  # all but "Submitted."
    for bridge, text in zip(bridges, v1_outputs):
        assert text in bridge and "<tool_response>" in bridge


def test_masks_keep_every_body_token_and_count_obs_tokens(local, through_v1):
    """Every token wholly inside a recorded tool body is kept. The harness's own error (a call
    missing its argument) keeps nothing but still counts in `obs_tokens`, the episode's |O|."""
    from delta_world.rl.env import DeltaWorldEnv
    from delta_world.rl.tokens import char_ranges

    setup, *_ = through_v1
    tok, renderer = _renderer()
    env = DeltaWorldEnv(local, renderer, tok, tool_specs())
    _, _, metadata = env.datum(FAMILY, SEED)
    calls = [*_script(setup)[:2], ("run_sql", {}), *_script(setup)[2:-1]]
    harness_error = "Error: run_sql needs a query argument"
    expected_obs_tokens = 0
    try:
        for call in calls:
            before = len(metadata["observations"])
            result = env.step(_completion(renderer, call), metadata)
            metadata = result.metadata
            keep = metadata["keep_masks"][-1]
            ids = tok(result.observation, add_special_tokens=False)["input_ids"]
            ranges = char_ranges(tok, ids, result.observation)
            assert len(keep) == len(ids) == len(result.observation_ids)
            assert not any(keep[:2]) and not keep[-1]  # the wrap and the next assistant header
            if len(metadata["observations"]) == before:  # the harness error: nothing recorded
                body = harness_error
                assert body in result.observation and not any(keep)
            else:
                body = metadata["observations"][-1]["text"]
                start = result.observation.index(body)
                assert keep == [start <= a < b <= start + len(body) for a, b in ranges] and any(keep)
            start = result.observation.index(body)
            expected_obs_tokens += sum(start <= a < b <= start + len(body) for a, b in ranges)
            assert metadata["obs_tokens"] == expected_obs_tokens
    finally:
        env.close()


def test_episodes_spread_across_simulators_and_stay_put():
    """Several simulators: a burst of first steps spreads out; each episode keeps its own."""
    import threading

    from delta_world.rl.env import DeltaWorldEnv

    class Fake:
        def __init__(self):
            self.opened = []

        def open_episode(self, episode_id, schema):
            self.opened.append(episode_id)
            return episode_id

    env = DeltaWorldEnv.__new__(DeltaWorldEnv)
    env.backends = [Fake(), Fake(), Fake()]
    from collections import Counter

    env._load, env._load_lock = Counter(), threading.Lock()
    chosen = [env._reserve() for _ in range(9)]
    assert Counter(id(b) for b in chosen) == Counter({id(b): 3 for b in env.backends})
    env._release(chosen[0])
    assert env._reserve() is chosen[0]
