"""Held-out observation CE, on vLLM (delta_world/evaluation/obs_ce.py).

    modal run -m modal_app.observation_ce --models sft-d25,grpo,echo-020

Needs each model's dev evaluation (step 5). Those rollouts are laid out here as training lays them
out, and each model scores the same token ids with teacher-forced prompt logprobs. Results land in
<observation_ce.output_dir>/<model>.jsonl, one record per scored token, and are compared with a
paired bootstrap over instances.
"""

import json
from pathlib import Path

import modal

from delta_world.recipes import hf_dir
from modal_app.common import config, vllm_image, volumes

settings = config.observation_ce
app = modal.App("delta-world-observation-ce", image=vllm_image())


@app.function(gpu=settings.gpu, volumes=volumes, timeout=settings.timeout_s)
def score(model: str, sequences: list[list[int]], positions: list[list[int]]) -> list[list[float]]:
    """Log-probabilities of the tokens at `positions` in each sequence, teacher-forced."""
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, dtype=config.model.dtype, max_model_len=config.model.max_sequence_tokens + 8,
              trust_remote_code=True, mamba_ssm_cache_dtype=config.vllm.ssm_cache_dtype,
              enable_prefix_caching=config.rl.vllm_prefix_caching, enforce_eager=config.rl.vllm_enforce_eager)
    outputs = llm.generate([{"prompt_token_ids": s} for s in sequences], SamplingParams(max_tokens=1, prompt_logprobs=0))
    return [[out.prompt_logprobs[p][s[p]].logprob for p in pos] for out, s, pos in zip(outputs, sequences, positions)]


def layouts(names: list[str]) -> list[dict]:
    import renderers

    from delta_world.evaluation import obs_ce
    from delta_world.simulator.tools import tool_specs

    model = config.model
    tokenizer = renderers.base.load_tokenizer(model.base)
    renderer = renderers.create_renderer(
        tokenizer, renderers.configs.CustomRendererConfig(import_path=model.renderer, enable_thinking=False))
    tools = tool_specs()
    traces = [Path(config.evaluation.output_dir) / f"{name}-dev" / "traces.jsonl" for name in names]
    return [obs_ce.layout(e, renderer, tokenizer, tools, model.max_sequence_tokens)
            for path in traces for e in obs_ce.episodes(path)]


def compare(names: list[str]) -> None:
    from delta_world.evaluation import obs_ce

    out = Path(settings.output_dir)
    tokens = {n: [json.loads(line) for line in (out / f"{n}.jsonl").read_text().splitlines()] for n in names}
    for keep_only, label in ((True, "predictable tokens"), (False, "every observation token")):
        print(f"\n{label}: {sum(t['keep'] or not keep_only for t in tokens[names[0]])} tokens")
        for name in names:
            print(f"  {name:14} {obs_ce.ce(tokens[name], keep_only):7.3f}")
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                est, low, high = obs_ce.paired_bootstrap(tokens[a], tokens[b], keep_only)
                print(f"  {b} - {a}: {est:+.3f} [{low:+.3f}, {high:+.3f}]")


@app.local_entrypoint()
def main(models: str, only_compare: bool = False) -> None:
    from delta_world.evaluation import obs_ce

    names = models.split(",")
    if not only_compare:
        items = layouts(names)
        sequences = [i["ids"] for i in items]
        positions = [[p[0] for p in i["positions"]] for i in items]
        out = Path(settings.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = [hf_dir(name) for name in names]
        for name, logprobs in zip(names, score.map(paths, kwargs={"sequences": sequences, "positions": positions})):
            records = obs_ce.score(items, logprobs)
            (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    compare(names)
