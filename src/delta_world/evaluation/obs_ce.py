"""Held-out observation CE in the training format: ECHO's own loss on episodes it never trained on.

This measures the term ECHO trains: the negative log-likelihood of observation tokens, in place, as
tool-response turns of the agent's conversation, token for token as NeMo RL lays them out
(`rl/env.py`):
- the prompt rendered by the training renderer;
- each assistant turn as the model's completion, through `<|im_end|>`;
- each observation as the renderer's bridge to the next turn, re-tokenized as NeMo RL does.

The episodes are dev-split evaluation rollouts (vf-eval traces), whose `info` records each
observation's text and `env_predictable` spans. Two token sets are scored:
- `keep`: the `env_predictable` tokens, the facts the action determines;
- `body`: every token of an observation body, what ECHO trains on.

Sequences are cut at training's length limit. CE is token-weighted, as training normalizes it.
"""

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from delta_world.rl.tokens import char_ranges, token_role
from delta_world.simulator.masks import ENV_PREDICTABLE


def _message(m: dict) -> dict:
    """A vf-eval message in the renderer's (OpenAI) shape."""
    m = {k: v for k, v in m.items() if v is not None}
    if m.get("tool_calls"):
        m["tool_calls"] = [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                           for c in m["tool_calls"]]
    return m


def episodes(trace_path: Path, per_instance: int = 1) -> list[dict]:
    """The first `per_instance` rollouts of each instance that ran without error: messages and
    recorded observations."""
    out, seen = [], defaultdict(int)
    with open(trace_path) as f:
        for line in f:
            record = json.loads(line)
            if not record.get("ok", True) or record.get("errors"):
                continue
            for trace in record.get("traces") or []:
                info = (trace.get("info") or {}).get("delta_world") or {}
                instance = info.get("instance_id")
                if not instance or seen[instance] >= per_instance or trace.get("errors"):
                    continue
                seen[instance] += 1
                out.append({"instance_id": instance, "messages": [_message(n["message"]) for n in trace["nodes"]],
                            "observations": info.get("observations") or []})
    return out


def layout(episode: dict, renderer: Any, tokenizer: Any, tools: list[dict], max_len: int) -> dict:
    """Token ids as training lays the episode out, and the scored positions: for each, the
    observation's index and type and whether the token is `env_predictable`."""
    messages, queue = episode["messages"], list(episode["observations"])
    ids = list(renderer.render(messages[:2], tools=tools, add_generation_prompt=True).token_ids)
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    positions: list[tuple[int, int, str, bool]] = []  # (position, observation index, type, keep)
    obs_index, i = 0, 2
    while i < len(messages) and messages[i]["role"] == "assistant" and len(ids) < max_len:
        full = list(renderer.render(messages[: i + 1], tools=tools).token_ids)
        if full[: len(ids)] != ids:
            break  # the renderer re-rendered history differently: stop rather than mislabel
        completion = full[len(ids):]
        if end_id in completion:
            completion = completion[: len(completion) - completion[::-1].index(end_id)]
        j = i + 1
        tool_messages = []
        while j < len(messages) and messages[j]["role"] == "tool":
            tool_messages.append(messages[j])
            j += 1
        if not tool_messages:
            break
        prior = ids + completion
        bridge = renderer.bridge_to_next_turn(ids, completion, tool_messages, tools=tools)
        if bridge is None or list(bridge.token_ids[: len(prior)]) != prior:
            break
        text = tokenizer.decode(bridge.token_ids[len(prior):])
        obs_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        recorded = []
        for message in tool_messages:
            while queue and not queue[0]["text"]:
                queue.pop(0)
            if queue and queue[0]["text"] in str(message.get("content", "")):
                recorded.append(queue.pop(0))
        ranges = char_ranges(tokenizer, obs_ids, text)
        if ranges is not None:
            cursor = 0
            for obs in recorded:
                body, spans = obs["text"], obs["spans"]
                start = text.find(body, cursor)
                if start < 0:
                    continue
                cursor = start + len(body)
                starts = [span[0] for span in spans]
                for t, (a, b) in enumerate(ranges):
                    if start <= a < b <= cursor and len(prior) + t < max_len:
                        keep = token_role(body, spans, starts, a - start, b - start) == ENV_PREDICTABLE
                        positions.append((len(prior) + t, obs_index, obs.get("obs_type", "?"), keep))
                obs_index += 1
        ids = prior + obs_ids
        i = j
    return {"instance_id": episode["instance_id"], "ids": ids[:max_len], "positions": positions}


def score(items: list[dict], logprobs: list[list[float]]) -> list[dict]:
    """Per-token records: instance, observation, type, keep flag and NLL."""
    out = []
    for item, lps in zip(items, logprobs):
        for (_, obs, obs_type, keep), lp in zip(item["positions"], lps):
            out.append({"instance_id": item["instance_id"], "obs": obs, "obs_type": obs_type, "keep": keep, "nll": -lp})
    return out


def ce(tokens: list[dict], keep_only: bool) -> float:
    picked = [t["nll"] for t in tokens if t["keep"] or not keep_only]
    return sum(picked) / len(picked) if picked else float("nan")


def paired_bootstrap(a: list[dict], b: list[dict], keep_only: bool, reps: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """CE(b) - CE(a) on the same tokens, resampling episodes; token-weighted within a resample."""
    def sums(tokens):
        s = defaultdict(lambda: [0.0, 0])
        for t in tokens:
            if t["keep"] or not keep_only:
                s[t["instance_id"]][0] += t["nll"]
                s[t["instance_id"]][1] += 1
        return s

    sa, sb = sums(a), sums(b)
    keys = sorted(sa)
    rng = random.Random(seed)

    def diff(sample):
        na, nb, n = sum(sa[k][0] for k in sample), sum(sb[k][0] for k in sample), sum(sa[k][1] for k in sample)
        return (nb - na) / n if n else 0.0

    est = diff(keys)
    draws = sorted(diff([rng.choice(keys) for _ in keys]) for _ in range(reps))
    return est, draws[int(0.025 * reps)], draws[int(0.975 * reps)]

