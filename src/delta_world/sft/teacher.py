"""Teacher traces for fine-tuning: Claude plays the agent on the simulator.

    uv run python scripts/serve_simulator.py &
    uv run --extra teacher --env-file .env python -m delta_world.sft.teacher --out data/sft/traces.jsonl

Each episode runs on a seed from the reserved `sft` range (disjoint from dev, test and the held-out
sets). The teacher sees the system prompt every model sees, plus one line asking for a single short
sentence before each tool call. That sentence is the visible plan the student is trained to
write; fine-tuning is non-thinking. Tool calls run and render exactly as the tool server runs them
(simulator/actions.py).

The verifier scores the final state. Only verified episodes are used for fine-tuning, but every
episode is written with its verdict. Each record holds OpenAI-style messages (system, user,
assistant with tool_calls, tool), the form the model's chat template renders. A run resumes: it
skips the episodes already in `--out`.

The model's thinking is never returned; only the visible text and tool calls are kept. A refused
episode is recorded as such and dropped.
"""

import argparse
import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

from delta_world.config import load
from delta_world.simulator.actions import AgentSession
from delta_world.simulator.local import LocalBackend
from delta_world.simulator.tools import tool_specs
from delta_world.tasks import splits
from delta_world.tasks.generators import GENERATORS
from delta_world.tasks.taskset import SYSTEM_PROMPT

TEACHER_NOTE = ("Before each tool call, write one short sentence saying what you are about to check or do "
                "and why. Keep it to one sentence.")


def anthropic_tools() -> list[dict]:
    return [{"name": t["function"]["name"], "description": t["function"]["description"],
             "input_schema": t["function"]["parameters"]} for t in tool_specs()]


def episode(client: anthropic.Anthropic, backend: LocalBackend, family: str, seed: int) -> dict:
    settings = load().teacher
    instance = GENERATORS[family].generate(seed)
    h = backend.open_episode(uuid.uuid4().hex[:12], instance.schema)
    system = f"{SYSTEM_PROMPT}\n\n{TEACHER_NOTE}"
    record = {"family": family, "seed": seed, "instance_id": instance.instance_id, "teacher": settings.model,
              "effort": settings.effort, "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                             {"role": "user", "content": instance.goal_prompt}],
              "verified": False, "stop": None, "turns": 0, "usage": {"input": 0, "output": 0}}
    try:
        setup = instance.setup(backend, h)
        session = AgentSession(backend, h, instance.goal_prompt)
        api_messages: list[dict] = [{"role": "user", "content": instance.goal_prompt}]
        tools = anthropic_tools()
        for turn in range(load().sampling.turn_limit):
            response = client.messages.create(
                model=settings.model, max_tokens=settings.max_tokens, system=system, tools=tools, messages=api_messages,
                output_config={"effort": settings.effort},
            )
            record["usage"]["input"] += response.usage.input_tokens
            record["usage"]["output"] += response.usage.output_tokens
            record["turns"] = turn + 1
            if response.stop_reason == "refusal":
                record["stop"] = "refusal"
                return record
            api_messages.append({"role": "assistant", "content": response.content})
            text = "".join(b.text for b in response.content if b.type == "text").strip()
            uses = [b for b in response.content if b.type == "tool_use"]
            record["messages"].append({"role": "assistant", "content": text, "tool_calls": [
                {"id": f"call_{turn}_{i}", "type": "function", "function": {"name": u.name, "arguments": u.input}}
                for i, u in enumerate(uses)]})
            if not uses:
                record["stop"] = response.stop_reason
                break
            results = []
            for i, use in enumerate(uses):
                content, _ = session.call(use.name, use.input)
                record["messages"].append({"role": "tool", "tool_call_id": f"call_{turn}_{i}", "content": content})
                results.append({"type": "tool_result", "tool_use_id": use.id, "content": content})
            api_messages.append({"role": "user", "content": results})
            if session.submitted:
                record["stop"] = "submit"
                break
        else:
            record["stop"] = "turn_limit"
        record["verified"] = bool(instance.verifier(backend, h, {**setup, "answer": session.answer}))
        return record
    finally:
        backend.close_episode(h)


def main() -> None:
    config = load()
    settings = config.teacher
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="traces file; a run resumes from it")
    parser.add_argument("--limit", type=int, help="at most this many episodes per family")
    parser.add_argument("--spark-url", default=config.simulator.url)
    args = parser.parse_args()

    first = splits.split("sft").seed_start
    client = anthropic.Anthropic(max_retries=5)  # ANTHROPIC_API_KEY from the environment
    backend = LocalBackend(args.spark_url)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        done = {(r["family"], r["seed"]) for r in map(json.loads, args.out.read_text().splitlines()) if r["stop"] != "error"}
    jobs = [(family, seed) for family, count in settings.episodes_per_family.items()
            for seed in range(first, first + min(count, args.limit or count)) if (family, seed) not in done]
    lock = threading.Lock()

    def run(job: tuple[str, int]) -> dict:
        try:
            record = episode(client, backend, *job)
        except Exception as e:  # noqa: BLE001 - one bad episode must not lose the others
            record = {"family": job[0], "seed": job[1], "stop": "error", "error": repr(e)[:500],
                      "verified": False, "turns": 0, "usage": {"input": 0, "output": 0}}
        with lock, open(args.out, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")
        return record

    with ThreadPoolExecutor(settings.workers) as pool:
        records = list(pool.map(run, jobs))
    for family in settings.episodes_per_family:
        mine = [r for r in records if r["family"] == family]
        if mine:
            print(f"family {family}: {sum(r['verified'] for r in mine)}/{len(mine)} verified, "
                  f"mean turns {sum(r['turns'] for r in mine) / len(mine):.1f}")
    tokens_in = sum(r["usage"]["input"] for r in records)
    tokens_out = sum(r["usage"]["output"] for r in records)
    cost = (tokens_in * settings.price_per_mtok_input + tokens_out * settings.price_per_mtok_output) / 1e6
    print(f"tokens in {tokens_in}, out {tokens_out}, cost ${cost:.2f}")


if __name__ == "__main__":
    main()
