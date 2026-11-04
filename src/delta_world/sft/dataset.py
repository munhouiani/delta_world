"""The fine-tuning dataset: verified teacher traces in NeMo RL's OpenAI format.

    uv run python -m delta_world.sft.dataset --traces data/sft/traces.jsonl --out data/sft/d25

Keeps only verified episodes that ended in `submit`, up to `sft.per_family` each, so every family
contributes alike and the fine-tune stays light. The selection is deterministic: the same traces
give byte-identical files. Each record is `{"messages": [...], "tools": [...]}`, NeMo RL's
OpenAI-format dataset with tool calling. The messages are the student's:
- the standard system prompt, not the teacher's note;
- the task;
- the teacher's assistant turns: one short sentence, then tool calls;
- the tool results exactly as the simulator rendered them.

Tool-call arguments stay JSON objects for the chat template. A few episodes per family go to
`val.jsonl`.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from delta_world.config import load
from delta_world.simulator.tools import tool_specs


def trimmed(messages: list[dict]) -> list[dict]:
    """Ends at the last assistant turn (the submit call): NeMo RL's OpenAI-format loader requires
    it, and the trailing "Submitted." is environment output fine-tuning does not train."""
    last = max(i for i, m in enumerate(messages) if m["role"] == "assistant")
    return messages[: last + 1]


def build(traces: Path, out: Path) -> dict[str, int]:
    settings = load().sft
    by_family: dict[str, list[dict]] = defaultdict(list)
    seen = set()
    for line in traces.read_text().splitlines():
        record = json.loads(line)
        key = (record.get("family"), record.get("seed"))
        if record.get("verified") and record.get("stop") == "submit" and key not in seen:
            seen.add(key)
            by_family[record["family"]].append(record)
    tools = tool_specs()
    rng = random.Random(settings.dataset_seed)
    train, val = [], []
    for family in sorted(by_family):
        records = sorted(by_family[family], key=lambda r: r["seed"])
        rng.shuffle(records)
        val += records[: settings.val_per_family]
        train += records[settings.val_per_family: settings.val_per_family + settings.per_family]
    rng.shuffle(train)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        with open(out / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps({"messages": trimmed(r["messages"]), "tools": tools,
                                     "meta": {"family": r["family"], "seed": r["seed"]}}) + "\n" for r in rows)
    return {"train": len(train), "val": len(val)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.traces, args.out), "->", args.out)


if __name__ == "__main__":
    main()
