"""The evaluation harness: a model on a frozen split, scored by pass@k per family.

    uv run python -m delta_world.evaluation.run_eval --model <name> --base-url <url>/v1 --split dev

Thin by design. Generation and verification run through the verifiers taskset (`vf-eval`): the
verifier runs after each episode in its own session, with no agent access. This module:

1. checks the splits against their frozen manifest (`splits.verify`);
2. runs `evaluation.samples` samples per instance at the sampler training used (`sampling`);
3. computes the unbiased pass@1 and pass@k per family and overall, with bootstrap CIs over
   instances (`stats`), and writes per-instance counts plus a summary.

A rollout that errored (infrastructure, not the model) is counted and reported, and scored as a
failure.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from delta_world.config import load
from delta_world.evaluation import stats
from delta_world.tasks import splits
from delta_world.tasks.generators import GENERATORS


def rollouts(path: Path) -> list[dict]:
    """One record per rollout from a vf-eval traces.jsonl."""
    out = []
    with open(path) as f:
        for line in f:
            episode = json.loads(line)
            # A rollout that failed before setup has no info; its task still names the instance.
            task = episode.get("task") or {}
            for trace in episode.get("traces") or [{}]:
                info = (trace.get("info") or {}).get("delta_world", {})
                solved = ((trace.get("rewards") or {}).get("solved") or {}).get("score")
                instance_id = info.get("instance_id") or task.get("key")
                out.append({
                    "instance_id": instance_id,
                    "family": info.get("family") or (task.get("data") or {}).get("family") or (instance_id or "?-")[0],
                    "solved": bool(solved),
                    "errored": not episode.get("ok", True) or bool(episode.get("errors")) or bool(episode.get("is_timeout")),
                    "turns": trace.get("num_turns"),
                })
    return out


def score(records: list[dict], k: int) -> dict:
    """Per-instance (n, c), and pass@1 / pass@k per family and overall with bootstrap CIs."""
    per_instance: dict[str, list[bool]] = defaultdict(list)
    family_of: dict[str, str] = {}
    for r in records:
        if r["instance_id"] is None:
            continue
        per_instance[r["instance_id"]].append(r["solved"])
        family_of[r["instance_id"]] = r["family"]
    counts = {i: (len(v), sum(v)) for i, v in per_instance.items()}
    if any(n != k for n, _ in counts.values()):
        short = {i: n for i, (n, _) in counts.items() if n != k}
        raise ValueError(f"instances without exactly k={k} samples: {short}")

    def block(ids: list[str]) -> dict:
        subset = {i: counts[i] for i in ids}
        p1 = stats.bootstrap_interval(subset, 1)
        return {"instances": len(ids), "pass@1": round(p1.estimate, 4), "pass@1_ci": [round(p1.low, 4), round(p1.high, 4)],
                f"pass@{k}": round(stats.mean_pass_at_k(subset, k), 4)}

    families = sorted({family_of[i] for i in counts})
    return {
        "overall": block(sorted(counts)),
        "by_family": {f: block([i for i in counts if family_of[i] == f]) for f in families},
        "errored_rollouts": sum(r["errored"] for r in records),
        "rollouts": len(records),
        "instances": counts,
    }


def main() -> None:
    config = load()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key-var", default="OPENAI_API_KEY")
    parser.add_argument("--split", default="dev", choices=[s.name for s in splits.SPLITS if s.count])
    parser.add_argument("--per-family", type=int, default=config.evaluation.per_family)
    parser.add_argument("--families", nargs="+", default=sorted(GENERATORS))
    parser.add_argument("-k", type=int, default=config.evaluation.samples)
    parser.add_argument("--concurrency", type=int, default=config.evaluation.concurrency)
    parser.add_argument("--spark-url", default=config.simulator.url)
    parser.add_argument("--out", type=Path, default=Path(config.evaluation.output_dir))
    parser.add_argument("--name")
    parser.add_argument("--score-only", action="store_true", help="re-score an existing run's traces")
    args = parser.parse_args()

    splits.verify()
    split = splits.split(args.split)
    if args.per_family > split.count:
        raise SystemExit(f"{args.split} has {split.count} instances per family")
    sampling = config.sampling
    name = args.name or f"{args.model.replace('/', '_')}-{args.split}"
    env = {**os.environ}
    env.setdefault(args.api_key_var, "local")
    cmd = [
        "vf-eval", "delta-world", "-m", args.model,
        "--client.base-url", args.base_url, "--client.api-key-var", args.api_key_var,
        "--env.agent.harness.id", "null", "--env.agent.runtime.type", "subprocess",
        "--env.taskset.families", json.dumps(args.families),
        "--env.taskset.seed-start", str(split.seed_start), "--env.taskset.num-tasks", str(args.per_family),
        "--env.taskset.task.spark-url", args.spark_url,
        "--env.taskset.task.max-turns", str(sampling.turn_limit), "--env.taskset.task.hard", json.dumps(split.hard),
        "-n", str(args.per_family * len(args.families)), "-r", str(args.k), "-c", str(args.concurrency),
        "--sampling.max-tokens", str(sampling.max_new_tokens),
        "--sampling.temperature", str(sampling.temperature), "--sampling.top-p", str(sampling.top_p),
        "-o", str(args.out), "--run.name", name, "--clean", "true",
        "--no-push",  # otherwise vf-eval uploads the run to Prime Intellect whenever it finds a key or a login
    ]
    start = time.monotonic()
    if not args.score_only:
        subprocess.run(cmd, check=True, env=env, stdout=sys.stderr)
    elapsed = time.monotonic() - start if not args.score_only else None
    result = score(rollouts(args.out / name / "traces.jsonl"), args.k)
    summary = {"model": args.model, "split": args.split, "hard": split.hard, "k": args.k,
               "sampling": {"temperature": sampling.temperature, "top_p": sampling.top_p},
               "turn_limit": sampling.turn_limit, "max_tokens": sampling.max_new_tokens,
               "wall_clock_s": round(elapsed) if elapsed is not None else None,
               **{key: value for key, value in result.items() if key != "instances"}}
    (args.out / name / "instances.json").write_text(json.dumps(result["instances"], indent=1))
    (args.out / name / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
