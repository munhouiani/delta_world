"""Paired comparison of two evaluation runs.

    uv run python -m delta_world.evaluation.compare grpo-dev echo-020-dev

Reads <evaluation.output_dir>/<run>/traces.jsonl and drops infrastructure-errored rollouts (setup
failures, harness crashes, model-server timeouts: `ok` false in the trace). Pass@1 is then taken
per instance over its clean samples. For each pair `a b`, it prints pass@1 of b - a over the
instances both runs kept, with a 95% paired-bootstrap CI over instances, overall and per family.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from delta_world.config import load


def clean(run: str) -> tuple[dict[str, tuple[int, int]], int]:
    """Per instance (clean samples, solved), and the count of errored rollouts dropped."""
    per, errored = defaultdict(lambda: [0, 0]), 0
    with open(Path(load().evaluation.output_dir) / run / "traces.jsonl") as f:
        for line in f:
            r = json.loads(line)
            bad = not r.get("ok", True) or bool(r.get("errors")) or bool(r.get("is_timeout"))
            for t in r.get("traces") or [{}]:
                if bad:
                    errored += 1
                    continue
                per[r["task"]["key"]][0] += 1
                per[r["task"]["key"]][1] += bool(((t.get("rewards") or {}).get("solved") or {}).get("score"))
    return {i: (n, c) for i, (n, c) in per.items() if n}, errored


def rate(counts: dict, ids: list[str]) -> float:
    return sum(counts[i][1] / counts[i][0] for i in ids) / len(ids)


def bootstrap(a: dict, b: dict, ids: list[str], reps: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    d = [b[i][1] / b[i][0] - a[i][1] / a[i][0] for i in ids]
    rng = random.Random(seed)
    draws = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(reps))
    return sum(d) / len(d), draws[int(0.025 * reps)], draws[int(0.975 * reps)]


def families(ids: list[str]) -> dict[str, list[str]]:
    out = defaultdict(list)
    for i in ids:
        out[i[0]].append(i)
    return dict(sorted(out.items()))


def compare(a_run: str, b_run: str) -> None:
    a, ae = clean(a_run)
    b, be = clean(b_run)
    ids = sorted(set(a) & set(b))
    est, lo, hi = bootstrap(a, b, ids)
    print(f"{b_run} - {a_run}  ({len(ids)} instances; errored dropped {ae} / {be})")
    print(f"  all  {rate(b, ids):.3f} vs {rate(a, ids):.3f}  {est:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    for fam, fids in families(ids).items():
        est, lo, hi = bootstrap(a, b, fids)
        print(f"  {fam}    {rate(b, fids):.2f} vs {rate(a, fids):.2f}  {est:+.2f} [{lo:+.2f}, {hi:+.2f}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", help="pairs of run names under evaluation.output_dir")
    args = parser.parse_args()
    if len(args.runs) % 2:
        raise SystemExit("runs come in pairs")
    for a, b in zip(args.runs[::2], args.runs[1::2]):
        compare(a, b)


if __name__ == "__main__":
    main()
