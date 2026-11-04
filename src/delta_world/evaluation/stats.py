"""Unbiased pass@k, paired bootstrap over instances, seed aggregation.

Results are per instance: `n` samples, `c` of them correct. pass@k uses the unbiased estimator
1 - C(n-c, k) / C(n, k), averaged over instances; with k=1 it reduces to the mean of c/n.

The two variance sources stay separate:
- `paired_bootstrap`: the within-seed CI of a difference between two configurations scored on
  the same instances. Instances are resampled with replacement, the same draw for both arms,
  so instance difficulty cancels.
- `across_seeds`: the spread of a per-seed statistic, reported next to its mean, never folded
  into one interval with the bootstrap.
"""

import math
import random
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


def pass_at_k(n: int, c: int, k: int) -> float:
    """The probability that at least one of k samples drawn without replacement from n, of
    which c are correct, is correct."""
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n, got n={n} c={c} k={k}")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def mean_pass_at_k(results: Mapping[str, tuple[int, int]], k: int) -> float:
    """pass@k over instances, each `instance_id -> (n, c)`."""
    if not results:
        raise ValueError("no instances")
    return sum(pass_at_k(n, c, k) for n, c in results.values()) / len(results)


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.estimate:+.3f} [{self.low:+.3f}, {self.high:+.3f}]"


def paired_bootstrap(
    a: Mapping[str, tuple[int, int]],
    b: Mapping[str, tuple[int, int]],
    k: int = 1,
    resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Interval:
    """pass@k(b) - pass@k(a), with a percentile CI from resampling instances, both arms on
    the same draw. Both must cover the same instances."""
    if set(a) != set(b):
        raise ValueError("paired bootstrap needs both arms on the same instances")
    ids = sorted(a)
    diffs = [pass_at_k(*b[i], k) - pass_at_k(*a[i], k) for i in ids]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(resamples))
    tail = (1 - confidence) / 2
    low = means[math.floor(tail * (resamples - 1))]
    high = means[math.ceil((1 - tail) * (resamples - 1))]
    return Interval(sum(diffs) / len(diffs), low, high)


def bootstrap_interval(
    results: Mapping[str, tuple[int, int]], k: int = 1, resamples: int = 10_000, confidence: float = 0.95,
    seed: int = 0,
) -> Interval:
    """pass@k of one configuration with a percentile CI from resampling instances: the
    within-seed uncertainty only."""
    values = [pass_at_k(n, c, k) for _, (n, c) in sorted(results.items())]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(resamples))
    tail = (1 - confidence) / 2
    return Interval(sum(values) / len(values), means[math.floor(tail * (resamples - 1))],
                    means[math.ceil((1 - tail) * (resamples - 1))])


@dataclass(frozen=True)
class SeedSpread:
    mean: float
    std: float  # sample std (n - 1); NaN for a single seed, which is not a result
    seeds: int

    def __str__(self) -> str:
        return f"{self.mean:.3f} ± {self.std:.3f} ({self.seeds} seeds)"


def across_seeds(values: Sequence[float]) -> SeedSpread:
    """Mean and sample std of one statistic over training seeds."""
    if not values:
        raise ValueError("no seeds")
    std = statistics.stdev(values) if len(values) > 1 else float("nan")
    return SeedSpread(statistics.fmean(values), std, len(values))
