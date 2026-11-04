"""The pass@k estimator against hand-computed values, the bootstrap and seed spread."""

import math

import pytest

from delta_world.evaluation.stats import across_seeds, mean_pass_at_k, paired_bootstrap, pass_at_k


@pytest.mark.parametrize("n,c,k,expected", [
    (4, 0, 1, 0.0),
    (4, 1, 1, 0.25),
    (4, 3, 1, 0.75),
    (4, 4, 4, 1.0),
    (4, 1, 4, 1.0),  # any correct sample among all four
    (4, 0, 4, 0.0),
    (4, 1, 2, 0.5),  # 1 - C(3,2)/C(4,2) = 1 - 3/6
    (4, 2, 2, 5 / 6),  # 1 - C(2,2)/C(4,2) = 1 - 1/6
    (10, 3, 5, 1 - 21 / 252),  # 1 - C(7,5)/C(10,5)
    (5, 3, 3, 1.0),  # n - c < k: every draw of three hits a correct one
])
def test_pass_at_k_hand_computed(n, c, k, expected):
    assert pass_at_k(n, c, k) == pytest.approx(expected)


def test_pass_at_1_is_the_mean_of_c_over_n():
    results = {"a": (4, 1), "b": (4, 4), "c": (4, 0), "d": (4, 2)}
    assert mean_pass_at_k(results, 1) == pytest.approx((0.25 + 1 + 0 + 0.5) / 4)
    assert mean_pass_at_k(results, 4) == pytest.approx(3 / 4)


@pytest.mark.parametrize("n,c,k", [(4, 5, 1), (4, -1, 1), (4, 1, 0), (4, 1, 5)])
def test_pass_at_k_rejects_impossible_counts(n, c, k):
    with pytest.raises(ValueError):
        pass_at_k(n, c, k)


def test_paired_bootstrap_brackets_the_difference_and_is_reproducible():
    a = {f"i{j}": (4, 1) for j in range(50)}
    b = {f"i{j}": (4, 3 if j % 2 else 1) for j in range(50)}  # +0.5 on half the instances
    interval = paired_bootstrap(a, b, resamples=2000)
    assert interval.estimate == pytest.approx(0.25)
    assert interval.low < 0.25 < interval.high
    assert interval.low > 0  # a real improvement on paired instances
    assert paired_bootstrap(a, b, resamples=2000) == interval  # fixed seed


def test_paired_bootstrap_of_identical_arms_is_zero():
    a = {f"i{j}": (4, j % 5) for j in range(40)}
    assert paired_bootstrap(a, dict(a), resamples=500).estimate == 0.0


def test_paired_bootstrap_needs_the_same_instances():
    with pytest.raises(ValueError):
        paired_bootstrap({"x": (4, 1)}, {"y": (4, 1)})


def test_across_seeds_reports_sample_std():
    spread = across_seeds([0.20, 0.30, 0.25])
    assert spread.mean == pytest.approx(0.25)
    assert spread.std == pytest.approx(0.05)
    assert math.isnan(across_seeds([0.3]).std)
