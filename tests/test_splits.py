"""Disjoint seed ranges, and splits that regenerate to their frozen manifest."""

import itertools
import json

import pytest

from delta_world.tasks import splits
from delta_world.tasks.generators import GENERATORS


def test_seed_ranges_are_disjoint():
    for a, b in itertools.combinations(splits.SPLITS, 2):
        assert a.seed_stop <= b.seed_start or b.seed_stop <= a.seed_start, (a.name, b.name)
    assert all(s.seed_start + s.count <= s.seed_stop for s in splits.SPLITS)


def test_demonstrations_never_share_seeds_with_held_out_tasks():
    sft = splits.split("sft")
    for name in ("test-id", "test-ood-hard"):
        held_out = splits.split(name)
        assert sft.seed_stop <= held_out.seed_start or held_out.seed_stop <= sft.seed_start


def test_materialized_instances_stay_in_their_range():
    for s in splits.SPLITS:
        for family in GENERATORS:
            assert all(s.seed_start <= i.seed < s.seed_stop for i in splits.instances(s, family))


def test_splits_match_the_frozen_manifest():
    splits.verify()


def test_a_changed_split_is_caught(tmp_path):
    frozen = json.loads(splits.MANIFEST.read_text())
    frozen["dev"]["families"]["A"]["checksum"] = "0" * 64
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(frozen))
    with pytest.raises(splits.SplitsChanged, match="dev/A"):
        splits.verify(path)
