"""The fixed scenarios on the simulator against the golden files from a real workspace.

Every field-level difference must carry a label in fidelity/labels.json (emulate, template or gap),
and every label must still match a difference: when the shim starts emulating something, its label
goes.
"""

from pathlib import Path

import pytest
from fidelity.compare import diff_capture, label_of, load_labels, matches

GOLDEN = Path(__file__).parent / "fidelity/golden"

pytest.importorskip("pyspark")


@pytest.fixture(scope="module")
def diffs(local, tmp_path_factory):
    from fidelity.capture import capture

    out = tmp_path_factory.mktemp("capture")
    capture(local, out)
    return diff_capture(GOLDEN, out)


@pytest.mark.spark
def test_every_difference_is_labelled(diffs):
    labels = load_labels()
    unlabelled = [f"{d.path}: real={d.real!r} local={d.local!r}" for d in diffs if label_of(d, labels) is None]
    assert not unlabelled, "\n".join(unlabelled[:30])


@pytest.mark.spark
def test_every_label_still_applies(diffs):
    stale = [entry.pattern for entry in load_labels() if not any(matches(d, entry) for d in diffs)]
    assert not stale, f"labels that match no difference any more (remove them): {stale}"
