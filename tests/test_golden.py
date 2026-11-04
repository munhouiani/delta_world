"""A golden file per capture scenario, none carrying identity."""

import re
from pathlib import Path

import pytest

GOLDEN = Path(__file__).parent / "fidelity/golden"


def test_golden_file_per_scenario():
    capture = pytest.importorskip("fidelity.capture")  # imports pyspark
    assert {*capture.SCENARIOS, "maintenance"} <= {path.stem for path in GOLDEN.glob("*.json")}


@pytest.mark.parametrize("path", sorted(GOLDEN.glob("*.json")), ids=lambda p: p.stem)
def test_golden_file_carries_no_identity(path):
    text = path.read_text()
    assert "@" not in text
    assert not re.search(r"cloud\.databricks\.com|dbc-[0-9a-f]{8}", text)
