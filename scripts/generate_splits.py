"""Materialize the evaluation splits and freeze their manifest.

    uv run python scripts/generate_splits.py [--out data/splits]

Writes each split's instance records to data/splits/<split>.jsonl (gitignored) and the manifest
of checksums to src/delta_world/tasks/splits.json (committed). Refreezing is a deliberate act: do it
when a generator's version is bumped, and never between runs that are compared.
"""

import argparse
import json
from pathlib import Path

from delta_world.tasks.splits import MANIFEST, materialize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/splits"))
    args = parser.parse_args()
    frozen = materialize(args.out)
    MANIFEST.write_text(json.dumps(frozen, indent=1, sort_keys=True) + "\n")
    for name, entry in frozen.items():
        counts = {family: v["count"] for family, v in entry["families"].items()}
        print(f"{name:14s} seeds {entry['seed_range']}  {counts}")
    print(f"manifest: {MANIFEST}")


if __name__ == "__main__":
    main()
