"""Evaluation splits: seed ranges, materialization and freezing.

Splits are seed ranges, never samples from a shared pool, so no table contents, names or damage
patterns leak between them. An instance is fully determined by its family, generator version,
seed and the statements its setup runs; the frozen manifest (`splits.json`, committed) records a
checksum of those per split and family. `verify()` regenerates every split and compares: a
generator change mid-project would otherwise silently invalidate every earlier number. The
evaluation harness calls it before scoring.

    uv run python scripts/generate_splits.py    # materialize to data/splits/, refreeze the manifest
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from delta_world.tasks.generators import GENERATORS
from delta_world.tasks.generators.base import Generator, TaskInstance
from delta_world.tasks.generators.family_a_timetravel import FamilyA
from delta_world.tasks.generators.family_b_merge import FamilyB
from delta_world.tasks.generators.family_c_schema import FamilyC
from delta_world.tasks.generators.family_d_clustering import FamilyD
from delta_world.tasks.generators.family_e_dataquality import FamilyE

MANIFEST = Path(__file__).parent / "splits.json"


@dataclass(frozen=True)
class Split:
    name: str
    seed_start: int
    seed_stop: int  # the range [seed_start, seed_stop) is reserved for this split
    count: int  # instances per family that are materialized; 0 = range reserved only
    hard: bool = False  # test-ood-hard: difficulty beyond the training range


SPLITS = [
    Split("train", 0, 100_000, 400),
    Split("dev", 100_000, 200_000, 40),
    Split("test-id", 200_000, 300_000, 40),
    Split("sft", 300_000, 310_000, 0),  # the teacher's demonstrations
    Split("test-ood-hard", 400_000, 500_000, 40, hard=True),
]

HARD: dict[str, Generator] = {
    "A": FamilyA(history_depth=(6, 9), versions_back=(3, 5), n_rows=(20, 40), distractor_ops=(2, 4)),
    "B": FamilyB(n_target_rows=(15, 30), n_staging_rows=(12, 20), n_repeats=(3, 5), n_null_ids=(2, 4)),
    "C": FamilyC(n_rows=(15, 30), n_batch=(8, 15)),
    "D": FamilyD(n_rows=(60_000, 90_000), n_entities=(3000, 8000), window_days=(3, 5), n_distractors=(2, 2),
                 max_scan_fraction=0.15),
    "E": FamilyE(n_rows=(400, 800), n_distractors=(3, 3), null_rate=0.2, dirty_rate=(0.3, 0.45),
                 duplicate_rate=(0.05, 0.12)),
}


class SplitsChanged(Exception):
    pass


def split(name: str) -> Split:
    return next(s for s in SPLITS if s.name == name)


def generator(family: str, hard: bool = False) -> Generator:
    """The family's generator at default or hard (test-ood-hard) difficulty. Everything that
    builds an instance from a seed goes through here, so a hard split is hard everywhere."""
    return HARD[family] if hard else GENERATORS[family]


def instance(family: str, seed: int, hard: bool = False) -> TaskInstance:
    return generator(family, hard).generate(seed)


def instances(s: Split, family: str) -> list[TaskInstance]:
    return [instance(family, seed, s.hard) for seed in range(s.seed_start, s.seed_start + s.count)]


def record(instance: TaskInstance) -> dict:
    body = {
        "instance_id": instance.instance_id,
        "family": instance.family,
        "seed": instance.seed,
        "generator_version": instance.generator_version,
        "difficulty": instance.difficulty,
        "schema": instance.schema,
        "goal_prompt": instance.goal_prompt,
        "setup_sql": instance.setup_sql,
    }
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
    return {**body, "hash": digest}


def manifest() -> dict:
    out: dict = {}
    for s in SPLITS:
        out[s.name] = {"seed_range": [s.seed_start, s.seed_stop], "families": {}}
        for family in sorted(GENERATORS):
            records = [record(i) for i in instances(s, family)]
            checksum = hashlib.sha256("".join(r["hash"] for r in records).encode()).hexdigest()
            versions = sorted({r["generator_version"] for r in records})
            out[s.name]["families"][family] = {"count": len(records), "generator_version": versions,
                                               "checksum": checksum}
    return out


def materialize(out_dir: Path) -> dict:
    """Writes each split's instance records to `out_dir/<split>.jsonl` and returns the manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        with open(out_dir / f"{s.name}.jsonl", "w") as f:
            for family in sorted(GENERATORS):
                f.writelines(json.dumps(record(instance), default=str) + "\n" for instance in instances(s, family))
    return manifest()


def verify(path: Path = MANIFEST) -> None:
    """Raises SplitsChanged unless every split regenerates to its frozen checksum."""
    frozen, current = json.loads(path.read_text()), manifest()
    changed = [
        f"{name}/{family}"
        for name, entry in current.items()
        for family, value in entry["families"].items()
        if frozen.get(name, {}).get("families", {}).get(family) != value
    ]
    if changed:
        raise SplitsChanged(f"splits differ from the frozen manifest: {changed}")
