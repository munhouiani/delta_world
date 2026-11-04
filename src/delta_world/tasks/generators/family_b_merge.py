"""Family B, MERGE debugging: a nightly MERGE that fails or silently corrupts.

A job merges a staging table into a target through a view:

    MERGE INTO <target> t USING <view> s ON t.id = s.id
    WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *

The view starts as a plain projection of staging, but staging repeats ids (the MERGE fails with
DELTA_MULTIPLE_SOURCE_ROW_MATCHING_TARGET_ROW_IN_MERGE) and/or has rows without an id (each run
inserts them again: silent duplicates). The agent fixes the view so the job is correct for any
staging data, then runs the job. The rules are stated; diagnosis means looking at the data,
the error, and the MERGE's row counts.

The verifier checks the target after
the agent's run, then swaps in held-out staging data, rewinds the target, re-runs the job
through the agent's view and checks again. A hard-coded view, cleaning staging in place, or
writing the target by hand all fail the second check.
"""

import random
from dataclasses import dataclass
from decimal import Decimal

from delta_world.simulator.base import Backend, EpisodeHandle
from delta_world.tasks.checks import CheckFailed, latest_version, query, raise_for
from delta_world.tasks.generators.base import SetupState, TaskInstance, values_clause

SCHEMAS = ["crm", "billing", "sales", "support", "loyalty", "accounts"]
TARGETS = ["customers", "members", "accounts", "subscribers", "vendors", "partners"]
COLUMNS = {  # name -> (type, value maker)
    "name": ("STRING", lambda r: r.choice(["ada", "bo", "cy", "dee", "eli", "fay", "gus", "hal"]) + str(r.randint(1, 99))),
    "tier": ("STRING", lambda r: r.choice(["bronze", "silver", "gold", "platinum"])),
    "balance": ("DECIMAL(10,2)", lambda r: Decimal(r.randint(0, 500_000)) / 100),
    "city": ("STRING", lambda r: r.choice(["oslo", "lima", "pune", "kyiv", "rome", "quito"])),
    "visits": ("INT", lambda r: r.randint(0, 200)),
}
GENERATOR_VERSION = "B-v1"
BUGS = ("duplicates", "null_ids", "both")
SYMPTOMS = {  # what the data supports: the target is still clean, the job has not run
    "duplicates": "Run as it is, the job fails with an error.",
    "null_ids": "Run as it is, the job would add rows to the target that should not be there.",
    "both": "Run as it is, the job fails with an error.",
}


@dataclass(frozen=True)
class FamilyB:
    family: str = "B"
    n_target_rows: tuple[int, int] = (5, 12)
    n_staging_rows: tuple[int, int] = (4, 10)
    n_columns: tuple[int, int] = (2, 4)  # besides id
    n_repeats: tuple[int, int] = (1, 3)  # ids that appear more than once in staging
    n_null_ids: tuple[int, int] = (1, 2)

    def generate(self, seed: int) -> TaskInstance:
        rng = random.Random(f"{self.family}:{seed}")
        schema, target_name = rng.choice(SCHEMAS), rng.choice(TARGETS)
        target = f"workspace.{schema}.{target_name}"
        staging = f"workspace.{schema}.{target_name}_staging"
        view = f"workspace.{schema}.{target_name}_updates"
        columns = rng.sample(sorted(COLUMNS), rng.randint(*self.n_columns))
        bug = rng.choice(BUGS)
        difficulty = {
            "n_tables": 2,
            "n_columns": len(columns) + 1,
            "n_target_rows": rng.randint(*self.n_target_rows),
            "n_staging_rows": rng.randint(*self.n_staging_rows),
            "bug": bug,
            "n_repeats": rng.randint(*self.n_repeats) if bug != "null_ids" else 0,
            "n_null_ids": rng.randint(*self.n_null_ids) if bug != "duplicates" else 0,
        }
        names = {"target": target, "staging": staging, "view": view}
        target_rows, staging_rows = _data(rng, columns, difficulty)
        # Held-out staging always has both problems, so a view must handle both to pass.
        held_out = _data(random.Random(f"{self.family}:{seed}:held-out"), columns,
                         {**difficulty, "n_repeats": 2, "n_null_ids": 1}, target_rows)[1]
        defs = ", ".join(f"{c} {COLUMNS[c][0]}" for c in columns)
        projection = ", ".join(["id", *columns])
        job = job_sql(names)

        statements = [
            f"CREATE TABLE {target} (id INT, {defs}) USING DELTA",
            f"INSERT INTO {target} VALUES {values_clause(target_rows)}",
            f"CREATE TABLE {staging} (id INT, {defs}, seq INT) USING DELTA",
            f"INSERT INTO {staging} VALUES {values_clause(staging_rows)}",
            f"CREATE VIEW {view} AS SELECT {projection} FROM {staging}",
        ]

        def setup(backend: Backend, h: EpisodeHandle) -> SetupState:
            for sql in statements:
                result = backend.run_sql(h, sql)
                if not result.ok:
                    raise RuntimeError(f"setup statement failed: {sql}\n{result.error_message}")
            return {**names, "projection": projection, "job": job,
                    "setup_version": latest_version(backend, h, target), "held_out": values_clause(held_out)}

        prompt = (
            f"A nightly job merges the staging table `{staging}` into `{target}` through the view "
            f"`{view}`:\n\n{job}\n\n{SYMPTOMS[bug]} Fix the view so that the job is correct for any "
            "staging data, under these rules: when an id appears more than once in staging, the row "
            "with the highest `seq` wins; rows without an id are invalid and must be ignored. Keep the "
            "job statement as it is. Then run the job once, check the result, and call submit."
        )
        return TaskInstance(
            instance_id=f"{self.family}-s{seed}",
            family=self.family,
            seed=seed,
            difficulty=difficulty,
            schema=schema,
            setup=setup,
            goal_prompt=prompt,
            verifier=merge_is_correct_for_any_staging,
            expected_turns=6,
            setup_sql=statements,
            generator_version=GENERATOR_VERSION,
        )


def job_sql(names: dict) -> str:
    return (
        f"MERGE INTO {names['target']} t USING {names['view']} s ON t.id = s.id "
        "WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *"
    )


def reference_view(names: dict, projection: str) -> str:
    """The view a correct solution behaves like."""
    return (
        f"SELECT {projection} FROM (SELECT *, row_number() OVER (PARTITION BY id ORDER BY seq DESC) AS rn "
        f"FROM {names['staging']} WHERE id IS NOT NULL) WHERE rn = 1"
    )


def _data(rng: random.Random, columns: list[str], d: dict, target_rows: list[tuple] | None = None):
    def row(id_: int | None, seq: int | None = None) -> tuple:
        values = tuple(COLUMNS[c][1](rng) for c in columns)
        return (id_, *values) if seq is None else (id_, *values, seq)

    if target_rows is None:
        start = rng.randint(1, 9) * 100
        target_rows = [row(start + i) for i in range(d["n_target_rows"])]
    existing = [r[0] for r in target_rows]
    next_id = max(existing) + 1
    ids = rng.sample(existing, min(len(existing), d["n_staging_rows"] // 2))
    ids += list(range(next_id, next_id + d["n_staging_rows"] - len(ids)))
    ids += rng.sample(ids, d["n_repeats"])  # repeated ids
    staging = [row(i, seq) for seq, i in enumerate(ids, start=1)]
    staging += [row(None, len(staging) + k + 1) for k in range(d["n_null_ids"])]
    rng.shuffle(staging)
    return target_rows, staging


def _run(backend: Backend, h: EpisodeHandle, sql: str) -> None:
    raise_for(backend.run_sql(h, sql))


def expected_after_job(state: dict) -> str:
    """What the job leaves in the target, read-only: the reference view's rows, plus the setup
    version's rows whose id the view lacks. That is MERGE ... UPDATE SET * / INSERT * over a
    source with unique, non-null ids, which the reference view guarantees. (It used to be built
    as a table with CREATE + MERGE, two Delta commits per check.)"""
    view = reference_view(state, state["projection"])
    return (f"SELECT {state['projection']} FROM ({view}) UNION ALL "
            f"SELECT {state['projection']} FROM {state['target']} VERSION AS OF {state['setup_version']} t "
            f"WHERE NOT EXISTS (SELECT 1 FROM ({view}) s WHERE s.id = t.id)")


def _matches_reference(backend: Backend, h: EpisodeHandle, state: dict) -> bool:
    """The target equals the setup version merged with the reference view over staging now."""
    target, expected = state["target"], expected_after_job(state)
    rows = query(backend, h, f"SELECT count(*) AS n FROM ((SELECT * FROM {target} EXCEPT ALL ({expected})) "
                             f"UNION ALL (({expected}) EXCEPT ALL SELECT * FROM {target}))")
    return rows[0]["n"] == 0


def tonight_is_right(backend: Backend, h: EpisodeHandle, state: dict) -> bool:
    """The first check alone: the job ran and the target is right for tonight's staging."""
    try:
        return latest_version(backend, h, state["target"]) != state["setup_version"] and _matches_reference(backend, h, state)
    except CheckFailed:
        return False


def merge_is_correct_for_any_staging(backend: Backend, h: EpisodeHandle, state: dict) -> bool:
    if not tonight_is_right(backend, h, state):
        return False
    try:
        _run(backend, h, f"INSERT OVERWRITE {state['staging']} VALUES {state['held_out']}")
        _run(backend, h, f"RESTORE TABLE {state['target']} TO VERSION AS OF {state['setup_version']}")
        _run(backend, h, state["job"])
        return _matches_reference(backend, h, state)
    except CheckFailed:
        return False
