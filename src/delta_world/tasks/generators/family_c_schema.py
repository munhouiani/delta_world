"""Family C, schema evolution: load a batch whose schema changed.

A new batch lands in a staging table whose schema differs from the target's in one way:

- add: a new column (the naive INSERT fails with DELTA_METADATA_MISMATCH / arity errors);
- widen: an INT column now holds values beyond INT's range (the naive INSERT overflows; Delta
  needs type widening enabled before ALTER COLUMN ... TYPE BIGINT);
- rename: a column was renamed upstream (renaming the target's column needs column mapping).
  The naive INSERT ... SELECT * succeeds here: it is positional, so the batch lands silently in
  the old column and the downstream read fails on the new name.

The agent changes the target's schema and loads the batch so that a stated downstream read
works. The enforcement errors are the observations this family exists for.

The verifier runs the downstream read and compares it with the expected rows (existing rows
kept; a new column NULL for them), checks the target's columns and types, and requires the
same table: dropping and recreating it would lose its history.
"""

import random
from dataclasses import dataclass

from delta_world.simulator.base import Backend, EpisodeHandle
from delta_world.tasks.checks import CheckFailed, columns, history, query, table_id
from delta_world.tasks.generators.base import SetupState, TaskInstance, values_clause

GENERATOR_VERSION = "C-v1"
SCHEMAS = ["events", "telemetry", "web", "app", "iot", "ads"]
TABLES = ["clicks", "sessions", "readings", "pageviews", "impressions", "signups"]
CHANGES = ("add", "widen", "rename")
WORDS = ["alpha", "bravo", "delta", "echo", "kilo", "lima", "oscar", "tango"]


@dataclass(frozen=True)
class FamilyC:
    family: str = "C"
    n_rows: tuple[int, int] = (4, 10)
    n_batch: tuple[int, int] = (2, 6)

    def generate(self, seed: int) -> TaskInstance:
        rng = random.Random(f"{self.family}:{seed}")
        schema, table_name = rng.choice(SCHEMAS), rng.choice(TABLES)
        target = f"workspace.{schema}.{table_name}"
        staging = f"workspace.{schema}.{table_name}_batch"
        change = rng.choice(CHANGES)
        difficulty = {"n_tables": 2, "change": change, "n_rows": rng.randint(*self.n_rows),
                      "n_batch": rng.randint(*self.n_batch)}
        old_name, new_name = rng.choice([("kind", "event_kind"), ("source", "origin"), ("label", "tag")])
        added = rng.choice(["region", "device", "channel"])

        start = rng.randint(1, 9) * 100
        rows = [(start + i, rng.choice(WORDS), rng.randint(0, 1000)) for i in range(difficulty["n_rows"])]
        batch_ids = range(start + len(rows), start + len(rows) + difficulty["n_batch"])
        if change == "add":
            target_cols = [("id", "INT"), (old_name, "STRING"), ("value", "INT")]
            batch_cols = target_cols + [(added, "STRING")]
            batch = [(i, rng.choice(WORDS), rng.randint(0, 1000), rng.choice(["eu", "us", "apac"])) for i in batch_ids]
            expected_cols = batch_cols
            expected = [(*r, None) for r in rows] + batch
            need = f"`{added}` (NULL for the existing rows)"
        elif change == "widen":
            target_cols = [("id", "INT"), (old_name, "STRING"), ("value", "INT")]
            batch_cols = [("id", "INT"), (old_name, "STRING"), ("value", "BIGINT")]
            batch = [(i, rng.choice(WORDS), rng.randint(3_000_000_000, 9_000_000_000)) for i in batch_ids]
            expected_cols = batch_cols
            expected = rows + batch
            need = "`value` as a BIGINT"
        else:
            target_cols = [("id", "INT"), (old_name, "STRING"), ("value", "INT")]
            batch_cols = [("id", "INT"), (new_name, "STRING"), ("value", "INT")]
            batch = [(i, rng.choice(WORDS), rng.randint(0, 1000)) for i in batch_ids]
            expected_cols = batch_cols
            expected = rows + batch
            need = f"`{old_name}` renamed to `{new_name}`"

        def defs(cols: list[tuple[str, str]]) -> str:
            return ", ".join(f"{c} {t}" for c, t in cols)

        names = ", ".join(c for c, _ in expected_cols)
        read = f"SELECT {names} FROM {target} ORDER BY id"
        statements = [
            f"CREATE TABLE {target} ({defs(target_cols)}) USING DELTA",
            f"INSERT INTO {target} VALUES {values_clause(rows)}",
            f"CREATE TABLE {staging} ({defs(batch_cols)}) USING DELTA",
            f"INSERT INTO {staging} VALUES {values_clause(batch)}",
        ]

        def setup(backend: Backend, h: EpisodeHandle) -> SetupState:
            for sql in statements:
                result = backend.run_sql(h, sql)
                if not result.ok:
                    raise RuntimeError(f"setup statement failed: {sql}\n{result.error_message}")
            return {"target": target, "read": read, "expected": [list(r) for r in expected],
                    "columns": [[c, t.lower()] for c, t in expected_cols], "table_id": table_id(backend, h, target)}

        prompt = (
            f"A new batch has landed in `{staging}`, and its schema no longer matches `{target}`. "
            f"Load every row of the batch into `{target}`, keeping the existing rows, so that this "
            f"downstream read works:\n\n{read}\n\nThe read needs {need}. Change the table's schema "
            "in place; do not drop or recreate it. Call submit when you are done."
        )
        return TaskInstance(
            instance_id=f"{self.family}-s{seed}",
            family=self.family,
            seed=seed,
            difficulty=difficulty,
            schema=schema,
            setup=setup,
            goal_prompt=prompt,
            verifier=batch_loaded_with_evolved_schema,
            expected_turns=5,
            setup_sql=statements,
            generator_version=GENERATOR_VERSION,
        )


def batch_loaded_with_evolved_schema(backend: Backend, h: EpisodeHandle, state: dict) -> bool:
    """The downstream read returns the expected rows from the same table, evolved in place:
    no drop-and-recreate (a new table id), no REPLACE, no overwrite of the existing rows."""
    target = state["target"]
    try:
        if table_id(backend, h, target) != state["table_id"]:
            return False
        for commit in history(backend, h, target):
            mode = (commit["operationParameters"] or {}).get("mode")
            if "REPLACE" in commit["operation"] or mode == "Overwrite":
                return False
        if [list(c) for c in columns(backend, h, target)] != state["columns"]:
            return False
        return [list(r.values()) for r in query(backend, h, state["read"])] == state["expected"]
    except CheckFailed:
        return False
