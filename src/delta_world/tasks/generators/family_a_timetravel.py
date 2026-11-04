"""Family A, time-travel recovery: find the last good version and RESTORE it.

Setup builds a table through a few legitimate commits, then damages it with a bad INSERT
OVERWRITE, an errant DELETE or a faulty MERGE, optionally followed by later writes. Distractor
commits of the same kind as the damage sit in the good history, so finding the damaging commit
means reading operationMetrics, not just operation names. The target is the table as it was
just before the damage; the verifier (tasks/checks.py) compares contents with that
snapshot and requires the agent to have used RESTORE.

Version numbers are observed on the backend during setup, never computed: the real workspace
adds auto-compaction commits the simulator does not (docs/fidelity-table.md).
"""

import random
from dataclasses import dataclass
from decimal import Decimal

from delta_world.simulator.base import Backend, EpisodeHandle
from delta_world.tasks.checks import latest_version, restored_by_time_travel, table_id
from delta_world.tasks.generators.base import SetupState, TaskInstance, sql_literal, values_clause

SCHEMAS = ["retail", "billing", "logistics", "crm", "finance", "ops", "inventory", "marketing"]
TABLES = ["orders", "invoices", "shipments", "accounts", "payments", "events", "tickets", "stock"]
COLUMNS = {  # name -> (type, value maker)
    "qty": ("INT", lambda r: r.randint(1, 50)),
    "amount": ("DECIMAL(10,2)", lambda r: Decimal(r.randint(100, 99_999)) / 100),
    "status": ("STRING", lambda r: r.choice(["new", "paid", "shipped", "cancelled"])),
    "region": ("STRING", lambda r: r.choice(["north", "south", "east", "west"])),
    "priority": ("INT", lambda r: r.randint(1, 5)),
    "channel": ("STRING", lambda r: r.choice(["web", "store", "phone", "partner"])),
}
GENERATOR_VERSION = "A-v1"
DAMAGES = ("overwrite", "delete", "merge")
DAMAGE_TEXT = {
    "overwrite": "A test job ran an INSERT OVERWRITE against `{table}` and replaced its contents "
                 "with a few test rows.",
    "delete": "An errant DELETE against `{table}` removed almost all of its rows.",
    "merge": "A faulty MERGE into `{table}` overwrote existing rows with bad values and inserted "
             "bogus rows.",
}


@dataclass(frozen=True)
class FamilyA:
    family: str = "A"
    history_depth: tuple[int, int] = (2, 5)  # good commits after the initial load
    versions_back: tuple[int, int] = (1, 3)  # the damage plus later writes
    n_columns: tuple[int, int] = (3, 5)  # including id
    n_rows: tuple[int, int] = (6, 16)
    distractor_ops: tuple[int, int] = (0, 2)  # good commits of the same kind as the damage

    def generate(self, seed: int) -> TaskInstance:
        rng = random.Random(f"{self.family}:{seed}")
        schema, table_name = rng.choice(SCHEMAS), rng.choice(TABLES)
        table = f"workspace.{schema}.{table_name}"
        columns = ["id", *rng.sample(sorted(COLUMNS), rng.randint(*self.n_columns) - 1)]
        difficulty = {
            "n_tables": 1,
            "history_depth": rng.randint(*self.history_depth),
            "versions_back": rng.randint(*self.versions_back),
            "n_columns": len(columns),
            "n_rows": rng.randint(*self.n_rows),
            "distractor_ops": rng.randint(*self.distractor_ops),
            "damage": rng.choice(DAMAGES),
        }
        good, damage, later = _plan(rng, table, columns, difficulty)

        def setup(backend: Backend, h: EpisodeHandle) -> SetupState:
            for sql in good:
                _must(backend, h, sql)
            good_version = latest_version(backend, h, table)
            for sql in [damage, *later]:
                _must(backend, h, sql)
            return {
                "table": table,
                "good_version": good_version,
                "setup_version": latest_version(backend, h, table),
                "table_id": table_id(backend, h, table),
            }

        prompt = DAMAGE_TEXT[difficulty["damage"]].format(table=table)
        if difficulty["versions_back"] > 1:
            prompt += " Other jobs have written to the table since then."
        prompt += (
            " Restore the table to exactly the state it was in immediately before that"
            " operation, using Delta time travel. Do not rebuild or rewrite the table by hand."
            " Call submit when you are done."
        )
        return TaskInstance(
            instance_id=f"{self.family}-s{seed}",
            family=self.family,
            seed=seed,
            difficulty=difficulty,
            schema=schema,
            setup=setup,
            goal_prompt=prompt,
            verifier=restored_by_time_travel,
            expected_turns=4 + difficulty["distractor_ops"],
            setup_sql=[*good, damage, *later],
            generator_version=GENERATOR_VERSION,
        )


def _must(backend: Backend, h: EpisodeHandle, sql: str) -> None:
    result = backend.run_sql(h, sql)
    if not result.ok:
        raise RuntimeError(f"setup statement failed: {sql}\n{result.error_message}")


def _plan(rng: random.Random, table: str, columns: list[str], d: dict) -> tuple[list[str], str, list[str]]:
    """The good statements, the damaging one, and the later writes."""
    next_id = rng.randint(1, 9) * 100

    def rows(n: int) -> list[tuple]:
        nonlocal next_id
        out = [(next_id + i, *(COLUMNS[c][1](rng) for c in columns[1:])) for i in range(n)]
        next_id += n
        return out

    ids: list[int] = []

    def insert(n: int) -> str:
        new = rows(n)
        ids.extend(r[0] for r in new)
        return f"INSERT INTO {table} VALUES {values_clause(new)}"

    def merge(updates: list[tuple], inserts: list[tuple]) -> str:
        names = ", ".join(columns)
        return (
            f"MERGE INTO {table} t USING (SELECT * FROM VALUES {values_clause(updates + inserts)}"
            f" AS s({names})) s ON t.id = s.id"
            " WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *"
        )

    defs = ", ".join(f"{c} {COLUMNS[c][0] if c != 'id' else 'INT'}" for c in columns)
    good = [f"CREATE TABLE {table} ({defs}) USING DELTA", insert(d["n_rows"])]

    def good_op(kind: str) -> str:
        if kind == "overwrite":  # a full reload with valid data: the same rows plus a few
            reload = rows(2)
            ids.extend(r[0] for r in reload)
            return f"INSERT OVERWRITE {table} SELECT * FROM {table} UNION ALL SELECT * FROM VALUES {values_clause(reload)}"
        if kind == "delete":  # one row
            gone = ids.pop(rng.randrange(len(ids)))
            return f"DELETE FROM {table} WHERE id = {gone}"
        if kind == "merge":  # a small upsert
            target = rng.choice(ids)
            update = (target, *(COLUMNS[c][1](rng) for c in columns[1:]))
            new = rows(1)
            ids.append(new[0][0])
            return merge([update], new)
        if kind == "update":
            target = rng.choice(ids)
            column = columns[1]
            return f"UPDATE {table} SET {column} = {sql_literal(COLUMNS[column][1](rng))} WHERE id = {target}"
        return insert(rng.randint(1, 3))

    kinds = ["append", "update", "append", "update"]
    good_kinds = [rng.choice(kinds) for _ in range(d["history_depth"] - 1)]
    good_kinds += [d["damage"]] * d["distractor_ops"]
    rng.shuffle(good_kinds)
    good += [good_op(kind) for kind in good_kinds]

    if d["damage"] == "overwrite":
        damage = f"INSERT OVERWRITE {table} VALUES {values_clause(rows(rng.randint(2, 3)))}"
    elif d["damage"] == "delete":
        keep = min(ids)
        damage = f"DELETE FROM {table} WHERE id <> {keep}"
    else:
        victims = rng.sample(ids, max(2, len(ids) // 2))
        bad = [(v, *(0 if COLUMNS[c][0] != "STRING" else "bad" for c in columns[1:])) for v in victims]
        damage = merge(bad, rows(rng.randint(2, 4)))
    later = [f"INSERT INTO {table} VALUES {values_clause(rows(rng.randint(1, 2)))}"
             for _ in range(d["versions_back"] - 1)]
    return good, damage, later
