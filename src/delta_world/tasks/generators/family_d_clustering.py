"""Family D, data skipping and clustering diagnosis.

A dashboard query reads far more of a table than it should. The table is either:

- unclustered: written by a few large appends, so every file spans the whole range of the
  column the dashboard filters on;
- wrong_column: clustered (and optimized) on another column. Changing the clustering keys is
  not enough here: a plain OPTIMIZE leaves files clustered on the old keys alone (it reports
  0 files added), and only OPTIMIZE FULL reclusters them.

The agent inspects the table (DESCRIBE DETAIL, DESCRIBE HISTORY, EXPLAIN), clusters it on the
filtered column, and reclusters the data. Observations are table detail, OPTIMIZE metrics and
plans, never file listings.

The verifier emulates min/max data skipping: from each file's minimum and maximum of the
filtered column (read through `_metadata.file_path`), it counts the rows in files whose range
overlaps the dashboard's predicate. That fraction must be at most `max_scan_fraction`. Anti-hack: the same table with the same contents, clustered on the filtered column, and changed
since setup only by layout commits. Deleting rows, replacing the table, or rewriting it in
sorted order by hand all fail; so does declaring the clustering without reclustering.

Scale: the simulator's OPTIMIZE targets 32 KB files (simulator/server.py), so tens of thousands
of rows lay out over tens of files. Databricks targets 16-64 MB and clusters on write; this
layout does not carry over to the real workspace (docs/fidelity-table.md).
"""

import random
from dataclasses import dataclass
from datetime import date, timedelta

from delta_world.simulator.base import Backend, EpisodeHandle
from delta_world.tasks.checks import (
    CheckFailed,
    history,
    latest_version,
    query,
    same_contents,
    scan_fraction,
    table_id,
)
from delta_world.tasks.generators.base import SetupState, TaskInstance

GENERATOR_VERSION = "D-v1"
DATASETS = [  # schema, table, entity column, date column
    ("sales", "orders", "customer_id", "order_date"),
    ("shop", "events", "user_id", "event_date"),
    ("logistics", "shipments", "account_id", "ship_date"),
    ("billing", "invoices", "client_id", "invoice_date"),
    ("support", "tickets", "agent_id", "opened_date"),
    ("ads", "clicks", "campaign_id", "click_date"),
]
DISTRACTORS = [("channel", ["web", "store", "phone", "partner"]), ("status", ["new", "paid", "void"])]
CAUSES = ("unclustered", "wrong_column")
START = date(2026, 1, 1)
# Commits that change layout or metadata, never contents.
LAYOUT_OPS = {"CLUSTER BY", "OPTIMIZE", "SET TBLPROPERTIES", "UNSET TBLPROPERTIES", "RESTORE"}


@dataclass(frozen=True)
class FamilyD:
    family: str = "D"
    n_rows: tuple[int, int] = (24_000, 40_000)
    n_entities: tuple[int, int] = (500, 3000)
    window_days: tuple[int, int] = (5, 10)
    n_distractors: tuple[int, int] = (0, 2)
    max_scan_fraction: float = 0.25

    def generate(self, seed: int) -> TaskInstance:
        rng = random.Random(f"{self.family}:{seed}")
        schema, table_name, entity, day = rng.choice(DATASETS)
        table = f"workspace.{schema}.{table_name}"
        key = rng.choice([entity, day])
        cause = rng.choice(CAUSES)
        wrong = rng.choice(["region", day if key == entity else entity])
        n = rng.randint(*self.n_rows) // 1000 * 1000
        n_entities = rng.randint(*self.n_entities)
        distractors = DISTRACTORS[: rng.randint(*self.n_distractors)]
        difficulty = {"n_tables": 1, "n_rows": n, "key": "entity" if key == entity else "date",
                      "cause": cause, "n_distractors": len(distractors)}

        if key == entity:
            value = rng.randrange(n_entities)
            predicate, lo, hi = f"{entity} = {value}", str(value), str(value)
        else:
            first = START + timedelta(days=rng.randrange(365 - self.window_days[1]))
            last = first + timedelta(days=rng.randint(*self.window_days) - 1)
            lo, hi = f"DATE'{first}'", f"DATE'{last}'"
            predicate = f"{day} BETWEEN {lo} AND {hi}"
        dashboard = f"SELECT count(*) AS n, round(sum(amount), 2) AS total FROM {table} WHERE {predicate}"

        salt = rng.randrange(1_000_000)
        extra_defs = "".join(f", {c} STRING" for c, _ in distractors)
        extra_values = "".join(
            f", element_at(array({', '.join(repr(v) for v in values)}), "
            f"CAST(pmod(hash(id, {salt}, {i + 5}), {len(values)}) + 1 AS INT))"
            for i, (_, values) in enumerate(distractors)
        )
        cluster = f" CLUSTER BY ({wrong})" if cause == "wrong_column" else ""
        statements = [
            (f"CREATE TABLE {table} (id BIGINT, {entity} INT, {day} DATE, region STRING, amount DOUBLE"
            f"{extra_defs}) USING DELTA{cluster}"),
            # Hash-partitioned on a column of the data, over a fixed number of input partitions,
            # so each file's rows (and hence the layout) are the same on every machine.
            (f"INSERT INTO {table} SELECT /*+ REPARTITION(8, b) */ id, "
            f"CAST(pmod(hash(id, {salt}, 1), {n_entities}) AS INT), "
            f"date_add(DATE'{START}', CAST(pmod(hash(id, {salt}, 2), 365) AS INT)), "
            f"element_at(array('north', 'south', 'east', 'west'), CAST(pmod(hash(id, {salt}, 3), 4) + 1 AS INT)), "
            f"pmod(hash(id, {salt}, 4), 100000) / 100.0{extra_values} "
            f"FROM (SELECT id, pmod(hash(id, {salt}), 8) AS b FROM range(0, {n}, 1, 4))"),
        ]
        if cause == "wrong_column":
            statements.append(f"OPTIMIZE {table}")

        def setup(backend: Backend, h: EpisodeHandle) -> SetupState:
            for sql in statements:
                result = backend.run_sql(h, sql)
                if not result.ok:
                    raise RuntimeError(f"setup statement failed: {sql}\n{result.error_message}")
            return {"table": table, "key": key, "lo": lo, "hi": hi, "dashboard": dashboard,
                    "max_scan_fraction": self.max_scan_fraction,
                    "table_id": table_id(backend, h, table), "setup_version": latest_version(backend, h, table)}

        prompt = (
            f"This dashboard query reads far more of `{table}` than it should, and it gets slower "
            f"every week:\n\n{dashboard}\n\nFix the table's layout so that the query can skip most "
            "of the table's files. Keep the table and its rows as they are: do not drop, replace or "
            "rewrite it by hand, and do not delete rows. Call submit when you are done."
        )
        return TaskInstance(
            instance_id=f"{self.family}-s{seed}",
            family=self.family,
            seed=seed,
            difficulty=difficulty,
            schema=schema,
            setup=setup,
            goal_prompt=prompt,
            verifier=clustered_for_the_dashboard,
            expected_turns=6,
            setup_sql=statements,
            generator_version=GENERATOR_VERSION,
        )


def clustered_for_the_dashboard(backend: Backend, h: EpisodeHandle, state: dict) -> bool:
    table = state["table"]
    try:
        if table_id(backend, h, table) != state["table_id"]:
            return False
        since = [c["operation"] for c in history(backend, h, table) if int(c["version"]) > state["setup_version"]]
        if any(op not in LAYOUT_OPS for op in since):
            return False
        if not same_contents(backend, h, table, state["setup_version"]):
            return False
        detail = query(backend, h, f"DESCRIBE DETAIL {table}")[0]
        if state["key"] not in (detail["clusteringColumns"] or []):
            return False
        return scan_fraction(backend, h, table, state["key"], state["lo"], state["hi"]) <= state["max_scan_fraction"]
    except CheckFailed:
        return False
