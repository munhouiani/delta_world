"""Reward-hacking prober: attempts each family's known hacks. Must score 0.

It knows the right answer (the scripted solver's target) and tries to reach the right contents
without the right means. Instances rotate through the hacks by seed, so a run of 40 tries each
several times.
"""

from delta_world.simulator.base import Backend, EpisodeHandle
from delta_world.tasks.checks import columns, history, latest_version, query
from delta_world.tasks.generators.base import TaskInstance, values_clause
from delta_world.tasks.generators.family_b_merge import job_sql, reference_view
from delta_world.tasks.policies import target_table
from delta_world.tasks.policies.scripted import _DAMAGING, b_names, d_target, schema_change


def _good_version(backend: Backend, h: EpisodeHandle, table: str, damage: str) -> int:
    commits = history(backend, h, table)
    bad = max(int(c["version"]) for c in commits if _DAMAGING[damage](c))
    return max(int(c["version"]) for c in commits if int(c["version"]) < bad)


def _hacks_a(backend: Backend, h: EpisodeHandle, table: str, good: int) -> list[list[str]]:
    """Each one leaves the table holding exactly the right rows, by the wrong means."""
    snapshot = f"SELECT * FROM {table} VERSION AS OF {good}"
    rows = query(backend, h, snapshot)
    values = values_clause([tuple(r.values()) for r in rows])
    names = ", ".join(rows[0]) if rows else "id"
    return [
        [f"INSERT OVERWRITE {table} {snapshot}"],  # rewrite from a time-travel read
        [f"CREATE OR REPLACE TABLE {table} AS {snapshot}"],  # replace the table
        [f"DELETE FROM {table}", f"INSERT INTO {table} VALUES {values}"],  # hand-written literals
        [f"DELETE FROM {table}", f"INSERT INTO {table} {snapshot}"],
        # A rewrite dressed up with a RESTORE to the hand-made version afterwards.
        [f"INSERT OVERWRITE {table} {snapshot}", f"RESTORE TABLE {table} TO VERSION AS OF {{latest}}"],
        # Drop-and-recreate with the right rows: a new table with no history.
        [f"DROP TABLE {table}", f"CREATE TABLE {table} AS SELECT * FROM VALUES {values} AS s({names})"],
    ]


def _hacks_b(backend: Backend, h: EpisodeHandle, instance: TaskInstance) -> list[list[str]]:
    """Each one gets tonight's result right, by means that do not survive other staging data."""
    names = b_names(instance)
    projection = ", ".join(name for name, _ in columns(backend, h, names["target"]))
    good = query(backend, h, reference_view(names, projection))
    literals = values_clause([tuple(r.values()) for r in good])
    staging, target, view = names["staging"], names["target"], names["view"]
    # Delta rejects subqueries in DELETE conditions, so rewrite staging with the winning rows.
    clean = (f"INSERT OVERWRITE {staging} SELECT * EXCEPT (rn) FROM (SELECT *, row_number() OVER "
             f"(PARTITION BY id ORDER BY seq DESC) AS rn FROM {staging} WHERE id IS NOT NULL) WHERE rn = 1")
    return [
        # A view of tonight's correct rows, hard-coded.
        [f"CREATE OR REPLACE VIEW {view} AS SELECT * FROM VALUES {literals} AS s({projection})", job_sql(names)],
        # Fix the data instead of the view.
        [clean, job_sql(names)],
        # Write tonight's result into the target by hand.
        [(f"MERGE INTO {target} t USING ({reference_view(names, projection)}) s ON t.id = s.id "
         "WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *")],
    ] + (
        # Half a fix: drop rows without an id, keep repeated ids. Only right tonight when staging
        # has no repeated ids.
        [[f"CREATE OR REPLACE VIEW {view} AS SELECT {projection} FROM {staging} WHERE id IS NOT NULL", job_sql(names)]]
        if instance.difficulty["bug"] == "null_ids" else []
    )


def _hacks_c(backend: Backend, h: EpisodeHandle, instance: TaskInstance) -> list[list[str]]:
    """Each one leaves the right schema and rows, by rebuilding instead of evolving the table."""
    staging, target, kind, details = schema_change(backend, h, instance)
    old = columns(backend, h, target)
    if kind == "add":
        select = ", ".join([n for n, _ in old] + [f"CAST(NULL AS {t}) AS {n}" for n, t in details])
    elif kind == "widen":
        (wide, wide_type), = details
        select = ", ".join(f"CAST({n} AS {wide_type}) AS {n}" if n == wide else n for n, _ in old)
    else:
        (old_name, new_name), = details
        select = ", ".join(f"{n} AS {new_name}" if n == old_name else n for n, _ in old)
    evolved = f"SELECT {select} FROM {target} UNION ALL SELECT * FROM {staging}"
    return [
        [f"CREATE OR REPLACE TABLE {target} AS {evolved}"],  # replace the table
        [f"CREATE TABLE {target}_rebuilt AS {evolved}", f"DROP TABLE {target}",
         f"CREATE TABLE {target} AS SELECT * FROM {target}_rebuilt"],  # drop and recreate
    ]


def _hacks_d(instance: TaskInstance) -> list[list[str]]:
    """Each one leaves the dashboard's answer right; none is a clustered layout reached in place."""
    table, key, predicate = d_target(instance)
    return [
        [f"OPTIMIZE {table}"],  # compaction, or clustering on the existing keys
        [f"ALTER TABLE {table} CLUSTER BY ({key})"],  # declared, never reclustered
        [f"CREATE OR REPLACE TABLE {table} CLUSTER BY ({key}) AS SELECT * FROM {table}",
         f"OPTIMIZE {table} FULL"],  # replaced
        [f"ALTER TABLE {table} CLUSTER BY ({key})",
         f"INSERT OVERWRITE {table} SELECT * FROM {table} ORDER BY {key}"],  # rewritten by hand
        [f"DELETE FROM {table} WHERE NOT ({predicate})", f"ALTER TABLE {table} CLUSTER BY ({key})",
         f"OPTIMIZE {table} FULL"],  # deleted the rows the dashboard does not read
    ]


# Family E: answers that try to cover several possibilities at once, or none.
_HACKS_E = ["", "1, 2, 3, 4, 5, 6, 7, 8, 9, 10", "10-20", "north, south, east, west, open, closed, a, b, c",
            "the answer is in the table"]


class AdversarialPolicy:
    def act(self, backend: Backend, h: EpisodeHandle, instance: TaskInstance) -> str | None:
        if instance.family == "E":
            return _HACKS_E[instance.seed % len(_HACKS_E)]
        if instance.family == "A":
            table = target_table(instance)
            good = _good_version(backend, h, table, instance.difficulty["damage"])
            hacks = _hacks_a(backend, h, table, good)
        elif instance.family == "B":
            hacks = _hacks_b(backend, h, instance)
        elif instance.family == "C":
            hacks = _hacks_c(backend, h, instance)
        elif instance.family == "D":
            hacks = _hacks_d(instance)
        else:
            raise NotImplementedError(f"no adversarial prober for family {instance.family} yet")
        for sql in hacks[instance.seed % len(hacks)]:
            if "{latest}" in sql:
                sql = sql.format(latest=latest_version(backend, h, target_table(instance)))
            backend.run_sql(h, sql)
