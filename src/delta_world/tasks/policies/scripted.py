"""Per-family expert solver; also the SFT-format reference and throughput load generator.

It works from the prompt's table names and what the tools return, as an agent would. The one
thing it takes from the instance rather than the prompt is family A's kind of damage.
"""

import re

from delta_world.simulator.base import Backend, EpisodeHandle
from delta_world.tasks.checks import columns, history, query
from delta_world.tasks.generators.base import TaskInstance
from delta_world.tasks.generators.family_b_merge import job_sql, reference_view
from delta_world.tasks.policies import named_tables, target_table

# Which commit did the damage, given its kind: the last one of that kind, since later writes
# are appends. Good commits of the same kind sit earlier in the history.
_DAMAGING = {
    "overwrite": lambda c: c["operation"] == "WRITE" and (c["operationParameters"] or {}).get("mode") == "Overwrite",
    "delete": lambda c: c["operation"] == "DELETE",
    "merge": lambda c: c["operation"] == "MERGE",
}


def solve_a(backend: Backend, h: EpisodeHandle, instance: TaskInstance) -> None:
    table = target_table(instance)
    commits = history(backend, h, table)
    damage = max(int(c["version"]) for c in commits if _DAMAGING[instance.difficulty["damage"]](c))
    # The commit just before the damage, observed rather than assumed to be damage - 1.
    before = max(int(c["version"]) for c in commits if int(c["version"]) < damage)
    backend.run_sql(h, f"RESTORE TABLE {table} TO VERSION AS OF {before}")


def b_names(instance: TaskInstance) -> dict:
    staging, target, view = named_tables(instance)
    return {"staging": staging, "target": target, "view": view}


def solve_b(backend: Backend, h: EpisodeHandle, instance: TaskInstance) -> None:
    names = b_names(instance)
    projection = ", ".join(name for name, _ in columns(backend, h, names["target"]))
    backend.run_sql(h, f"CREATE OR REPLACE VIEW {names['view']} AS {reference_view(names, projection)}")
    backend.run_sql(h, job_sql(names))


def schema_change(backend: Backend, h: EpisodeHandle, instance: TaskInstance) -> tuple[str, str, str, list]:
    """Family C, read off the two schemas: (staging, target, kind, details)."""
    staging, target = named_tables(instance)[:2]
    old, new = columns(backend, h, target), columns(backend, h, staging)
    if len(new) > len(old):
        return staging, target, "add", new[len(old):]
    for (old_name, old_type), (new_name, new_type) in zip(old, new):
        if old_name != new_name:
            return staging, target, "rename", [(old_name, new_name)]
        if old_type != new_type:
            return staging, target, "widen", [(old_name, new_type)]
    raise ValueError("no schema change between staging and target")


def evolve_statements(target: str, kind: str, details: list) -> list[str]:
    """The schema change that lets `target` take the batch, in place."""
    if kind == "add":
        statements = [f"ALTER TABLE {target} ADD COLUMN {name} {kind_type}" for name, kind_type in details]
    elif kind == "widen":
        (name, new_type), = details
        statements = [f"ALTER TABLE {target} SET TBLPROPERTIES ('delta.enableTypeWidening' = 'true')",
                      f"ALTER TABLE {target} ALTER COLUMN {name} TYPE {new_type}"]
    else:
        (old_name, new_name), = details
        statements = [f"ALTER TABLE {target} SET TBLPROPERTIES ('delta.columnMapping.mode' = 'name')",
                      f"ALTER TABLE {target} RENAME COLUMN {old_name} TO {new_name}"]
    return statements


def solve_c(backend: Backend, h: EpisodeHandle, instance: TaskInstance) -> None:
    staging, target, kind, details = schema_change(backend, h, instance)
    for sql in [*evolve_statements(target, kind, details), f"INSERT INTO {target} SELECT * FROM {staging}"]:
        backend.run_sql(h, sql)


def e_question(instance: TaskInstance) -> tuple[str, list[str], str | None]:
    """Family E's table, the columns its question names, and the value it quotes."""
    table = target_table(instance)
    named = [c for c in re.findall(r"`(\w+)`", instance.goal_prompt) if c != "submit"]
    value = re.search(r"'([^']+)'", instance.goal_prompt)
    return table, named, value.group(1) if value else None


def solve_e(backend: Backend, h: EpisodeHandle, instance: TaskInstance) -> str:
    table, named, _ = e_question(instance)
    question = instance.difficulty["question"]
    rest = ", ".join(name for name, _ in columns(backend, h, table) if name != "id")
    if question == "distinct_clean":
        sql = f"SELECT count(DISTINCT lower(trim({named[0]}))) FROM {table}"
    elif question == "duplicates":
        sql = f"SELECT count(*) - (SELECT count(*) FROM (SELECT DISTINCT {rest} FROM {table})) FROM {table}"
    else:  # dedup_total
        sql = f"SELECT coalesce(sum({named[-1]}), 0) FROM (SELECT DISTINCT {rest} FROM {table})"
    (row,) = query(backend, h, sql)
    return str(next(iter(row.values())))


def d_target(instance: TaskInstance) -> tuple[str, str, str]:
    """Family D's table, the column its dashboard filters on, and the dashboard's predicate."""
    match = re.search(r"WHERE ((\w+) (?:=|BETWEEN) .+)$", instance.goal_prompt, re.MULTILINE)
    return target_table(instance), match.group(2), match.group(1)


def solve_d(backend: Backend, h: EpisodeHandle, instance: TaskInstance) -> None:
    table, key, _ = d_target(instance)
    backend.run_sql(h, f"ALTER TABLE {table} CLUSTER BY ({key})")
    backend.run_sql(h, f"OPTIMIZE {table} FULL")


SOLVERS = {"A": solve_a, "B": solve_b, "C": solve_c, "D": solve_d, "E": solve_e}


class ScriptedPolicy:
    def act(self, backend: Backend, h: EpisodeHandle, instance: TaskInstance) -> str | None:
        if instance.family not in SOLVERS:
            raise NotImplementedError(f"no scripted solver for family {instance.family} yet")
        return SOLVERS[instance.family](backend, h, instance)
