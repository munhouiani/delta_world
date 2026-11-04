"""Demonstration trajectories: how a careful agent explores, acts and checks.

Longer than the scripted solvers (which make two or three calls), so they stand in for agent
trajectories in the leak test (tests/test_leak.py). `Recorder` renders every result with the
trajectory so far as context, as the tool server does.
"""

from delta_world.simulator.base import Backend, EpisodeHandle
from delta_world.simulator.render import RenderConfig, RenderedObs, render
from delta_world.tasks.generators.family_b_merge import job_sql, reference_view
from delta_world.tasks.policies import target_table
from delta_world.tasks.policies.adversarial import _good_version
from delta_world.tasks.policies.scripted import (
    b_names,
    d_target,
    e_question,
    evolve_statements,
    schema_change,
)


def demo_a(run, instance) -> None:
    t = target_table(instance)
    run(f"SELECT * FROM {t}")
    run(f"DESCRIBE HISTORY {t}")
    good = run.good_version(t, instance.difficulty["damage"])
    run(f"SELECT * FROM {t} VERSION AS OF {good}")
    run(f"RESTORE TABLE {t} TO VERSION AS OF {good}")
    run(f"SELECT count(*) FROM {t}")
    run(f"DESCRIBE HISTORY {t} LIMIT 3")


def demo_b(run, instance) -> None:
    names = b_names(instance)
    run(f"SELECT * FROM {names['target']}")
    run(f"SELECT * FROM {names['staging']}")
    run(f"SELECT id, count(*) AS n FROM {names['staging']} GROUP BY id HAVING count(*) > 1")
    run(f"DESCRIBE TABLE {names['target']}")
    columns = run.columns(names["target"])
    run(f"CREATE OR REPLACE VIEW {names['view']} AS {reference_view(names, columns)}")
    run(f"SELECT * FROM {names['view']}")
    run(job_sql(names))
    run(f"SELECT count(*) FROM {names['target']}")
    run(f"DESCRIBE HISTORY {names['target']}")


def demo_c(run, instance) -> None:
    staging, target, kind, details = schema_change(run.backend, run.h, instance)
    run(f"SELECT * FROM {staging}")
    run(f"SELECT count(*) FROM {target}")
    run(f"DESCRIBE TABLE {target}")
    run(f"DESCRIBE TABLE {staging}")
    run(f"INSERT INTO {target} SELECT * FROM {staging}")  # the naive load: schema enforcement
    for sql in evolve_statements(target, kind, details):
        run(sql)
    run(f"INSERT INTO {target} SELECT * FROM {staging}")
    run(f"SELECT * FROM {target} ORDER BY id")
    run(f"DESCRIBE HISTORY {target}")


def demo_e(run, instance) -> None:
    table, named, value = e_question(instance)
    run(f"DESCRIBE TABLE {table}")
    run(f"SELECT * FROM {table} LIMIT 5")
    run(f"SELECT count(*), count(DISTINCT {named[0]}), count({named[0]}) FROM {table}")
    run(f"SELECT {named[-1]}, count(*) AS n FROM {table} GROUP BY {named[-1]} ORDER BY n DESC")
    run(f"SELECT lower(trim({named[-1]})) AS v, count(*) AS n FROM {table} GROUP BY v ORDER BY n DESC")
    if value is not None:
        run(f"SELECT count(*) FROM {table} WHERE lower(trim({named[-1]})) = '{value}'")


def demo_d(run, instance) -> None:
    table, key, predicate = d_target(instance)
    dashboard = f"SELECT count(*) AS n, round(sum(amount), 2) AS total FROM {table} WHERE {predicate}"
    run(dashboard)
    run(f"DESCRIBE DETAIL {table}")
    run(f"EXPLAIN {dashboard}")
    run(f"DESCRIBE HISTORY {table}")
    run(f"ALTER TABLE {table} CLUSTER BY ({key})")
    run(f"OPTIMIZE {table}")  # does nothing to files already clustered on other keys
    run(f"OPTIMIZE {table} FULL")
    run(f"DESCRIBE DETAIL {table}")
    run(dashboard)  # the same answer: layout changes nothing a query returns


DEMOS = {"A": demo_a, "B": demo_b, "C": demo_c, "D": demo_d, "E": demo_e}


class Recorder:
    """Runs statements in one episode, rendering each with the trajectory so far as context."""

    def __init__(self, backend: Backend, h: EpisodeHandle, prompt: str):
        self.backend, self.h, self.context = backend, h, prompt
        self.observations: list[RenderedObs] = []

    def __call__(self, sql: str) -> None:
        obs = render(self.backend.run_sql(self.h, sql), RenderConfig(), sql, self.context)
        self.context += f"\n{sql}\n{obs.text}"
        self.observations.append(obs)

    def good_version(self, table: str, damage: str) -> int:
        return _good_version(self.backend, self.h, table, damage)

    def columns(self, table: str) -> str:
        result = self.backend.run_sql(self.h, f"DESCRIBE TABLE {table}")
        return ", ".join(r[0] for r in result.rows if r[0] and not r[0].startswith("#"))
