"""The Backend contract on the simulator, and the shim's serverless restrictions."""

import json
import uuid
from pathlib import Path

import pytest

pytest.importorskip("pyspark")

GOLDEN = Path(__file__).parent / "fidelity/golden"

FLOW = [
    "CREATE TABLE workspace.retail.orders (id INT, amount DECIMAL(10,2)) USING DELTA",
    "INSERT INTO workspace.retail.orders VALUES (1, 10.00), (2, 20.00)",
    ("MERGE INTO workspace.retail.orders t "
    "USING (SELECT 2 AS id, 25.00 AS amount UNION ALL SELECT 3, 30.00) s ON t.id = s.id "
    "WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *"),
    "DESCRIBE HISTORY workspace.retail.orders",
]


def golden_error(step: str) -> dict:
    steps = json.loads((GOLDEN / "restrictions.json").read_text())["steps"]
    error = next(s for s in steps if s["step"] == step)["error"]
    return {**error, "first_line": error["message"].split("\n")[0].rstrip(";")}


def check_contract(backend) -> None:
    h = backend.open_episode(uuid.uuid4().hex[:12], schema="retail")
    try:
        results = [backend.run_sql(h, q) for q in FLOW]
        assert all(r.ok for r in results), [r.error_message for r in results if not r.ok]
        history = results[-1]
        operations = [row[history.columns.index("operation")] for row in history.rows]
        assert "MERGE" in operations and operations[-1] == "CREATE TABLE"
        outputs = json.dumps([r.rows for r in results], default=str)
        assert h.names.physical_schema not in outputs and "spark_catalog" not in outputs
        for query in ("SELECT count(*) FROM retail.orders", "SELECT count(*) FROM orders"):
            assert backend.run_sql(h, query).rows == [(3,)]
    finally:
        backend.close_episode(h)


@pytest.mark.spark
def test_local_contract(local):
    check_contract(local)


@pytest.mark.spark
def test_episodes_with_one_logical_schema_are_isolated(local):
    a, b = (local.open_episode(uuid.uuid4().hex[:12], schema="retail") for _ in range(2))
    try:
        for h, n in ((a, 1), (b, 2)):
            local.run_sql(h, "CREATE TABLE workspace.retail.t (x INT) USING DELTA")
            local.run_sql(h, f"INSERT INTO workspace.retail.t SELECT id FROM range({n})")
        assert local.run_sql(a, "SELECT count(*) FROM workspace.retail.t").rows == [(1,)]
        assert local.run_sql(b, "SELECT count(*) FROM workspace.retail.t").rows == [(2,)]
    finally:
        local.close_episode(a)
        local.close_episode(b)


@pytest.mark.spark
@pytest.mark.parametrize(
    "step,run",
    [
        ("global_temp_view", lambda b, h: b.run_sql(h, "CREATE GLOBAL TEMP VIEW gv AS SELECT 1 AS x")),
        ("cache_table", lambda b, h: b.run_sql(h, "CACHE TABLE workspace.retail.r")),
        ("clear_cache", lambda b, h: b.run_sql(h, "-- comment\nCLEAR CACHE")),
        ("rdd", lambda b, h: b.run_python(h, "spark.range(3).rdd.count()")),
        ("spark_context", lambda b, h: b.run_python(h, "spark.sparkContext")),
    ],
)
def test_shim_raises_the_workspace_error(local, step, run):
    h = local.open_episode(uuid.uuid4().hex[:12], schema="retail")
    try:
        local.run_sql(h, "CREATE TABLE workspace.retail.r (id INT) USING DELTA")
        result = run(local, h)
    finally:
        local.close_episode(h)
    expected = golden_error(step)
    assert (result.error_class, result.sqlstate) == (expected["condition"], expected["sqlstate"])
    assert result.error_message == expected["first_line"].replace("delta_world_capture", "retail")


@pytest.mark.spark
def test_new_tables_have_the_workspace_features(local):
    steps = json.loads((GOLDEN / "a_time_travel.json").read_text())["steps"]
    real = next(s for s in steps if s["step"] == "detail_after_create")["rows"][0]
    h = local.open_episode(uuid.uuid4().hex[:12], schema="retail")
    try:
        local.run_sql(h, "CREATE TABLE workspace.retail.t (id INT) USING DELTA")
        detail = local.run_sql(h, "DESCRIBE DETAIL workspace.retail.t")
    finally:
        local.close_episode(h)
    row = dict(zip(detail.columns, detail.rows[0]))
    assert row["location"] == real["location"] == ""
    for key in ("minReaderVersion", "minWriterVersion"):
        assert row[key] == real[key], key
    # Automatic liquid clustering (clusterByAuto) adds `clustering`: a Databricks-only gap.
    assert set(row["tableFeatures"]) == set(real["tableFeatures"]) - {"clustering"}


@pytest.mark.spark
def test_same_steps_render_identically_across_episodes(local):
    from delta_world.simulator.masks import ENV_PREDICTABLE
    from delta_world.simulator.render import RenderConfig, render

    def run_once() -> list:
        h = local.open_episode(uuid.uuid4().hex[:12], schema="retail")
        rendered, context = [], ""
        try:
            for query in [*FLOW, "UPDATE workspace.retail.orders SET amount = 0 WHERE id = 1",
                          "DESCRIBE HISTORY workspace.retail.orders",
                          "SELECT * FROM workspace.retail.orders"]:
                obs = render(local.run_sql(h, query), RenderConfig(), query, context)
                rendered.append(obs)
                context += f"\n{query}\n{obs.text}"
        finally:
            local.close_episode(h)
        return rendered

    first, second = run_once(), run_once()
    assert first == second
    history = first[-2]
    assert history.obs_type == "history" and history.fraction(ENV_PREDICTABLE) < 0.5
