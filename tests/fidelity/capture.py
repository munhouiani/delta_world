"""The fixed capture script: the operations the generators produce, on identical synthetic data.

The golden files are these scenarios recorded on a real Databricks Free Edition workspace.
`capture` replays them on the local simulator, shim included, for tests/test_fidelity.py. Errors
keep their first line: the plan dump after it is per-run noise the renderer drops too.
"""

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from delta_world.simulator.base import Backend, EpisodeHandle, ExecResult
from delta_world.simulator.render import template_text, template_value

SCHEMA = "delta_world_capture"
MAINT_SCHEMA = "delta_world_maint"
NAMES = {"cat": "workspace", "schema": SCHEMA, "s": f"workspace.{SCHEMA}", "m": f"workspace.{MAINT_SCHEMA}"}


@dataclass(frozen=True)
class Py:
    """A Python step, run with run_python (`spark` bound)."""

    code: str


Action = str | Py

SCENARIOS: dict[str, list[tuple[str, Action]]] = {
    "environment": [
        ("current_version", "SELECT current_version()"),
        ("spark_version", "SELECT version()"),
        ("current_namespace", "SELECT current_catalog(), current_schema()"),
        ("ansi", "SET spark.sql.ansi.enabled"),
        ("time_zone", "SET spark.sql.session.timeZone"),
        ("set_shuffle_partitions", "SET spark.sql.shuffle.partitions = 4"),
    ],
    "a_time_travel": [
        ("create", "CREATE TABLE {s}.orders (id INT, name STRING, amount DECIMAL(10,2)) USING DELTA"),
        ("detail_after_create", "DESCRIBE DETAIL {s}.orders"),
        ("tblproperties", "SHOW TBLPROPERTIES {s}.orders"),
        ("insert_1", "INSERT INTO {s}.orders VALUES (1, 'alpha', 10.00), (2, 'beta', 20.00)"),
        ("insert_2", "INSERT INTO {s}.orders VALUES (3, 'gamma', 30.00), (4, 'delta', 40.00)"),
        ("update", "UPDATE {s}.orders SET amount = amount * 2 WHERE id = 2"),
        ("errant_delete", "DELETE FROM {s}.orders WHERE amount > 15"),
        ("bad_overwrite", "INSERT OVERWRITE {s}.orders VALUES (9, 'bogus', 0.00)"),
        ("history", "DESCRIBE HISTORY {s}.orders"),
        ("version_as_of", "SELECT * FROM {s}.orders VERSION AS OF 3 ORDER BY id"),
        ("version_out_of_range", "SELECT * FROM {s}.orders VERSION AS OF 99"),
        ("timestamp_before_creation",
         "SELECT * FROM {s}.orders TIMESTAMP AS OF '2000-01-01 00:00:00'"),
        ("restore", "RESTORE TABLE {s}.orders TO VERSION AS OF 3"),
        ("after_restore", "SELECT * FROM {s}.orders ORDER BY id"),
        ("delete_no_match", "DELETE FROM {s}.orders WHERE id = 999"),
        ("history_final", "DESCRIBE HISTORY {s}.orders"),
    ],
    "b_merge": [
        ("create_target", "CREATE TABLE {s}.customers (id INT, city STRING, tier STRING) USING DELTA"),
        ("seed_target", ("INSERT INTO {s}.customers VALUES "
                        "(1, 'oslo', 'gold'), (2, 'lima', 'silver'), (3, 'pune', 'bronze'), "
                        "(4, NULL, 'silver')")),
        ("create_source", "CREATE TABLE {s}.updates (id INT, city STRING, tier STRING) USING DELTA"),
        ("seed_source", ("INSERT INTO {s}.updates VALUES "
                        "(2, 'lima', 'gold'), (2, 'lima', 'platinum'), (5, 'kyiv', 'bronze'), "
                        "(NULL, 'rome', 'gold')")),
        ("merge_duplicate_source_keys",
         ("MERGE INTO {s}.customers t USING {s}.updates s ON t.id = s.id "
         "WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *")),
        ("dedupe_source", "DELETE FROM {s}.updates WHERE tier = 'platinum'"),
        ("merge_full",
         ("MERGE INTO {s}.customers t USING {s}.updates s ON t.id = s.id "
         "WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT * "
         "WHEN NOT MATCHED BY SOURCE AND t.tier = 'bronze' THEN DELETE")),
        ("merge_null_in_condition",
         ("MERGE INTO {s}.customers t "
         "USING (SELECT 4 AS id, CAST(NULL AS STRING) AS city, 'gold' AS tier) s "
         "ON t.city = s.city WHEN MATCHED THEN UPDATE SET tier = s.tier "
         "WHEN NOT MATCHED THEN INSERT *")),
        ("count_by_id", "SELECT id, count(*) AS n FROM {s}.customers GROUP BY id ORDER BY id"),
        ("history", "DESCRIBE HISTORY {s}.customers"),
    ],
    "c_schema": [
        ("create", "CREATE TABLE {s}.events (id INT, kind STRING, value INT) USING DELTA"),
        ("detail_after_create", "DESCRIBE DETAIL {s}.events"),
        ("seed", "INSERT INTO {s}.events VALUES (1, 'click', 3), (2, 'view', 5)"),
        ("insert_extra_column", "INSERT INTO {s}.events VALUES (3, 'click', 7, 'extra')"),
        ("insert_wrong_type", "INSERT INTO {s}.events VALUES (4, 'view', 'not-a-number')"),
        ("insert_missing_column", "INSERT INTO {s}.events (id, kind) VALUES (5, 'view')"),
        ("add_column", "ALTER TABLE {s}.events ADD COLUMN source STRING"),
        ("widen_type", "ALTER TABLE {s}.events ALTER COLUMN value TYPE BIGINT"),
        ("enable_type_widening",
         "ALTER TABLE {s}.events SET TBLPROPERTIES ('delta.enableTypeWidening' = 'true')"),
        ("widen_type_after", "ALTER TABLE {s}.events ALTER COLUMN value TYPE BIGINT"),
        ("rename_column", "ALTER TABLE {s}.events RENAME COLUMN kind TO event_kind"),
        ("enable_column_mapping",
         "ALTER TABLE {s}.events SET TBLPROPERTIES ('delta.columnMapping.mode' = 'name')"),
        ("rename_column_after", "ALTER TABLE {s}.events RENAME COLUMN kind TO event_kind"),
        ("merge_with_schema_evolution",
         ("MERGE WITH SCHEMA EVOLUTION INTO {s}.events t "
         "USING (SELECT 6 AS id, 'view' AS event_kind, CAST(1 AS BIGINT) AS value, "
         "'web' AS source, 'eu' AS region) s "
         "ON t.id = s.id WHEN NOT MATCHED THEN INSERT *")),
        ("read_after", "SELECT * FROM {s}.events ORDER BY id"),
        ("describe", "DESCRIBE TABLE {s}.events"),
        ("detail", "DESCRIBE DETAIL {s}.events"),
        ("history", "DESCRIBE HISTORY {s}.events"),
    ],
    "d_clustering": [
        ("create_clustered",
         ("CREATE TABLE {s}.metrics (id INT, region STRING, reading DOUBLE) "
         "USING DELTA CLUSTER BY (region)")),
        *[(f"seed_{i}",
           ("INSERT INTO {s}.metrics SELECT CAST(id AS INT), "
           "CASE CAST(id % 4 AS INT) WHEN 0 THEN 'north' WHEN 1 THEN 'south' "
           "WHEN 2 THEN 'east' ELSE 'west' END, CAST(id AS DOUBLE) * 1.5 "
           f"FROM range({i * 250}, {(i + 1) * 250})"))
          for i in range(4)],
        ("detail", "DESCRIBE DETAIL {s}.metrics"),
        ("explain_filter", "EXPLAIN SELECT * FROM {s}.metrics WHERE region = 'north'"),
        ("explain_cast_predicate",
         "EXPLAIN SELECT * FROM {s}.metrics WHERE CAST(id AS STRING) = '42'"),
        ("optimize", "OPTIMIZE {s}.metrics"),
        ("detail_after_optimize", "DESCRIBE DETAIL {s}.metrics"),
        ("cluster_by_other", "ALTER TABLE {s}.metrics CLUSTER BY (id)"),
        ("optimize_full", "OPTIMIZE {s}.metrics FULL"),
        ("detail_final", "DESCRIBE DETAIL {s}.metrics"),
        ("history", "DESCRIBE HISTORY {s}.metrics"),
    ],
    "e_data_quality": [
        ("create",
         ("CREATE TABLE {s}.sales USING DELTA AS SELECT CAST(id AS INT) AS id, "
         "CASE WHEN id % 7 = 0 THEN NULL ELSE concat('r', CAST(id % 3 AS STRING)) END AS region, "
         "CAST(id * 2.5 AS DECIMAL(10,2)) AS amount FROM range(50)")),
        ("show_tables", "SHOW TABLES IN {s}"),
        ("describe", "DESCRIBE TABLE {s}.sales"),
        ("describe_extended", "DESCRIBE TABLE EXTENDED {s}.sales"),
        ("show_columns", "SHOW COLUMNS IN {s}.sales"),
        ("aggregates",
         ("SELECT count(*), count(DISTINCT region), sum(amount), avg(amount), min(id), max(id) "
         "FROM {s}.sales")),
        ("null_count", "SELECT count(*) FILTER (WHERE region IS NULL) AS nulls FROM {s}.sales"),
    ],
    "restrictions": [
        ("create", "CREATE TABLE {s}.r (id INT) USING DELTA"),
        ("global_temp_view", "CREATE GLOBAL TEMP VIEW gv AS SELECT 1 AS x"),
        ("temp_view", "CREATE TEMP VIEW tv AS SELECT 1 AS x"),
        ("cache_table", "CACHE TABLE {s}.r"),
        ("uncache_table", "UNCACHE TABLE {s}.r"),
        ("refresh_table", "REFRESH TABLE {s}.r"),
        ("clear_cache", "CLEAR CACHE"),
        ("spark_context", Py("spark.sparkContext")),
        ("rdd", Py("spark.range(3).rdd.count()")),
        ("list_dbfs_root", "LIST 'dbfs:/'"),
        ("write_dbfs_root", Py("spark.range(3).write.mode('overwrite').parquet('dbfs:/tmp/delta_world_probe')")),
        ("read_dbfs_root", "SELECT * FROM parquet.`dbfs:/tmp/delta_world_probe`"),
        ("list_table_storage", Py(
            "location = spark.sql('DESCRIBE DETAIL {s}.r').first()['location']\n"
            "spark.sql(f\"LIST '{{location}}'\").show()")),
        ("create_volume", "CREATE VOLUME {s}.files"),
        ("write_volume", Py(
            "spark.range(3).write.mode('overwrite').parquet('/Volumes/{cat}/{schema}/files/probe')")),
        ("list_volume", "LIST '/Volumes/{cat}/{schema}/files/'"),
        ("read_volume", "SELECT count(*) AS n FROM parquet.`/Volumes/{cat}/{schema}/files/probe`"),
        ("two_part_name", "SELECT * FROM {schema}.r"),
        ("one_part_name", "SELECT * FROM r"),
    ],
    # Path-based writes outside /Volumes: a model's relative
    # `df.write.parquet("delta/updated_sessions")` landed in the local simulator's working
    # directory. What does the workspace say to each form?
    "path_writes": [
        ("write_relative", Py("spark.range(3).write.mode('overwrite').parquet('delta_world_probe/relative')")),
        ("write_relative_csv", Py("spark.range(3).write.mode('overwrite').csv('delta_world_probe_csv')")),
        ("write_absolute", Py("spark.range(3).write.mode('overwrite').parquet('/tmp/delta_world_probe_abs')")),
        ("write_file_scheme", Py("spark.range(3).write.mode('overwrite').parquet('file:/tmp/delta_world_probe_file')")),
        ("write_delta_absolute", Py(
            "spark.range(3).write.format('delta').mode('overwrite').save('/tmp/delta_world_probe_delta')")),
        ("save_as_table_with_path", Py(
            "spark.range(3).write.mode('overwrite').option('path', '/tmp/delta_world_probe_ext')"
            ".saveAsTable('{s}.ext')")),
        ("create_table_location", "CREATE TABLE {s}.loc (id INT) USING DELTA LOCATION '/tmp/delta_world_probe_loc'"),
        ("insert_overwrite_directory",
         "INSERT OVERWRITE DIRECTORY '/tmp/delta_world_probe_dir' USING parquet SELECT 1 AS x"),
        ("read_absolute", "SELECT * FROM parquet.`/tmp/delta_world_probe_abs`"),
        ("read_relative", "SELECT * FROM parquet.`delta_world_probe/relative`"),
    ],
    # The same paths through the DataFrame reader, and SQL's OPTIONS (path ...).
    "path_reads": [
        ("read_df_absolute", Py("print(spark.read.parquet('/tmp/delta_world_probe_abs').count())")),
        ("read_df_relative", Py("print(spark.read.parquet('delta_world_probe/relative').count())")),
        ("read_df_file_scheme", Py("print(spark.read.text('file:/tmp/delta_world_probe_file').count())")),
        ("read_df_load_option", Py(
            "print(spark.read.format('parquet').option('path', '/tmp/delta_world_probe_abs').load().count())")),
        ("create_table_options_path",
         "CREATE TABLE {s}.opt (id INT) USING parquet OPTIONS (path '/tmp/delta_world_probe_opt')"),
    ],
}

MAINTENANCE: list[tuple[str, Action]] = [
    ("create", "CREATE TABLE IF NOT EXISTS {m}.maint (id INT, v STRING) USING DELTA"),
    *[(f"insert_{i}", f"INSERT INTO {{m}}.maint VALUES ({i}, 'v{i}')") for i in range(5)],
    ("history", "DESCRIBE HISTORY {m}.maint"),
]


def record(step: str, action: Action, result: ExecResult, identities: dict) -> dict:
    out: dict[str, Any] = {"step": step}
    if isinstance(action, Py):
        out["python"] = action.code.format(**NAMES)
    else:
        out["sql"] = action.format(**NAMES)
    out["ok"] = result.ok
    if not result.ok:
        out["error"] = {
            "condition": result.error_class,
            "sqlstate": result.sqlstate,
            "message": template_text((result.error_message or "").split("\n")[0].rstrip(";"), identities),
        }
    elif isinstance(action, Py):
        out["stdout"] = template_text(result.payload, identities)
    else:
        out["columns"] = result.columns
        out["rows"] = template_value([dict(zip(result.columns, row)) for row in result.rows], identities)
    return out


def run(backend: Backend, h: EpisodeHandle, action: Action) -> ExecResult:
    if isinstance(action, Py):
        return backend.run_python(h, action.code.format(**NAMES))
    return backend.run_sql(h, action.format(**NAMES))


def replay(backend: Backend, out_dir: Path, name: str, steps: list, schema: str) -> None:
    h = backend.open_episode(uuid.uuid4().hex[:12], schema)
    try:
        records = [record(step, action, run(backend, h, action), {}) for step, action in steps]
    finally:
        backend.close_episode(h)
    text = json.dumps({"scenario": name, "backend": "local", "steps": records}, indent=2, sort_keys=True, default=str)
    (out_dir / f"{name}.json").write_text(text + "\n")


def capture(backend: Backend, out_dir: Path) -> None:
    """Replays every scenario into `out_dir`."""
    for name, steps in SCENARIOS.items():
        replay(backend, out_dir, name, steps, SCHEMA)
    replay(backend, out_dir, "maintenance", MAINTENANCE, MAINT_SCHEMA)
