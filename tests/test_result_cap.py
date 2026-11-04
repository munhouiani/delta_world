"""Results are capped at the collect boundary, in SQL and inside Python cells."""

import uuid

import pytest

pytest.importorskip("pyspark")

from delta_world.simulator.execute import MAX_ROWS

pytestmark = pytest.mark.spark
N = 10_000_000


@pytest.fixture(scope="module")
def big(local):
    h = local.open_episode(uuid.uuid4().hex[:12], "warehouse")
    result = local.run_sql(h, f"CREATE TABLE workspace.warehouse.big AS SELECT id, id % 97 AS k, "
                              f"uuid() AS payload FROM range({N})")
    assert result.ok, result.error_message
    yield h
    local.close_episode(h)


def test_select_star_on_10m_rows_is_capped(local, big):
    result = local.run_sql(big, "SELECT * FROM workspace.warehouse.big")
    assert result.ok and result.truncated and len(result.rows) == MAX_ROWS


@pytest.mark.parametrize("call,expect", [
    ("print(len(spark.sql('SELECT * FROM workspace.warehouse.big').collect()))", f"capped at {MAX_ROWS}"),
    ("print(len(spark.table('workspace.warehouse.big').toPandas()))", f"capped at {MAX_ROWS}"),
    ("print(len(spark.table('workspace.warehouse.big').filter('k = 3').select('id').collect()))", f"\n{MAX_ROWS}"),
    ("print(len(spark.table('workspace.warehouse.big').take(10**9)))", str(MAX_ROWS)),
    ("print(len(spark.range(10**8).collect()))", f"capped at {MAX_ROWS}"),
    ("print(spark.table('workspace.warehouse.big').count())", str(N)),
])
def test_cells_are_capped(local, big, call, expect):
    result = local.run_python(big, call)
    assert result.ok, result.error_message
    assert expect in result.payload


def test_joins_and_columns_pass_through_the_cap(local, big):
    code = ("a = spark.table('workspace.warehouse.big').filter('id < 5')\n"
            "b = spark.range(3)\n"
            "print(sorted(r.id for r in a.join(b, a.id == b['id']).select(a.id).collect()))")
    result = local.run_python(big, code)
    assert result.ok, result.error_message
    assert "[0, 1, 2]" in result.payload
