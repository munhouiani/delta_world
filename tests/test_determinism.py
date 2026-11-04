"""Two fresh Spark Connect sessions running the same script give byte-identical output.

Timestamps, durations and Catalyst expression IDs (`id#391`) are templated first, as the renderer
will do for every observation; everything else, including file and byte counts, must match.
"""

import json

import pytest

pytest.importorskip("pyspark")

from delta_world.simulator.render import template_value
from delta_world.simulator.server import SimulatorServer, free_port

pytestmark = pytest.mark.spark


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    srv = SimulatorServer(tmp_path_factory.mktemp("sim"), port=free_port())
    srv.start()
    yield srv
    srv.stop()


def merge_then_history(server: SimulatorServer) -> str:
    spark = server.session()
    try:
        spark.sql("CREATE SCHEMA t02")
        spark.sql("CREATE TABLE t02.target (id INT, v STRING) USING DELTA")
        spark.sql("INSERT INTO t02.target VALUES (1, 'a'), (2, 'b'), (3, 'c')")
        spark.sql("CREATE TABLE t02.source (id INT, v STRING) USING DELTA")
        spark.sql("INSERT INTO t02.source VALUES (2, 'B'), (3, NULL), (4, 'd')")
        merge = spark.sql(
            "MERGE INTO t02.target t USING t02.source s ON t.id = s.id "
            "WHEN MATCHED AND s.v IS NULL THEN DELETE "
            "WHEN MATCHED THEN UPDATE SET * "
            "WHEN NOT MATCHED THEN INSERT *"
        ).collect()
        history = spark.sql("DESCRIBE HISTORY t02.target").collect()
        rows = [r.asDict(recursive=True) for r in merge + history]
        return json.dumps(template_value(rows), sort_keys=True)
    finally:
        spark.sql("DROP SCHEMA IF EXISTS t02 CASCADE")
        spark.stop()


def test_merge_and_history_byte_identical_across_sessions(server):
    first = merge_then_history(server)
    assert '"operation": "MERGE"' in first
    assert first == merge_then_history(server)
