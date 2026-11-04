"""A local simulator of a Databricks workspace: Spark Connect and Delta Lake behind a shim."""

from functools import cache

from delta_world.simulator.base import Backend


@cache
def connect(spark_url: str) -> Backend:
    """The simulator client for `spark_url`, one per process."""
    from delta_world.simulator.local import LocalBackend

    return LocalBackend(spark_url)
