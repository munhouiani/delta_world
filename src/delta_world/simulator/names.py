"""Logical and physical names for an episode's namespace.

The agent always sees the workspace's surface: catalog `workspace`, and the schema its task
names (`workspace.retail.orders`). Concurrent rollouts of one task need separate schemas, so
each episode's tables live in `dw_<episode>`, and locally the catalog is Spark's
`spark_catalog`. Statements are rewritten logical -> physical on the way in, and every output
string physical -> logical on the way out, so physical names never reach an observation.
"""

import re
from dataclasses import dataclass
from typing import Any

CATALOG = "workspace"


def physical_schema(episode_id: str) -> str:
    return "dw_" + re.sub(r"[^0-9a-z]", "", episode_id.lower())


@dataclass(frozen=True)
class Names:
    schema: str  # the logical schema the agent uses
    physical_schema: str
    physical_catalog: str  # "spark_catalog" locally, "workspace" on Databricks

    @property
    def qualified(self) -> str:
        return f"{self.physical_catalog}.{self.physical_schema}"

    def to_physical(self, sql: str) -> str:
        cat, schema = re.escape(CATALOG), re.escape(self.schema)
        # /Volumes/workspace/retail/... -> /Volumes/workspace/dw_x/... (the catalog stays: volume
        # paths always name the Unity Catalog one)
        sql = re.sub(rf"(/Volumes/{cat}/){schema}(?=/|\b)", rf"\g<1>{self.physical_schema}", sql)
        start = r"(?<![\w.`])"
        # workspace.retail -> spark_catalog.dw_x, then retail.orders -> dw_x.orders
        sql = re.sub(rf"{start}`?{cat}`?\s*\.\s*`?{schema}`?(?![\w`])", self.qualified, sql)
        sql = re.sub(rf"{start}`?{schema}`?(?=\s*\.\s*`?\w)", self.physical_schema, sql)
        if self.physical_catalog != CATALOG:
            sql = re.sub(rf"{start}`?{cat}`?(?=\s*\.)", self.physical_catalog, sql)
            sql = re.sub(rf"(?i)(\bCATALOG\s+)`?{cat}`?(?![\w`])", rf"\g<1>{self.physical_catalog}", sql)
        return sql

    def to_logical(self, value: Any) -> Any:
        """Maps physical names back in a string, or recursively in a row, map or list."""
        if isinstance(value, str):
            value = value.replace(self.physical_schema, self.schema)
            if self.physical_catalog != CATALOG:
                value = re.sub(rf"\b{re.escape(self.physical_catalog)}\b", CATALOG, value)
            return value
        if isinstance(value, dict):
            return {self.to_logical(k): self.to_logical(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(self.to_logical(v) for v in value)
        return value
