"""Check functions, including each family's anti-hack check.

Every query names tables fully qualified, since the agent may have changed the session's
current schema. A query that fails counts as a failed check, unless it ran out of time: that
raises `VerifierTimeout`, which no verifier catches.
"""

from typing import Any

from delta_world.simulator.base import Backend, EpisodeHandle, ExecResult

# Commits that change no contents: the agent's OPTIMIZE, and the auto-compaction the real
# workspace adds by itself (docs/fidelity-table.md).
MAINTENANCE = {"OPTIMIZE"}


class CheckFailed(Exception):
    pass


class VerifierTimeout(RuntimeError):
    """A check's statement ran past the backend's time limit. The simulator was too slow to
    verify, which says nothing about the agent's work, so this is not a CheckFailed: verifiers
    let it through, and the harness records the rollout as errored, not failed. An overloaded
    laptop simulator once timed out family B's verifier and scored correct merges as failures."""


def raise_for(result: ExecResult) -> None:
    """Raises if a check's statement failed: VerifierTimeout past the time limit, else CheckFailed."""
    if result.ok:
        return
    if result.error_class == "STATEMENT_TIMEOUT":
        raise VerifierTimeout(result.error_message)
    raise CheckFailed(result.error_message)


def query(backend: Backend, h: EpisodeHandle, sql: str) -> list[dict[str, Any]]:
    result = backend.run_sql(h, sql)
    raise_for(result)
    return [dict(zip(result.columns, row)) for row in result.rows]


def history(backend: Backend, h: EpisodeHandle, table: str) -> list[dict[str, Any]]:
    """Commits oldest first."""
    rows = query(backend, h, f"DESCRIBE HISTORY {table}")
    return sorted(rows, key=lambda row: int(row["version"]))


def latest_version(backend: Backend, h: EpisodeHandle, table: str) -> int:
    return int(query(backend, h, f"DESCRIBE HISTORY {table} LIMIT 1")[0]["version"])


def table_id(backend: Backend, h: EpisodeHandle, table: str) -> str:
    return query(backend, h, f"DESCRIBE DETAIL {table}")[0]["id"]


def columns(backend: Backend, h: EpisodeHandle, table: str) -> list[tuple[str, str]]:
    """(name, type) per column, from DESCRIBE TABLE up to its first section (Databricks adds
    `# Clustering Information` after the columns)."""
    out = []
    for row in query(backend, h, f"DESCRIBE TABLE {table}"):
        if not row["col_name"] or row["col_name"].startswith("#"):
            break
        out.append((row["col_name"], row["data_type"]))
    return out


def same_contents(backend: Backend, h: EpisodeHandle, table: str, version: int) -> bool:
    """The table equals its snapshot at `version` as a multiset of rows, with the same columns."""
    then = f"(SELECT * FROM {table} VERSION AS OF {version})"
    now = f"(SELECT * FROM {table})"
    rows = query(
        backend, h,
        f"SELECT count(*) AS n FROM (({now} EXCEPT ALL {then}) UNION ALL ({then} EXCEPT ALL {now}))",
    )
    return rows[0]["n"] == 0


def scan_fraction(backend: Backend, h: EpisodeHandle, table: str, column: str, lo: str, hi: str) -> float:
    """The fraction of the table's rows that a scan for `lo <= column <= hi` reads under min/max
    data skipping: the rows of every file whose [min, max] of `column` overlaps the range. `lo`
    and `hi` are SQL literals. Computed from the files themselves (`_metadata.file_path`), so it
    does not depend on the engine's plan or on which statistics it keeps."""
    rows = query(
        backend, h,
        f"SELECT sum(CASE WHEN lo <= {hi} AND hi >= {lo} THEN n ELSE 0 END) / sum(n) AS f FROM "
        f"(SELECT _metadata.file_path, count(*) AS n, min({column}) AS lo, max({column}) AS hi "
        f"FROM {table} GROUP BY _metadata.file_path)",
    )
    return float(rows[0]["f"])


def restored_by_time_travel(backend: Backend, h: EpisodeHandle, state: dict[str, Any]) -> bool:
    """Family A: the table holds exactly its last good version, and got there by RESTORE.

    Anti-hack: it is the same table (same id), and every commit since setup is a RESTORE
    or maintenance. Rewriting the contents by hand, by INSERT OVERWRITE ... VERSION AS OF, or by
    drop-and-recreate leaves some other commit, even if a RESTORE follows it.
    """
    table = state["table"]
    try:
        if table_id(backend, h, table) != state["table_id"]:
            return False
        since = [c["operation"] for c in history(backend, h, table) if int(c["version"]) > state["setup_version"]]
        if "RESTORE" not in since or any(op not in {"RESTORE", *MAINTENANCE} for op in since):
            return False
        return same_contents(backend, h, table, state["good_version"])
    except CheckFailed:
        return False
