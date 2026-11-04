# Fidelity table: local simulator vs Databricks Free Edition

The simulator against a real workspace. The golden files in `tests/fidelity/golden/` were captured
on a Databricks Free Edition workspace, with every identifying value scrubbed. `tests/test_fidelity.py`
replays the same scenarios on the simulator and diffs every field.

Labels: **Match**, same after normalization. **Emulate**, real behaviour the simulator can
reproduce, so the shim implements it. **Template**, differs but carries no task-relevant
information, so the renderer templates it. **Gap**, differs and can't be reproduced, so it is
documented and expected in any sim-to-real result.

| | Real workspace | Simulator |
|---|---|---|
| Engine | DBR `19.12.x-aarch64-photon-scala2.13`, Spark 4.2.0 | Spark 4.2.0, Delta 4.4.1 |
| Client | databricks-connect 19.3.0, serverless | pyspark 4.2.0 Spark Connect |

## Five checks

1. **Can managed-table storage be listed? No.** `DESCRIBE DETAIL` returns an empty `location` for
   Unity Catalog managed tables, and `LIST` on it fails with `INVALID_PARAMETER_VALUE`
   (`INVALID_PATH_STRING`). So there is no file listing of table internals. The simulator
   must hide the location too.
2. **Do DBFS-root paths work? No.** `LIST 'dbfs:/'` shows only `/Volumes/`, `/Workspace/` and
   `/databricks-datasets/`. Writing under the root fails with `DBFS_DISABLED` (SQLSTATE 56038,
   "Public DBFS root is disabled"), and direct reads fail. Files live under `/Volumes` only; creating,
   writing, listing and reading a volume all work.
3. **Do error classes and SQLSTATEs match OSS Delta? Mostly.** Class and SQLSTATE are identical for
   `DELTA_VERSION_NOT_FOUND`, `DELTA_TIMESTAMP_EARLIER_THAN_COMMIT_RETENTION`,
   `DELTA_MULTIPLE_SOURCE_ROW_MATCHING_TARGET_ROW_IN_MERGE`, `DELTA_METADATA_MISMATCH`,
   `CAST_INVALID_INPUT` and `DELTA_UNSUPPORTED_ALTER_TABLE_CHANGE_COL_OP`. They differ in three
   places:
   - a rename without column mapping gets a subclass, `.ENABLE_COLUMN_MAPPING`, on Databricks
     (same SQLSTATE 0AKDC);
   - an RDD call raises `RDD_NOT_SUPPORTED` rather than `NOT_IMPLEMENTED` (both 0A000);
   - the serverless-only rejections, `NOT_SUPPORTED_WITH_SERVERLESS` (0A000), all succeed locally.
4. **Does automatic maintenance add history entries? Yes, and it shifts version numbers.**
   Auto-compaction commits `OPTIMIZE` (`operationParameters.auto = true`) straight after some
   writes: after the errant `DELETE` in family A and after the first `MERGE` in family B. A second
   capture reproduced it at the same point, so it is deterministic and can be emulated. The
   simulator commits none, so every later version differs. That matters most for family A, whose
   task is finding a version. Separately, one `OPTIMIZE` on a liquid-clustered table (family D)
   commits twice on Databricks: a clustering commit without file metrics, then the compaction.
   It returns one result row per commit. The simulator commits once. Predictive optimization may
   also act asynchronously; `workspace.delta_world_maint.maint` is kept for a re-check after a
   day: `... capture.script databricks --recheck-maintenance`.
5. **Which serverless runtime?** DBR 19.12.x on Spark 4.2.0. databricks-connect is pinned to
   19.3.0, the newest client, which connects cleanly.

## Differences found

| Observation | Real workspace | Simulator | Label | Action |
|---|---|---|---|---|
| Default table format | Delta when `USING` is omitted | Parquet (no history, time travel or RESTORE) | Emulate | done: `spark.sql.sources.default = delta` |
| Default table features | deletion vectors, row tracking, domain metadata, v2 checkpoints; protocol 3/7; zstd Parquet | appendOnly, invariants; protocol 1/2 | Emulate | done for DVs, row tracking, v2 checkpoints (server defaults) |
| Automatic liquid clustering | `clusterByAuto = true` and the `clustering` feature on new tables (seen in the second capture, not the first) | absent | Gap | Databricks picks the keys itself |
| DML `operationMetrics` | DELETE/UPDATE/MERGE write deletion vectors (the MERGE: 1 file + 1 DV) | rewrites files (2 files, 0 DVs) | Emulate | follows from the row above |
| Auto-compaction `OPTIMIZE` commits | yes, `auto = true` | none | Emulate | enable auto-compaction; match when it fires with a targeted capture |
| `INSERT` result | `num_affected_rows`, `num_inserted_rows` | empty | Emulate | return the commit's counts |
| `DESCRIBE HISTORY` columns | extra `queryHistoryStatementId` | absent | Template | add it as `<ID>` |
| `DESCRIBE DETAIL` | extra `statistics`, `clusterByAuto`; empty `location` | location is a path | Emulate | add the columns, blank the location |
| `DESCRIBE TABLE` | `# Clustering Information` section | absent | Emulate | |
| `SHOW TABLES` | column `database` | column `namespace` | Emulate | |
| Generated column names | `count(*)`, `count(DISTINCTregion)` | `count(1)`, `count(DISTINCT region)` | Emulate | |
| `OPTIMIZE` on a clustered table | two commits (clustering, then compaction), one result row each; `FULL` returns 3 rows | one commit, one row | Emulate | split the commit in the shim, or template history versions in family D |
| File layout at small scale | `OPTIMIZE` targets 16-64 MB files, so a small table compacts to one file; writes to a clustered table cluster on write (`clusteringOnWriteStatus`) | `OPTIMIZE` targets 32 KB files (scaled, for family D); writes do not cluster | Gap | family D's layout does not carry over; see below |
| `EXPLAIN` | Photon operators (`PhotonScan`, `PhotonResultStage`), `DictionaryFilters` | Spark operators (`FileScan`, `Filter`) | Gap | the `DataFilters` lines agree |
| Serverless restrictions | `NOT_SUPPORTED_WITH_SERVERLESS` for global temp views, `CACHE` / `UNCACHE` / `REFRESH TABLE`, `CLEAR CACHE` | all allowed | Emulate | shim |
| Three-part names, volumes, `current_version()` | supported | unsupported | Emulate | shim |
| Rename error subclass, RDD error class | see check 3 | | Emulate | shim |
| Timestamps, durations, expression IDs, user, cluster IDs, storage paths | | | Template | `simulator/render.py` |

## The regression test

`tests/fidelity/labels.json` is the per-field record: every difference between the golden
capture and a local capture carries a label, and `tests/test_fidelity.py` fails on any that
does not. There are 570 field differences: 265 gap, 180 template, 125 emulate. An `emulate` label marks a
difference the shim does not reproduce yet; when it does, the label goes. Notable findings:

- **A DELETE that matches no rows commits on Databricks;** OSS Delta commits nothing. Another
  source of version drift, besides auto-compaction.
- **Local DML does not write deletion vectors.** The table has the feature and the
  `{delete,update,merge}.deletionVectors.persistent` settings are on, yet OSS Delta 4.4
  rewrites files where the workspace adds DVs. Open question; until then DV and file-count
  metrics are a gap.
- **Isolation level:** the workspace records `WriteSerializable` for writes. OSS Delta's
  default-property route breaks CREATE TABLE, so this is a gap, rendered as trivial
  boilerplate.
- **Now emulated in the shim:** INSERT and CTAS row counts, SHOW TABLES' `database` column,
  `count(*)` / `count(DISTINCTx)` column names, the rename error's
  `ENABLE_COLUMN_MAPPING` subclass, and the `Etc/UTC` session zone.

## The spec moves

Two captures about an hour apart disagreed on new tables' defaults. The second
had automatic liquid clustering (`clusterByAuto`, plus the `clustering` and `v2Checkpoint`
features); the first did not. Free Edition's defaults change under us, so a fresh capture may differ from
these golden files.

## Consequences for the design

- **Families A, B and D cannot assume version arithmetic.** Auto-compaction and split `OPTIMIZE`
  commits insert versions, so generators and verifiers must read history rather than count
  writes. The renderer's "version = previous + 1" rule for trivial spans is wrong on the real
  workspace whenever a compaction lands between.
- **Families A and B learn deletion-vector metrics on the real workspace.** Unless the shim enables
  deletion vectors and row tracking by default, the world-model loss teaches OSS-default
  `operationMetrics` that the target never shows.
- **Family D's plan observations are a gap.** Photon plans can't be reproduced, which is a reason to lean on
  `DESCRIBE DETAIL`.
- **Family D's layout is scaled.** To lay out tens of thousands of rows over tens
  of files, the simulator sets `spark.databricks.delta.optimize.maxFileSize` and the clustering
  target cube size to 32 KB (`simulator/server.py`). OSS Delta has no per-table
  `delta.targetFileSize`, so this is server-wide; it changes nothing for the other families'
  tables, which stay under 32 KB. On Free Edition the same instances compact to one file, and
  any fix reads the whole table.
