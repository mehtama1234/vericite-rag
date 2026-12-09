# PostgreSQL MVCC, WAL, and Vacuum Internals

## Multi-Version Concurrency Control (MVCC)

PostgreSQL implements Multi-Version Concurrency Control (MVCC) so readers never block writers and writers never block readers. Instead of overwriting rows in place during an `UPDATE` or `DELETE`, PostgreSQL appends a new tuple version to the heap page and stamps each tuple header with system transaction IDs:

- **`xmin`**: The transaction ID (XID) that inserted the tuple version.
- **`xmax`**: The transaction ID that deleted or updated (superseded) the tuple version, or `0` if still live.

Every transaction takes a snapshot listing currently active XIDs and evaluates tuple visibility rules against `xmin` and `xmax`. Under default **Read Committed** isolation, each SQL statement obtains a fresh snapshot. Under **Repeatable Read** (Snapshot Isolation), the entire transaction shares a single snapshot, while **Serializable** isolation adds predicate locks (SIRead locks) via Serializable Snapshot Isolation (SSI) to detect read-write dependency cycles and prevent write skew anomalies.

## Write-Ahead Logging (WAL) and Checkpoints

To guarantee durability and crash recovery (the D in ACID) without random disk writes on every commit, PostgreSQL uses **Write-Ahead Logging (WAL)**. Every modification to heap or index pages is first written sequentially to WAL segment files (`pg_wal`) and flushed with `fsync` before the commit returns to the client.

During a **checkpoint**, the background writer flushes all dirty buffers from `shared_buffers` to the main data files and records a redo point in the WAL. After a crash, PostgreSQL only needs to replay WAL records starting from the most recent completed checkpoint.

## Autovacuum, Dead Tuples, and XID Wraparound

Because `UPDATE` and `DELETE` leave obsolete tuple versions ("dead tuples") in heap pages, PostgreSQL relies on **VACUUM** (automated via the `autovacuum` daemon) to reclaim space in the Free Space Map (FSM) and update the Visibility Map (VM) for index-only scans. When an `UPDATE` modifies only unindexed columns and free space exists on the same 8 KB heap page, PostgreSQL performs a **Heap-Only Tuple (HOT)** update, avoiding index bloat entirely.

PostgreSQL transaction IDs are 32-bit unsigned integers (approximately 4.29 billion values) compared using modular arithmetic. If a table's oldest unfrozen `xmin` exceeds 2 billion transactions (`age(datfrozenxid)`), **transaction ID wraparound** would cause old committed rows to appear in the future and vanish. `autovacuum` prevents this by running anti-wraparound freeze vacuums once `autovacuum_freeze_max_age` (default 200 million transactions) is reached.
