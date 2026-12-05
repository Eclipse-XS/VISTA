# VISTA — Failure Taxonomy, Snapshot Reconciliation & Disaster Recovery Runbook

## 1. Typed Storage Error Taxonomy (`src/vista/storage/base.py`, `rclone.py`)

Every remote storage failure is classified into a canonical `StorageErrorCategory`. **Nonzero rclone exit codes are NEVER blindly interpreted as `NOT_FOUND`.**

| Category | Exception Class | Retryable? | Examples | Handling Policy |
|---|---|---|---|---|
| `NOT_FOUND` | `StorageNotFoundError` (also `FileNotFoundError`) | No | HTTP 404, `NoSuchKey`, `object not found`, rclone exit 3/4 (or empty S3 prefix check) | `stat()` returns `None`; `list_entries()` returns `[]`; `download_file()` raises. |
| `AUTH_FAILURE` | `StorageAuthError` | No | HTTP 401, `invalid_grant`, expired OAuth token, `SignatureDoesNotMatch` | Fail fast immediately (0 retries); never misclassified as missing object. |
| `PERMISSION_DENIED` | `StoragePermissionError` | No | HTTP 403 `AccessDenied`, `insufficientFilePermissions` | Fail fast immediately (0 retries); never misclassified as missing object. |
| `RATE_LIMITED` | `StorageRateLimitError` | **Yes** | HTTP 429, Google Drive 403 `userRateLimitExceeded`, S3 `SlowDown` | Bounded exponential backoff (`1s, 2s, 4s, ...` capped at `16s`) up to `max_retries`. |
| `TIMEOUT` | `StorageTimeoutError` | **Yes** | `subprocess.TimeoutExpired`, `context deadline exceeded`, `i/o timeout` | Bounded exponential backoff up to `max_retries`. |
| `TRANSIENT_FAILURE` | `StorageTransientError` | **Yes** | HTTP 500/502/503/504, `connection reset`, DNS failure, unknown nonzero exit code | Bounded exponential backoff up to `max_retries`; never treated as `NOT_FOUND`. |
| `INTEGRITY_FAILURE` | `StorageIntegrityError` / `CorruptedCacheError` | No | SHA-256 mismatch, MD5 mismatch, size mismatch, unreadable archive/Parquet | Fail closed; delete staging `.part` file; never promote corrupt bytes. |
| `CONFIGURATION_ERROR` | `StorageConfigurationError` / `DiskBudgetExceededError` | No | Missing rclone remote/binary, forbidden verb (`sync`/`delete`/`purge`), cache budget exceeded | Fail fast immediately with actionable diagnostics. |

---

## 2. Process-Safe Atomic Cache, Archive Security & Disk Budgets

1. **No shared `.part` collisions:** All downloads (`rclone.py`, `local.py`, `recovery.py`), Gold Parquet/pointer writes (`gold_publisher.py`), and cache index writes (`budget.py`) stage to `atomic_temp_path(target)` = `.<name>.<pid>.<tid>.<uuid10>.part` before atomic `Path.replace()`.
2. **Cross-platform interprocess locking:** `interprocess_file_lock()` (`msvcrt.locking` on Windows, `fcntl.flock` on POSIX) serializes concurrent downloads, extractions, snapshot publications, and `LATEST_SNAPSHOT.json` pointer updates.
3. **Archive security & bomb protection (`recovery.py`):**
   - `validate_archive_member_path()` blocks `..`, absolute paths, Windows drive letters, backslashes, and NUL bytes.
   - `_validate_tarinfo_safe()` rejects symlinks, hardlinks, FIFOs, and device nodes (`ArchiveSecurityError`).
   - Enforces `MAX_ARCHIVE_MEMBERS = 50,000`, `MAX_MEMBER_BYTES = 512 MiB` (checked against actual streamed bytes), and `MAX_TOTAL_EXTRACT_BYTES = 8 GiB`.
4. **Atomic local disk budget reservations & full read-lifecycle worker leases (`budget.py`, `recovery.py`, `dataset.py`):**
   - `LocalCacheBudgetManager` enforces `max_local_cache_gb` (default `6.0 GB`) and `min_free_disk_gb` headroom (default `2.0 GB`).
   - `reserve_space()` atomically reserves capacity for downloads and Bronze archive member extractions (accounting for `3.5×` expansion headroom when `include_xyz=True`), evicting eligible `verified_remote=True` non-leased LRU entries if needed, and failing closed with `DiskBudgetExceededError` when capacity cannot be satisfied.
   - `VistaMultimodalDataset.__getitem__()` enters `acquire_lease()` via `ExitStack` for RGB, Silver `.npz`, optional XYZ `.tiff`, and optional GT files across the full read/decode lifecycle.
5. **Fail-closed cache cleanup (`cache.py`):**
   - Verifies remote Bronze archive (size + MD5/SHA-256), ALL expected Silver split `.tar` shards, a committed Gold snapshot covering `category`, and zero active worker leases before deleting local cache files.

---

## 3. Gold Snapshot Commit Recovery & Reconciliation Runbook (`gold_publisher.py`)

> **Distributed-Transaction Reality:** PostgreSQL, the local filesystem, and Google Drive/S3 do **not** form an atomic distributed transaction. VISTA guarantees safety by uploading remote `manifest.json` **last** (only after every remote Parquet file and `schemas.json` passes checksum verification) and providing idempotent, fail-closed reconciliation across all crash boundaries.

### State Machine & Invariants

```text
STAGED  ──►  REMOTE_ARTIFACTS_VERIFIED  ──►  REMOTE_COMMITTED  ──►  COMMITTED
  │                    │                            │
  └────────────────────┴──► FAILED (uncommitted)    └──► Reconcilable to COMMITTED from durable remote manifest
```

- **I1–I2 (Safe Publication & Idempotent Retry):** Remote `manifest.json` is uploaded with `overwrite=False` only after `_verify_remote_staged_artifacts()` verifies every remote data file. Interrupted pre-manifest runs clean up safely and retry cleanly without overwriting committed snapshots.
- **I3 (Post-Manifest Crash Reconciliation):** If execution crashes after remote `manifest.json` upload (e.g., before local promotion or PostgreSQL commit), `reconcile_gold_snapshot()` (and automatic detection inside `publish_gold_datasets()`) downloads/verifies the remote manifest and every referenced artifact, reconstructs the local committed directory if lost (**I5**), and transactionally commits PostgreSQL `gold_snapshots` + `gold_exports` without duplicate rows (**I8**).
- **I4 (Remote Integrity Discrepancy Detection):** If PostgreSQL reports `COMMITTED`/`REMOTE_COMMITTED` while the remote manifest or any referenced artifact is missing or corrupted, reconciliation fails closed with `SnapshotIntegrityError`.
- **I6–I9 (Immutability, Latest Pointer Repair, Fail-Closed Conflicts):** Committed snapshots are never modified; `LATEST_SNAPSHOT.json` updates are protected by a single-writer interprocess lock and can be repaired independently via `repair_latest_snapshot_pointer()`; digest or manifest conflicts raise `SnapshotImmutabilityError`.
- **Concurrency Policy:** Per-snapshot publication & reconciliation acquire both a local interprocess lock (`.locks/snap_<id>.lock`) and a PostgreSQL transaction-scoped advisory lock (`pg_advisory_xact_lock`).

### Operator Commands
```powershell
# Reconcile all snapshots across PostgreSQL, local disk, and remote storage + repair LATEST_SNAPSHOT.json
.\.venv\Scripts\python.exe -m vista reconcile-snapshots --repair-latest

# Reconcile one specific snapshot_id
.\.venv\Scripts\python.exe -m vista reconcile-snapshots --snapshot-id <snapshot_id> --repair-latest

# Independently verify a local committed Gold snapshot
.\.venv\Scripts\python.exe -m vista verify-snapshot
```

---

## 4. Operational PostgreSQL Disaster Recovery Runbook (`src/vista/metadata/backup.py`)

### What Must Be Backed Up vs Reconstructed

| State Category | Source of Truth / Recovery Path | Reconstructible Without PG Backup? |
|---|---|---|
| Operational metadata (`categories`, `samples`, `bronze_archives`, `validation_results`, `silver_artifacts`, `quality_metrics`, `normalization_artifacts`, `ml_normalized_features`, `artifact_lineage`, `gold_snapshots`, `gold_exports`, `schema_migrations`, `pipeline_runs`, `stage_runs`, `file_manifests`, `dataset_versions`) | Verified `pg_dump --format=custom` backup (`pg_backup_v1` manifest + `vista_metadata.dump`) | **No** (full run history, multi-version intermediate records, and migration history require PG backup) |
| Local Gold snapshots (`data/gold/mvtec_3d_ad/snapshots/<id>/`) & `LATEST_SNAPSHOT.json` | Durable remote `gdrive:VISTA MVTEC3D/gold/...` via `vista reconcile-snapshots --repair-latest` | **Yes** |
| Local Bronze RGB/XYZ/GT & Silver `.npz` caches | Durable remote Bronze `.tar.xz` & Silver `.tar` shards via `VistaMultimodalDataset` / `ArtifactRecoveryManager` | **Yes** |
| Local DuckDB analytical warehouse (`data/warehouse/...`) | Rebuilt via `vista analytics [--snapshot-id <id>]` | **Yes** |
| Local MLflow store (`./mlruns/mlflow.db`) | Outside PostgreSQL backup; back up `./mlruns/` separately if retaining local experiment history | **No** |
| `rclone` OAuth credentials (`~/.config/rclone/rclone.conf`) & `.env` / `configs/storage.env` | Managed strictly outside VISTA backups and outside Git | Operator-managed secrets |

### Security & Encryption Guidance

- `backup_manifest.json` contains **zero passwords, tokens, or DSNs** (`_assert_no_secrets_in_text()` fails closed with `BackupSecurityError` if any credential pattern appears). `PGPASSWORD` is passed strictly via subprocess environment.
- **Transport vs At-Rest Encryption:** HTTPS upload to Google Drive or S3 protects bytes **in transit only** and is **NOT** confidential client-side at-rest encryption. Restrict local backup directories to owner-only permissions (`0700`/`0600`), and encrypt dumps client-side with `age` or `gpg` before uploading to shared or third-party cloud storage whenever operational metadata is sensitive.
- The backup holds one exported PostgreSQL snapshot for `pg_dump --snapshot` and the manifest queries. The manifest records exact VISTA table counts, migration IDs and the committed Gold IDs and manifest digests from that snapshot.
- After a restore with exact count, schema and registration checks, VISTA records a receipt bound to the backup manifest and dump digests. Local retention keeps the newest structurally valid archives and the newest restore-verified archive. Without a valid restore receipt it preserves every backup. Unreadable archives, linked directories and remote backups stay outside automated pruning.
- Use `backup_mlflow_sqlite(source, destination)` from `vista.analytics.mlflow_hook` to back up a local SQLite tracking store, including the store mounted by the optional server. It uses SQLite's online backup API and runs an integrity check. Retain the MLflow artifact root separately and restore to a new SQLite path before starting a server that uses the recovered state.

### Step-by-Step Backup & Full Host Recovery Procedure

```powershell
# 1. Create & verify a transactionally consistent backup (optionally upload to remote manifests/backups/postgres/)
.\.venv\Scripts\python.exe -m vista backup-db --keep-last 5 --upload

# 2. Independently verify an existing backup (checks manifest hygiene, SHA-256/MD5, and `pg_restore --list` TOC)
.\.venv\Scripts\python.exe -m vista verify-backup data\backups\postgres\<backup_id>

# 3. Full disaster recovery onto a fresh host & empty PostgreSQL database:
#    (a) Configure .env and configs/storage.env pointing to the fresh PostgreSQL DB and durable remote storage.
#    (b) Verify & restore PostgreSQL metadata, verify schema migrations + exact table row counts,
#        and reconstruct all committed Gold snapshots + LATEST_SNAPSHOT.json from remote storage:
.\.venv\Scripts\python.exe -m vista restore-db data\backups\postgres\<backup_id> --reconcile-snapshots

#    (c) Rebuild DuckDB analytical warehouse from the reconciled snapshot:
.\.venv\Scripts\python.exe -m vista analytics

#    (d) Any VistaMultimodalDataset instance now deterministically recovers RGB, Silver depth/normals,
#        optional XYZ, and test GT masks directly from durable remote storage with SHA-256 verification.
```

---

## 5. Schema Migration Safety & Forward-Recovery (`src/vista/metadata/database.py`)

1. **Before migrating a populated PostgreSQL database:** Create and verify a backup via `vista backup-db` (never run destructive migrations without a verified backup).
2. **Pre-migration check:** `check_pre_migration(engine)` inspects current tables, columns, existing constraints, and `schema_migrations` entries non-destructively.
3. **Idempotent additive execution:** `init_db(engine)` creates missing tables, adds new columns additively, backfills legacy v1 defaults (`val_v1`, `DEFAULT_VALIDATION_CONFIG_HASH`, `qual_v1`, `DEFAULT_QUALITY_CONFIG_HASH`, `fg_otsu_plane_v1`), upgrades unique constraints idempotently on PostgreSQL, and records applied versions in `schema_migrations`.
4. **Post-migration verification:** `verify_schema_migrations(engine)` confirms all expected tables, columns, PostgreSQL unique constraints, and `SCHEMA_VERSION` registration before returning.
5. **Rollback / Forward-recovery:** Because migrations are additive, rollback restores the pre-migration verified `pg_dump` backup (`vista restore-db <backup_dir> --clean`); forward-recovery re-runs idempotent `vista init-db`.

---

## 6. Pipeline & MLflow State Recovery

- **PostgreSQL state transitions (`repository.py`):** `InvalidStateTransitionError` blocks illegal terminal transitions (`SUCCEEDED -> FAILED`, `FAILED -> COMMITTED` without re-staging or verified remote reconciliation).
- **Prefect Model A stage recovery (`flows.py`):** Re-running `vista run-category <cat>` after any stage failure skips verified Bronze downloads, skips checkpointed Silver `.npz` bundles, and reuses or reconciles committed Gold snapshots idempotently.
- **MLflow single-writer guard (`mlflow_hook.py`):** Incompatible `(VISTA_MLFLOW_MODE, VISTA_MLFLOW_TRACKING_URI)` pairs are rejected at config load time; active HTTP server detection (`http://127.0.0.1:${VISTA_MLFLOW_PORT}/health`) blocks direct SQLite writes (`SQLITE_CONCURRENT_WRITER_BLOCKED`), and concurrent local writers are serialized via an advisory file lock.
