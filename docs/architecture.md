# VISTA Data Engineering Architecture

## System Overview

VISTA is structured as a **modular monolith** following a **Medallion architecture** designed for bounded local disk usage on Windows 11 + WSL2 with durable cloud storage on Google Drive (`gdrive:VISTA MVTEC3D/`) and clean portability to AWS S3.

```text
Official MVTec 3D-AD (.tar.xz per category)
        │
        ▼
[1. Discover & Resumable Download]  ──► Bounded Local Cache (data/cache/)
        │
        ▼
[2. Bronze Layer — Immutable]       ──► gdrive:VISTA MVTEC3D/bronze/mvtec_3d_ad/[<ver>/]<cat>/
   - Raw source archives (.tar.xz)      - Never overwritten if content differs (BronzeImmutabilityError)
   - Checksummed sample manifests       - Non-1.0.0 dataset versions isolated under <ver>/
        │
        ▼
[3. Multimodal Validation]          ──► PostgreSQL (validation_results) + quarantine_manifest.json
   - RGB/XYZ/GT presence & class_ids    - Versioned by (validation_version, validation_config_hash)
   - Spatial alignment, NaN/Inf/bounds  - Exact/near duplicate & cross-split leakage checks
        │
        ▼
[4. Silver Layer — Reproducible]    ──► gdrive:VISTA MVTEC3D/silver/mvtec_3d_ad/[<ver>/]<prep>_<hash>/<cat>/
   - Aligned float32 depth maps         - Deterministic fixed-ZIP-timestamp .npz bundles
   - Valid-neighbor gated normal maps   - Per-split deterministic .tar shards + Bronze->Silver lineage
        │
        ▼
[5. Quality & Train-Only Norm]      ──► PostgreSQL (quality_metrics, normalization_artifacts, ml_normalized_features)
   - Raw global & foreground metrics    - Versioned by (extractor_ver, fg_method_ver, quality_config_hash)
   - Frozen train-only ML parameters    - Strictly invariant to validation & test distributions
        │
        ▼
[6. Immutable Gold Snapshots]       ──► gdrive:VISTA MVTEC3D/gold/mvtec_3d_ad/snapshots/<snapshot_id>/
   - REPEATABLE READ DB extraction      - Version-scoped SnapshotExportScope (zero cross-version mixing)
   - Crash-recoverable staged->commit   - Remote manifest.json uploaded LAST; idempotent reconcile-snapshots
   - contracts_v1 / v2 / v3 compat      - 14 provenance fields + MLflow hook + PyTorch loader (optional XYZ)
        │
        ▼
[7. Analytical Warehouse & EDA]     ──► DuckDB + dbt (dim_*, fct_*, mart_*) -> 16 deterministic SQL + Reports
   - Domain A: Immutable dataset views  - Snapshot-isolated DuckDB rebuilds (`--snapshot-id`, fail closed)
   - Domain B: Operational telemetry    - analytical_run_manifest.json with code revisions & cutoff UTC
```

## Operational Metadata & Disaster Recovery (PostgreSQL 16+)

Large binary payloads are **never** stored as PostgreSQL BLOBs. PostgreSQL tracks **16 normalized operational, provenance, and contract tables**:

- `schema_migrations` (explicit applied migration registry + pre/post schema verification)
- `dataset_versions`, `categories`
- `pipeline_runs`, `stage_runs` (with `attempt_number`, `is_retry`, canonical statuses: `RUNNING`, `SUCCEEDED`, `FAILED`, `INTERRUPTED`, `SKIPPED`)
- `bronze_archives`, `samples`, `file_manifests`
- `validation_results` (unique grain `(sample_pk, validation_version, validation_config_hash)`)
- `quality_metrics` (unique grain `(sample_pk, preprocessing_version, config_hash, quality_extractor_version, fg_method_version, quality_config_hash)`)
- `normalization_artifacts`, `ml_normalized_features`
- `silver_artifacts`, `artifact_lineage`
- `gold_snapshots` (reconciliation state machine: `STAGED` → `REMOTE_ARTIFACTS_VERIFIED` → `REMOTE_COMMITTED` → `COMMITTED` / `FAILED`), `gold_exports` (unique `(snapshot_id, table_name)`)

Operational metadata is backed up via verified, transactionally consistent `pg_dump --format=custom` backups (`vista backup-db` / `verify-backup` / `restore-db --reconcile-snapshots`), enabling full recovery onto a fresh host and empty PostgreSQL database without relying on the original local PostgreSQL volume (see [docs/engineering/failure-recovery.md](engineering/failure-recovery.md)).
