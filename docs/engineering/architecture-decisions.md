# VISTA — Architecture Decision Records (ADRs)

## ADR-001: Modular Monolith with Medallion Layers over Microservices
- **Decision:** Keep a single Python package (`src/vista/`) with strict submodule boundaries (`storage`, `metadata`, `ingestion`, `validation`, `preprocessing`, `quality`, `contracts`, `analytics`, `orchestration`).
- **Rationale:** Category-by-category processing on a single Windows 11 + WSL2 workstation with bounded disk (`max_local_cache_gb=6.0`) does not benefit from Spark, Kafka, Kubernetes, or network-separated microservices. The modular monolith gives zero-serialization-overhead NumPy/OpenCV transforms, clean unit/E2E testing, and straightforward S3 portability.

## ADR-002: Prefect Execution Model A (Local Ephemeral Execution + PostgreSQL State Store)
- **Decision:** Standardize on **Model A** — local ephemeral Prefect 3 task/flow execution for DAG dependencies, retries, and timeouts, with PostgreSQL (`vista-postgres`) as the single authoritative persistent operational state store (`pipeline_runs`, `stage_runs`).
- **Rejected Alternative (Model B — Persistent Prefect Server & Worker Daemon):** Rejected because VISTA processes benchmark categories on demand via CLI without cron scheduling or multi-node distributed workers. Running a permanent Prefect server daemon would duplicate operational state already tracked in PostgreSQL.

## ADR-003: Unified MLflow 3.x Store Shared by Local and Container Modes
- **Decision:** Standardize on `mlflow-skinny>=3.0,<4.0` with three explicit modes (`VISTA_MLFLOW_MODE=local|server|disabled`). Both `local` (`sqlite:///mlruns/mlflow.db`) and optional Docker `server` (`compose.yaml` `--profile mlflow` mounting `./mlruns:/mlflow` with `ghcr.io/mlflow/mlflow:v3.1.0`) share the **exact same SQLite experiment store**, eliminating disconnected histories and the prior 3.x-vs-2.17 version mismatch. Separate `mlflow_log_task` from `publish_gold_task` with explicit `VISTA_MLFLOW_FAILURE_POLICY=warn|strict`.

## ADR-004: Versioned Idempotent Additive Migrations in `database.py` (No Alembic Yet)
- **Decision:** Retain idempotent additive migrations + deterministic backfills in `src/vista/metadata/database.py` backed by an explicit `schema_migrations` registry (`SCHEMA_VERSION = "002_transformation_versioning_and_constraints"`), `check_pre_migration()`, and `verify_schema_migrations()`.
- **Justification:** All 16 operational tables evolve additively with explicit PostgreSQL unique-constraint upgrades (`uq_validation_sample_ver_cfg`, `uq_quality_sample_ver_cfg`, `uq_gold_export_snapshot_table`) verified against populated PostgreSQL instances without data loss. Forward-recovery via verified `pg_dump` backups before migration avoids Alembic overhead for a single-engineer modular monolith.

## ADR-005: Versioned Gold Contracts (`contracts_v1` & `contracts_v2` Preserved Alongside `contracts_v3`)
- **Decision:** Evolve `CONTRACT_VERSION` to `contracts_v3` adding explicit validation/quality transformation version hashes (`validation_config_hash`, `quality_extractor_version`, `quality_config_hash`, `fg_method_version`) and direct XYZ locators (`xyz_relpath`, `xyz_sha256` in ML partition tables), while preserving `GOLD_SCHEMAS_V1` (`contracts_v1`) and `GOLD_SCHEMAS_V2` (`contracts_v2`) in `src/vista/contracts/schemas.py`, `VistaMultimodalDataset`, and `dbt` staging views (via DuckDB `UNION ALL BY NAME` schema stubs).
- **Rationale:** Guarantees that all 4 previously committed immutable snapshots (`3 × contracts_v1`, `1 × contracts_v2`) remain independently verifiable, queryable in `dbt`, and readable by `VistaMultimodalDataset` (including optional `include_xyz=True`) without ever mutating historical snapshots.

## ADR-006: Remove Unused Direct Dependencies (`pydantic`, `pydantic-settings`) and Keep PyTorch Optional
- **Decision:** Remove unused `pydantic` and `pydantic-settings` from `pyproject.toml`; expose PyTorch under `[project.optional-dependencies] ml = ["torch>=2.4"]`.
- **Rationale:** Configuration uses stdlib `dataclasses` + `PyYAML`; removing dead dependencies tightens supply-chain surface and install times while preserving fast DE-only CI installs and optional CPU/GPU PyTorch verification.

## ADR-007: Structured Logging + PostgreSQL Telemetry + SQL Analytics (No Grafana/Prometheus)
- **Decision:** Use `structlog` structured events + PostgreSQL `stage_runs`/`pipeline_runs` + DuckDB `07_pipeline_performance.sql` for observability.
- **Rationale:** Covers run/stage IDs, attempts, retries, durations, item counts, bytes transferred, cache usage, failure categories, snapshot IDs, and DQ summaries without adding Prometheus/Grafana containers that provide no unmet capability for batch category runs.

## ADR-008: Retain `fg_otsu_plane_v1` as Active Baseline Alongside Explicit `fg_otsu_holefill_lcc_v2`
- **Decision:** Keep `fg_otsu_plane_v1` as the default `silver_v1` baseline and expose `fg_otsu_holefill_lcc_v2` strictly under an explicit version identifier (`QualityConfig.fg_method_version`) tracked in PostgreSQL unique keys, normalization artifact keys, and Gold snapshot provenance.
- **Rationale:** Silently swapping the foreground mask method would alter all historical quality features and break reproducibility with existing snapshots; explicit versioning enables clean side-by-side comparison without contaminating historical records.

## ADR-009: Crash-Recoverable Gold Snapshot Publication & Idempotent Reconciliation
- **Decision:** Treat remote `manifest.json` (uploaded last after full remote artifact checksum verification) as the durable commit marker and implement an explicit, idempotent reconciliation state machine (`STAGED -> REMOTE_ARTIFACTS_VERIFIED -> REMOTE_COMMITTED -> COMMITTED` / `FAILED`) with `vista reconcile-snapshots`, interprocess + PostgreSQL advisory locks, and single-writer `LATEST_SNAPSHOT.json` pointer updates.
- **Rationale:** PostgreSQL, the local filesystem, and Google Drive/S3 do **not** provide a distributed atomic transaction. Explicit reconciliation guarantees that any interruption across the 11 publication boundaries either completes safely from verified remote artifacts or fails closed without duplicating records or mutating committed snapshots.

## ADR-010: Verified `pg_dump` Custom Backups (`pg_backup_v1`) Paired with Remote Snapshot Reconciliation
- **Decision:** Use PostgreSQL's built-in transactionally consistent `pg_dump --format=custom` + SHA-256/MD5/row-count manifest (`src/vista/metadata/backup.py`) rather than introducing a separate backup daemon or infrastructure stack, paired with `reconcile_recovered_platform()` to rebuild local Gold/Silver/Bronze caches from durable object storage.
- **Rationale:** Keeps operational recovery simple, verifiable (`pg_restore --list` + post-restore `verify_schema_migrations()` + exact table row-count verification), credential-free in manifests, and honest about client-side encryption vs HTTPS transport.

## ADR-011: Optional Organized XYZ Access (`xyz_v1`) via Lazy/Hydrated Bronze Recovery
- **Decision:** Keep Silver lightweight (`depth`, `valid_mask`, `normals`) without duplicating bulky raw XYZ `.tiff` files into Silver, and expose optional organized XYZ loading (`VistaMultimodalDataset(..., include_xyz=True)`) via checksum-verified Bronze recovery (`on_demand` or `hydrate_mode="category"`) under existing locks and `LocalCacheBudgetManager` budgets.
- **Rationale:** Preserves bounded SSD usage and fast RGB/depth baseline iteration (`include_xyz=False` extracts zero `.tiff` files) while enabling future 3D/point-cloud CV architectures to consume validated `float32 (H, W, 3)` organized XYZ geometry with full provenance.

## ADR-012: Snapshot-Scoped Historical Analytics (Domain A vs Domain B Separation)
- **Decision:** Explicitly separate **Domain A (Immutable Dataset Analytics)** from **Domain B (Mutable Operational Telemetry)**, isolate historical rebuilds in `data/warehouse/snapshots/<snapshot_id>/vista_analytics.duckdb`, filter report queries by the selected snapshot's manifest metadata rather than live `cfg`, and emit `analytical_run_manifest.json` with deterministic `dataset_metrics_sha256` and analytical code revisions (`dbt`, SQL, report generator).
- **Rationale:** Guarantees historical reports for Snapshot A remain reproducible even after newer snapshots and config/telemetry updates are published, while transparently attributing operational telemetry changes to their recorded `telemetry_cutoff_utc`.
