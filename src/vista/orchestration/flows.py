"""Prefect-orchestrated dependent Data Engineering workflows for VISTA.

Supported Execution Model (Model A):
    Local ephemeral Prefect 3 execution with PostgreSQL (`vista-postgres`) as the
    authoritative persistent operational state store. No permanent Prefect server
    daemon is required.

Pipeline DAG:
    discover -> ingest -> validate -> transform -> quality_metrics
             -> publish_gold -> mlflow_log -> analytics -> (optional cleanup_cache)

Key failure & observability guarantees:
- Every stage is recorded in PostgreSQL `stage_runs` with attempt_number, is_retry,
  duration, items_processed, items_failed, and structured observability logs.
- `publish_gold` commits the immutable Gold snapshot independently from `mlflow_log`
  and `analytics`, so an MLflow or analytics failure NEVER leaves an ambiguous Gold
  snapshot status, and a failed `analytics` step still marks the overall pipeline
  run `FAILED` (never falsely `SUCCEEDED`).
"""

from __future__ import annotations

import time
import uuid
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from prefect import flow, task
from prefect.cache_policies import NO_CACHE

from vista.analytics.duckdb_runner import execute_analytical_sql_suite, run_dbt_build
from vista.analytics.gold_publisher import (
    GoldSnapshotPublishResult,
    export_operational_telemetry,
    publish_gold_datasets,
)
from vista.analytics.mlflow_hook import log_gold_snapshot_to_mlflow
from vista.analytics.reports import generate_eda_figures_and_reports
from vista.analytics.visual_diagnostics import generate_foreground_visual_diagnostics
from vista.config import VistaConfig
from vista.ingestion.catalog import get_category_spec, probe_category_source
from vista.ingestion.ingestor import ingest_category_to_bronze
from vista.logging import get_logger
from vista.metadata.database import DatabaseSessionManager, create_db_engine, init_db
from vista.metadata.repository import MetadataRepository
from vista.preprocessing.processor import transform_category_to_silver
from vista.quality.extractor import extract_category_quality
from vista.storage import (
    LocalCacheBudgetManager,
    StorageBackend,
    StorageError,
    build_storage_backend,
    cleanup_verified_category_cache,
)
from vista.storage.base import interprocess_file_lock, md5_file, sha256_file
from vista.storage.paths import bronze_archive_path
from vista.validation.validator import validate_category

log = get_logger(__name__)


def _classify_failure_category(exc: Exception) -> str:
    if isinstance(exc, StorageError):
        return exc.category.value
    return type(exc).__name__


def _cache_budget(cfg: VistaConfig) -> LocalCacheBudgetManager:
    return LocalCacheBudgetManager(
        state_dir=cfg.storage.local_cache_dir,
        managed_roots=(cfg.storage.local_cache_dir, cfg.local_bronze_dir, cfg.local_silver_dir),
        max_cache_bytes=int(cfg.max_local_cache_gb * (1024**3)),
        min_free_disk_bytes=int(cfg.min_free_disk_gb * (1024**3)),
    )


def _current_cache_bytes(cfg: VistaConfig) -> int:
    return _cache_budget(cfg).current_cache_bytes()


def _execute_stage(
    cfg: VistaConfig,
    db: DatabaseSessionManager,
    run_id: str,
    stage_name: str,
    category: str | None,
    fn,
) -> Any:
    t0 = time.perf_counter()
    with db.session() as sess:
        stage = MetadataRepository(sess).start_stage_run(run_id, stage_name, category)
        stage_id = stage.stage_run_id
        attempt_number = stage.attempt_number

    try:
        result, items_ok, items_failed, checkpoint = fn(stage_id)
        dur = round(time.perf_counter() - t0, 4)
        with db.session() as sess:
            MetadataRepository(sess).finish_stage_run(
                stage_id,
                "SUCCEEDED",
                items_processed=items_ok,
                items_failed=items_failed,
                checkpoint=checkpoint,
            )
        bytes_transferred = 0
        snapshot_id = None
        dq_summary = None
        if isinstance(checkpoint, dict):
            bytes_transferred = int(checkpoint.get("bytes_transferred", 0) or 0)
            snapshot_id = checkpoint.get("snapshot_id")
            if "passed" in checkpoint and "failed" in checkpoint:
                dq_summary = {
                    "passed": checkpoint.get("passed"),
                    "warned": checkpoint.get("warned"),
                    "quarantined": checkpoint.get("quarantined"),
                    "failed": checkpoint.get("failed"),
                }
        log.info(
            "stage_completed",
            run_id=run_id,
            stage_name=stage_name,
            category=category,
            attempt_number=attempt_number,
            retry_count=max(0, attempt_number - 1),
            duration_seconds=dur,
            items_processed=items_ok,
            items_failed=items_failed,
            bytes_transferred=bytes_transferred,
            cache_bytes_used=_current_cache_bytes(cfg),
            snapshot_id=snapshot_id,
            data_quality_summary=dq_summary,
            failure_category=None,
        )
        return result
    except Exception as exc:
        dur = round(time.perf_counter() - t0, 4)
        fail_cat = _classify_failure_category(exc)
        with db.session() as sess:
            MetadataRepository(sess).finish_stage_run(
                stage_id,
                "FAILED",
                items_failed=1,
                error_message=f"[{fail_cat}] {exc}",
            )
        log.error(
            "stage_failed",
            run_id=run_id,
            stage_name=stage_name,
            category=category,
            attempt_number=attempt_number,
            retry_count=max(0, attempt_number - 1),
            duration_seconds=dur,
            failure_category=fail_cat,
            cache_bytes_used=_current_cache_bytes(cfg),
            error=str(exc),
        )
        raise


@task(name="vista-discover", retries=2, retry_delay_seconds=[5, 15], timeout_seconds=120, cache_policy=NO_CACHE)
def discover_task(
    cfg: VistaConfig,
    storage: StorageBackend,
    db: DatabaseSessionManager,
    category: str,
    run_id: str,
    local_archive_override: Path | None = None,
) -> dict[str, Any]:
    def _run(_stage_id: int):
        ws_info = storage.check_workspace()
        spec = get_category_spec(cfg, category)
        if local_archive_override is not None:
            info = {
                "category": spec.name,
                "mode": "local_archive_override",
                "archive_path": str(local_archive_override),
                "workspace": ws_info,
            }
            return info, 1, 0, info
        probe = probe_category_source(spec)
        if not probe.reachable:
            raise RuntimeError(
                f"Source check failed for {category}: HTTP {probe.status_code} ({probe.error})"
            )
        info = {
            "category": spec.name,
            "source_url": spec.url,
            "content_length": probe.content_length,
            "accept_ranges": probe.accept_ranges,
            "workspace": ws_info,
        }
        return info, 1, 0, info

    return _execute_stage(cfg, db, run_id, "discover", category, _run)


@task(name="vista-ingest-bronze", retries=2, retry_delay_seconds=[10, 30], timeout_seconds=3600, cache_policy=NO_CACHE)
def ingest_task(
    cfg: VistaConfig,
    storage: StorageBackend,
    db: DatabaseSessionManager,
    category: str,
    run_id: str,
    local_archive_override: Path | None = None,
    upload_to_remote: bool = True,
    stream_root: str | None = None,
) -> dict[str, Any]:
    def _run(_stage_id: int):
        summary = ingest_category_to_bronze(
            cfg=cfg,
            storage=storage,
            db=db,
            category=category,
            run_id=run_id,
            local_archive_override=local_archive_override,
            upload_archive_to_remote=upload_to_remote,
            stream_root=Path(stream_root) if stream_root else None,
        )
        d = asdict(summary)
        d["extracted_dir"] = str(summary.extracted_dir)
        if summary.stream_archive is not None:
            d["stream_archive"] = str(summary.stream_archive)
        return d, summary.samples_discovered, 0, {
            "archive_sha256": summary.archive_sha256,
            "samples_discovered": summary.samples_discovered,
            "bytes_transferred": summary.archive_size_bytes,
        }

    return _execute_stage(cfg, db, run_id, "ingest", category, _run)


@task(name="vista-validate-multimodal", retries=1, retry_delay_seconds=5, timeout_seconds=1800, cache_policy=NO_CACHE)
def validate_task(
    cfg: VistaConfig,
    storage: StorageBackend,
    db: DatabaseSessionManager,
    category: str,
    category_root: str,
    run_id: str,
    stream_archive: str | None = None,
) -> dict[str, Any]:
    def _run(_stage_id: int):
        summary = validate_category(
            cfg=cfg,
            storage=storage,
            db=db,
            category=category,
            category_root=Path(category_root),
            run_id=run_id,
            stream_archive=Path(stream_archive) if stream_archive else None,
            budget=_cache_budget(cfg) if stream_archive else None,
        )
        d = asdict(summary)
        return d, summary.total_samples, summary.failed + summary.quarantined, d

    return _execute_stage(cfg, db, run_id, "validate", category, _run)


@task(name="vista-transform-silver", retries=1, retry_delay_seconds=10, timeout_seconds=3600, cache_policy=NO_CACHE)
def transform_task(
    cfg: VistaConfig,
    storage: StorageBackend,
    db: DatabaseSessionManager,
    category: str,
    category_root: str,
    run_id: str,
    upload_to_remote: bool = True,
    stream_archive: str | None = None,
) -> dict[str, Any]:
    def _run(_stage_id: int):
        summary = transform_category_to_silver(
            cfg=cfg,
            storage=storage,
            db=db,
            category=category,
            category_root=Path(category_root),
            run_id=run_id,
            upload_to_remote=upload_to_remote,
            stream_archive=Path(stream_archive) if stream_archive else None,
            budget=_cache_budget(cfg) if stream_archive else None,
        )
        d = asdict(summary)
        processed = summary.samples_transformed + summary.samples_resumed_skipped
        return d, processed, summary.samples_excluded_quarantine, d

    return _execute_stage(cfg, db, run_id, "transform", category, _run)


@task(name="vista-quality-metrics", retries=1, retry_delay_seconds=5, timeout_seconds=1800, cache_policy=NO_CACHE)
def quality_metrics_task(
    cfg: VistaConfig,
    db: DatabaseSessionManager,
    category: str,
    category_root: str,
    run_id: str,
    stream_archive: str | None = None,
) -> dict[str, Any]:
    def _run(_stage_id: int):
        summary = extract_category_quality(
            cfg=cfg,
            db=db,
            category=category,
            category_root=Path(category_root),
            run_id=run_id,
            stream_archive=Path(stream_archive) if stream_archive else None,
            budget=_cache_budget(cfg) if stream_archive else None,
        )
        d = asdict(summary)
        return d, summary.samples_scored, summary.samples_skipped, d

    return _execute_stage(cfg, db, run_id, "quality_metrics", category, _run)


@task(name="vista-foreground-diagnostics", retries=0, timeout_seconds=900, cache_policy=NO_CACHE)
def foreground_diagnostics_task(
    cfg: VistaConfig, db: DatabaseSessionManager, category: str, category_root: str,
    stream_archive: str, run_id: str,
) -> dict[str, Any]:
    def _run(_stage_id: int):
        output = (
            cfg.storage.local_data_dir / "warehouse" / "foreground"
            / cfg.dataset_version / cfg.quality.config_hash / run_id / f"{category}.png"
        )
        report = generate_foreground_visual_diagnostics(
            cfg=cfg, db=db, category=category, category_root=Path(category_root),
            output_path=output, stream_archive=Path(stream_archive), budget=_cache_budget(cfg),
        )
        return report, len(report["cases"]), 0, {"figure": str(output) if report["figure"] else None}

    return _execute_stage(cfg, db, run_id, "foreground_diagnostics", category, _run)


@task(name="vista-publish-gold", retries=2, retry_delay_seconds=[5, 15], timeout_seconds=900, cache_policy=NO_CACHE)
def publish_gold_task(
    cfg: VistaConfig,
    storage: StorageBackend,
    db: DatabaseSessionManager,
    category: str,
    run_id: str,
    upload_to_remote: bool = True,
) -> tuple[dict[str, Any], GoldSnapshotPublishResult]:
    def _run(stage_id: int):
        snapshot = publish_gold_datasets(
            cfg=cfg,
            storage=storage,
            db=db,
            run_id=run_id,
            upload_to_remote=upload_to_remote,
            exclude_in_flight_stage_run_id=stage_id,
        )
        total_bytes = sum(t.size_bytes for t in snapshot.tables)
        summary = {
            "snapshot_id": snapshot.snapshot_id,
            "status": snapshot.status,
            "reused_existing": snapshot.reused_existing,
            "manifest_sha256": snapshot.manifest_sha256,
            "manifest_remote_uri": snapshot.manifest_remote_uri,
            "local_snapshot_dir": str(snapshot.local_snapshot_dir),
            "train_manifest_hashes": snapshot.train_manifest_hashes,
            "tables": {e.table_name: e.row_count for e in snapshot.tables},
            "bytes_transferred": total_bytes,
        }
        return (summary, snapshot), len(snapshot.tables), 0, summary

    return _execute_stage(cfg, db, run_id, "publish_gold", category, _run)


@task(name="vista-mlflow-log", retries=0, timeout_seconds=60, cache_policy=NO_CACHE)
def mlflow_log_task(
    cfg: VistaConfig,
    db: DatabaseSessionManager,
    category: str,
    run_id: str,
    snapshot: GoldSnapshotPublishResult,
) -> dict[str, Any]:
    def _run(_stage_id: int):
        mlflow_run_id = log_gold_snapshot_to_mlflow(
            cfg=cfg,
            run_id=run_id,
            category=category,
            snapshot=snapshot,
        )
        summary = {
            "snapshot_id": snapshot.snapshot_id,
            "mlflow_mode": cfg.mlflow_mode,
            "mlflow_failure_policy": cfg.mlflow_failure_policy,
            "mlflow_run_id": mlflow_run_id,
            "logged": mlflow_run_id is not None,
        }
        return summary, (1 if mlflow_run_id else 0), 0, summary

    return _execute_stage(cfg, db, run_id, "mlflow_log", category, _run)


@task(name="vista-analytics-dbt-eda", retries=1, retry_delay_seconds=5, timeout_seconds=900, cache_policy=NO_CACHE)
def analytics_task(
    cfg: VistaConfig,
    db: DatabaseSessionManager,
    category: str,
    run_id: str,
    snapshot_dir: str | None = None,
    category_root: str | None = None,
) -> dict[str, Any]:
    def _run(_stage_id: int):
        vis_res = None
        if category_root and Path(category_root).is_dir():
            vis_res = generate_foreground_visual_diagnostics(
                cfg=cfg,
                db=db,
                category=category,
                category_root=Path(category_root),
            )
        tel = export_operational_telemetry(cfg=cfg, db=db)
        snap_path = Path(snapshot_dir) if snapshot_dir else None
        dbt_res = run_dbt_build(
            cfg,
            snapshot_dir=snap_path,
            telemetry_dir=Path(tel["telemetry_dir"]),
        )
        sql_res = execute_analytical_sql_suite(cfg, db_path=Path(dbt_res["duckdb_path"]))
        rep_res = generate_eda_figures_and_reports(
            cfg,
            sql_res,
            snapshot_id=dbt_res["snapshot_id"],
            snapshot_dir=Path(dbt_res["snapshot_dir"]),
            manifest_sha256=dbt_res["manifest_sha256"],
            telemetry_meta=tel,
            db_path=Path(dbt_res["duckdb_path"]),
        )
        summary = {
            "snapshot_id": dbt_res["snapshot_id"],
            "manifest_sha256": dbt_res["manifest_sha256"],
            "telemetry_cutoff_utc": tel["telemetry_cutoff_utc"],
            "telemetry_consistency_issues": tel["consistency_issues"],
            "dbt_duckdb": dbt_res["duckdb_path"],
            "sql_queries_executed": len(sql_res),
            "visual_diagnostics": vis_res["figure"] if vis_res else None,
            "reports": rep_res,
        }
        return summary, len(sql_res), 0, summary

    return _execute_stage(cfg, db, run_id, "analytics", category, _run)


@flow(name="vista-category-pipeline", log_prints=False)
def run_category_pipeline(
    category: str,
    *,
    cfg: VistaConfig | None = None,
    storage: StorageBackend | None = None,
    db: DatabaseSessionManager | None = None,
    local_archive_override: Path | None = None,
    upload_to_remote: bool = True,
    run_analytics: bool = True,
    cleanup_cache_after_commit: bool = False,
    bounded: bool = False,
    defer_gold: bool = False,
) -> dict[str, Any]:
    """Execute the full dependent Medallion & analytics pipeline for one MVTec 3D-AD category."""
    cfg = cfg or VistaConfig.load()
    get_category_spec(cfg, category)
    if bounded and not upload_to_remote:
        raise ValueError("Bounded processing requires durable Bronze and Silver publication")
    if defer_gold and run_analytics:
        raise ValueError("Analytics requires a committed snapshot")
    if defer_gold and cleanup_cache_after_commit and not bounded:
        raise ValueError("Pre-Gold cleanup is available for bounded staging only")
    storage = storage or build_storage_backend(cfg.storage)
    if db is None:
        engine = create_db_engine(cfg.database)
        init_db(engine)
        db = DatabaseSessionManager(engine)

    run_id = str(uuid.uuid4())
    with db.session() as sess:
        MetadataRepository(sess).start_pipeline_run(
            flow_name="vista-category-pipeline",
            category_name=category,
            dataset_version=cfg.dataset_version,
            preprocessing_version=cfg.preprocessing.version,
            config={
                "category": category,
                "preprocessing": cfg.preprocessing.canonical_dict(),
                "config_hash": cfg.preprocessing.config_hash,
                "upload_to_remote": upload_to_remote,
                "bounded": bounded,
                "defer_gold": defer_gold,
                "mlflow_mode": cfg.mlflow_mode,
            },
            run_id=run_id,
        )

    with ExitStack() as resources:
        try:
            stream_root = None
            if bounded:
                cfg.storage.local_cache_dir.mkdir(parents=True, exist_ok=True)
                resources.enter_context(interprocess_file_lock(cfg.storage.local_cache_dir / ".category-processing.lock"))
                stream_root = resources.enter_context(TemporaryDirectory(
                    prefix=f"vista-{category}-", dir=cfg.storage.local_cache_dir,
                ))
            disc = discover_task(
                cfg, storage, db, category, run_id, local_archive_override=local_archive_override
            )
            ing = ingest_task(
                cfg,
                storage,
                db,
                category,
                run_id,
                local_archive_override=local_archive_override,
                upload_to_remote=upload_to_remote,
                stream_root=stream_root,
            )
            cat_root = ing["extracted_dir"]
            archive = ing.get("stream_archive")
            val = validate_task(cfg, storage, db, category, cat_root, run_id, stream_archive=archive)
            tr = transform_task(
                cfg, storage, db, category, cat_root, run_id, upload_to_remote=upload_to_remote,
                stream_archive=archive,
            )
            qm = quality_metrics_task(cfg, db, category, cat_root, run_id, stream_archive=archive)
            diagnostics = (
                foreground_diagnostics_task(cfg, db, category, cat_root, archive, run_id) if archive else None
            )
            gold = mlflow_res = None
            if not defer_gold:
                gold, snapshot_obj = publish_gold_task(
                    cfg, storage, db, category, run_id, upload_to_remote=upload_to_remote
                )
                mlflow_res = mlflow_log_task(cfg, db, category, run_id, snapshot_obj)
                gold["mlflow_run_id"] = mlflow_res.get("mlflow_run_id")

            ana = (
                analytics_task(
                    cfg,
                    db,
                    category,
                    run_id,
                    snapshot_dir=gold["local_snapshot_dir"],
                    category_root=cat_root if not bounded else None,
                )
                if run_analytics and gold is not None
                else None
            )

            cleanup_res = None
            if cleanup_cache_after_commit and bounded and archive and local_archive_override is None:
                cache_path = Path(archive)
                spec = get_category_spec(cfg, category)
                rel = bronze_archive_path(category, spec.archive_filename, dataset_version=cfg.dataset_version)
                remote = storage.stat(rel)
                if (
                    remote is None
                    or remote.is_dir
                    or remote.size_bytes != ing["archive_size_bytes"]
                    or remote.md5 is None
                    or remote.md5 != md5_file(cache_path)
                    or ing["archive_sha256"] != sha256_file(cache_path)
                ):
                    raise RuntimeError(f"Refusing cache removal without a verified Bronze copy: {category}")
                cache_path.unlink()
                cleanup_res = {"archive_removed_bytes": remote.size_bytes}
            elif cleanup_cache_after_commit and not defer_gold and upload_to_remote:
                cleanup_summary = cleanup_verified_category_cache(
                    cfg=cfg,
                    storage=storage,
                    db=db,
                    category=category,
                    dry_run=False,
                )
                cleanup_res = asdict(cleanup_summary)

            with db.session() as sess:
                MetadataRepository(sess).finish_pipeline_run(run_id, "SUCCEEDED")

            return {
                "run_id": run_id,
                "status": "SUCCEEDED",
                "discover": disc,
                "ingest": ing,
                "validate": val,
                "transform": tr,
                "quality_metrics": qm,
                "foreground_diagnostics": diagnostics,
                "publish_gold": gold,
                "mlflow_log": mlflow_res,
                "analytics": ana,
                "cache_cleanup": cleanup_res,
            }
        except Exception as exc:
            with db.session() as sess:
                MetadataRepository(sess).finish_pipeline_run(
                    run_id, "FAILED", error_message=f"[{_classify_failure_category(exc)}] {exc}",
                )
            raise
