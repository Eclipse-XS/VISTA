"""Immutable, content-addressed Gold dataset snapshot publisher (staged -> committed).

Guarantees:
1. Content-addressed snapshot IDs:
   `snap_{dataset_version}_{preprocessing_version}_{config_hash[:8]}_{data_digest[:12]}`
   computed strictly from deterministic dataset content (categories, samples,
   validation, raw quality, train-only normalization, ML normalized features,
   Silver artifacts, and lineage).
2. Idempotency: re-running on unchanged data + config resolves to the exact same
   committed `snapshot_id`, verifies integrity, and never overwrites it.
3. Immutability: previously committed snapshots under `gold/mvtec_3d_ad/snapshots/<id>/`
   are never overwritten (`SnapshotImmutabilityError` on conflict).
4. Atomic staged-to-committed publication:
   - Writes locally into `_staging/<snapshot_id>_<run_id>/`.
   - Validates every Parquet schema & row count via `vista.contracts.schemas`.
   - Uploads Parquet files + `schemas.json` to remote snapshot directory FIRST.
   - Uploads `manifest.json` (`status="COMMITTED"`) LAST as the atomic commit marker.
   - Atomically promotes local directory and commits `gold_snapshots` in PostgreSQL.
   - Interrupted publication leaves NO committed `manifest.json` and cannot expose
     an incomplete snapshot as committed.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy import select

from vista.config import (
    VistaConfig,
    dependency_environment_fingerprint,
    source_dataset_fingerprint,
)
from vista.contracts.schemas import (
    CONTRACT_VERSION,
    GOLD_SCHEMAS,
    GOLD_SCHEMAS_BY_VERSION,
    validate_parquet_file_contract,
    verify_snapshot_directory,
)
from vista.ingestion.catalog import OFFICIAL_CATEGORIES
from vista.logging import get_logger
from vista.metadata.database import DatabaseSessionManager, acquire_postgres_transaction_lock
from vista.metadata.models import (
    ArtifactLineage,
    BronzeArchive,
    Category,
    FileManifest,
    MLNormalizedFeature,
    NormalizationArtifact,
    PipelineRun,
    QualityMetric,
    Sample,
    SilverArtifact,
    StageRun,
    ValidationResult,
)
from vista.metadata.repository import (
    MetadataRepository,
    SnapshotImmutabilityError,
    SnapshotIntegrityError,
)
from vista.quality.foreground import FG_METHOD_VERSION
from vista.quality.normalization import NORM_VERSION, compute_train_manifest_hash
from vista.storage.base import (
    RemoteObjectInfo,
    StorageBackend,
    atomic_temp_path,
    interprocess_file_lock,
    sha256_file,
)
from vista.storage.paths import (
    bronze_archive_path,
    gold_latest_pointer_path,
    gold_snapshot_file_path,
    gold_snapshot_prefix,
    silver_category_prefix,
)
from vista.validation.rules import is_ml_eligible_validation, quality_supports_ml
from vista.validation.validator import VALIDATION_VERSION

log = get_logger(__name__)

# Tables whose deterministic content defines the immutable snapshot_id
_CONTENT_DIGEST_TABLES: tuple[str, ...] = (
    "categories",
    "samples",
    "validation_results",
    "quality_metrics",
    "normalization_artifacts",
    "ml_normalized_features",
    "silver_artifacts",
    "artifact_lineage",
    "training_ready_samples",
    "evaluation_samples",
)

# Ephemeral metadata columns excluded when computing the deterministic data content digest
_EPHEMERAL_DIGEST_COLS: frozenset[str] = frozenset(
    {
        "run_id",
        "created_at",
        "discovered_at",
        "validated_at",
        "computed_at",
        "fitted_at",
        "exported_at",
    }
)


@dataclass(frozen=True)
class GoldTableExportResult:
    table_name: str
    row_count: int
    local_path: Path
    remote_uri: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class GoldSnapshotPublishResult:
    snapshot_id: str
    status: str
    reused_existing: bool
    data_content_digest: str
    local_snapshot_dir: Path
    remote_prefix_uri: str
    manifest_remote_uri: str
    manifest_sha256: str
    telemetry_cutoff_utc: str
    train_manifest_hashes: dict[str, str]
    tables: list[GoldTableExportResult]


@dataclass(frozen=True)
class GoldSnapshotReconciliationResult:
    snapshot_id: str
    action: str
    status: str
    local_snapshot_dir: Path
    remote_prefix_uri: str
    manifest_remote_uri: str
    manifest_sha256: str | None
    data_content_digest: str | None
    local_reconstructed: bool
    db_reconciled: bool
    latest_pointer_updated: bool
    verified_tables: int


def _parse_iso_dt(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _snapshot_lock_path(gold_root: Path, snapshot_id: str) -> Path:
    digest = hashlib.sha256(snapshot_id.encode("utf-8")).hexdigest()[:24]
    return gold_root / ".locks" / f"publish_{digest}.lock"


def _latest_pointer_lock_path(gold_root: Path) -> Path:
    return gold_root / ".locks" / "latest_pointer.lock"


def _atomic_promote_directory(source_dir: Path, target_dir: Path) -> None:
    """Promote a verified staging directory into `target_dir` without leaving partial state.

    Never overwrites a valid committed directory unless replacing an incomplete/damaged copy.
    """
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    if not target_dir.exists():
        source_dir.replace(target_dir)
        return

    backup_dir = target_dir.parent / f".{target_dir.name}.replacing.{int(time.time() * 1000)}"
    if backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)
    target_dir.replace(backup_dir)
    try:
        source_dir.replace(target_dir)
    except Exception:
        if not target_dir.exists() and backup_dir.exists():
            backup_dir.replace(target_dir)
        raise
    else:
        shutil.rmtree(backup_dir, ignore_errors=True)


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt is not None else None


def _row_to_dict(obj: Any, schema: pa.Schema) -> dict[str, Any]:
    d: dict[str, Any] = {}
    for field in schema:
        val = getattr(obj, field.name, None)
        if isinstance(val, datetime):
            val = _iso(val)
        d[field.name] = val
    return d


def _git_code_provenance(project_root: Path) -> str:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(project_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(project_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return f"git:{sha}{'-dirty' if dirty else ''}"
    except Exception:  # noqa: BLE001
        return "code:unknown"


def _write_parquet_table(rows: list[dict[str, Any]], schema: pa.Schema, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        cols = {field.name: [r.get(field.name) for r in rows] for field in schema}
    else:
        cols = {field.name: [] for field in schema}
    table = pa.Table.from_pydict(cols, schema=schema)
    tmp = atomic_temp_path(path)
    try:
        pq.write_table(table, tmp, compression="snappy")
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return validate_parquet_file_contract(path, path.stem)


def _compute_canonical_data_digest(
    table_rows: dict[str, list[dict[str, Any]]],
    *,
    dataset_version: str,
    preprocessing_version: str,
    config_hash: str,
    validation_rules_version: str = VALIDATION_VERSION,
    validation_config_hash: str = "",
    quality_extractor_version: str = "qual_v1",
    quality_config_hash: str = "",
    fg_method_version: str = FG_METHOD_VERSION,
    normalization_version: str = NORM_VERSION,
    source_fingerprint: str = "",
) -> str:
    """Compute a deterministic SHA-256 over dataset content (invariant to run_id & timestamps)."""
    h = hashlib.sha256()
    header = json.dumps(
        {
            "dataset_version": dataset_version,
            "source_dataset_fingerprint": source_fingerprint,
            "validation_rules_version": validation_rules_version,
            "validation_config_hash": validation_config_hash,
            "preprocessing_version": preprocessing_version,
            "config_hash": config_hash,
            "quality_extractor_version": quality_extractor_version,
            "quality_config_hash": quality_config_hash,
            "foreground_strategy_version": fg_method_version,
            "normalization_version": normalization_version,
            "contract_version": CONTRACT_VERSION,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    h.update(header)

    for tbl in _CONTENT_DIGEST_TABLES:
        rows = table_rows.get(tbl, [])
        h.update(f"\nTABLE:{tbl}:{len(rows)}\n".encode("utf-8"))
        # Canonicalize each row excluding ephemeral timestamps/run_id and sort deterministically
        canonical_lines: list[str] = []
        for r in rows:
            cleaned = {k: v for k, v in r.items() if k not in _EPHEMERAL_DIGEST_COLS}
            canonical_lines.append(json.dumps(cleaned, sort_keys=True, separators=(",", ":")))
        canonical_lines.sort()
        for line in canonical_lines:
            h.update(line.encode("utf-8"))
            h.update(b"\n")
    return h.hexdigest()


def resolve_latest_snapshot_dir(cfg: VistaConfig) -> Path:
    """Return the local directory of the latest committed Gold snapshot."""
    ptr = cfg.local_gold_dir / "mvtec_3d_ad" / "LATEST_SNAPSHOT.json"
    if not ptr.is_file():
        raise FileNotFoundError(
            f"No committed Gold snapshot pointer found at {ptr}. Run publish-gold first."
        )
    data = json.loads(ptr.read_text(encoding="utf-8"))
    snap_id = str(data["snapshot_id"])
    snap_dir = cfg.local_gold_dir / "mvtec_3d_ad" / "snapshots" / snap_id
    if not snap_dir.is_dir():
        raise FileNotFoundError(f"Latest snapshot directory missing: {snap_dir}")
    return snap_dir


def resolve_snapshot_dir(cfg: VistaConfig, *, snapshot_id: str | None = None) -> Path:
    """Resolve an explicit Gold snapshot directory (fail closed; never silently fall back to latest).

    When `snapshot_id` is None, preserves the convenient latest-snapshot workflow via
    `resolve_latest_snapshot_dir(cfg)`.
    """
    if snapshot_id is None:
        return resolve_latest_snapshot_dir(cfg)
    sid = snapshot_id.strip()
    if not sid or "/" in sid or "\\" in sid or sid in (".", ".."):
        raise ValueError(f"Invalid explicit snapshot_id {snapshot_id!r}")
    snap_dir = cfg.local_gold_dir / "mvtec_3d_ad" / "snapshots" / sid
    if not snap_dir.is_dir():
        raise FileNotFoundError(
            f"Requested Gold snapshot {sid!r} does not exist locally at {snap_dir} "
            "(refusing to fall back to LATEST_SNAPSHOT.json)."
        )
    ver = verify_snapshot_directory(snap_dir)
    if ver.snapshot_id != sid:
        raise SnapshotIntegrityError(
            f"Snapshot directory {snap_dir} manifest snapshot_id={ver.snapshot_id!r} != requested {sid!r}"
        )
    return snap_dir


def export_operational_telemetry(
    *,
    cfg: VistaConfig,
    db: DatabaseSessionManager,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Export authoritative PostgreSQL operational telemetry tables for dbt/EDA reporting.

    Called AFTER `publish_gold` commits so `stage_runs.parquet` and `pipeline_runs.parquet`
    reconcile 100% with PostgreSQL including completed `publish_gold` runs.
    """
    target_dir = (out_dir or (cfg.local_warehouse_dir / "telemetry")).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    cutoff_utc = datetime.now(timezone.utc)

    with db.session() as sess:
        repo = MetadataRepository(sess)
        consistency_issues = repo.audit_telemetry_consistency()
        pr_rows = [
            _row_to_dict(r, GOLD_SCHEMAS["pipeline_runs"])
            for r in sess.execute(select(PipelineRun).order_by(PipelineRun.started_at)).scalars()
        ]
        sr_rows = [
            _row_to_dict(r, GOLD_SCHEMAS["stage_runs"])
            for r in sess.execute(select(StageRun).order_by(StageRun.stage_run_id)).scalars()
        ]

    pr_count = _write_parquet_table(
        pr_rows, GOLD_SCHEMAS["pipeline_runs"], target_dir / "pipeline_runs.parquet"
    )
    sr_count = _write_parquet_table(
        sr_rows, GOLD_SCHEMAS["stage_runs"], target_dir / "stage_runs.parquet"
    )
    meta = {
        "telemetry_cutoff_utc": cutoff_utc.isoformat(),
        "pipeline_runs_count": pr_count,
        "stage_runs_count": sr_count,
        "consistency_issues": consistency_issues,
    }
    (target_dir / "telemetry_meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
    )
    return {**meta, "telemetry_dir": str(target_dir)}


def _remote_snapshot_entries(storage: StorageBackend, snapshot_id: str) -> dict[str, RemoteObjectInfo]:
    """Resolve exact Gold names inside the snapshot folder in one provider listing."""
    folder = gold_snapshot_file_path(snapshot_id, "manifest.json").rsplit("/", 1)[0]
    result = {}
    for item in storage.list_entries(folder, max_depth=1):
        if item.is_dir:
            continue
        if item.path in result:
            raise SnapshotIntegrityError(f"Ambiguous remote Gold object name: {item.path!r}")
        result[item.path] = item
    return result


def _verify_remote_staged_artifacts(
    *, storage: StorageBackend, snapshot_id: str, staged_dir: Path
) -> None:
    """Fail closed unless all remote Gold data objects match their local staged bytes.

    The remote manifest is the COMMITTED marker.  A prior interrupted rclone
    upload may leave already-existing remote objects that --ignore-existing
    will skip on retry; never publish a manifest over unverified remote data.
    """
    files = {
        gold_snapshot_file_path(snapshot_id, file.name): file
        for file in sorted(staged_dir.iterdir()) if file.is_file() and file.name != "manifest.json"
    }
    for attempt in range(3):
        remote = _remote_snapshot_entries(storage, snapshot_id)
        if files.keys() <= remote.keys():
            break
        if attempt < 2:
            time.sleep(attempt + 1)
    for remote_path, local_file in files.items():
        info = remote.get(remote_path)
        if info is None or not storage.matches_local_file(local_file, info, remote_path):
            raise SnapshotImmutabilityError(
                f"Remote precommit integrity failure for {remote_path!r}; "
                "refusing COMMITTED manifest publication"
            )


def _verify_remote_committed_snapshot(
    *,
    storage: StorageBackend,
    snapshot_id: str,
    staging_parent: Path,
    remote_entries: dict[str, RemoteObjectInfo],
    expected_data_digest: str | None = None,
    expected_manifest_sha256: str | None = None,
    expected_dataset_version: str | None = None,
    expected_preprocessing_version: str | None = None,
    expected_config_hash: str | None = None,
) -> tuple[dict[str, Any], str, dict[str, Any], Path]:
    """Independently download and cryptographically verify a remote COMMITTED snapshot.

    Downloads `manifest.json`, `schemas.json`, and every referenced Parquet artifact into
    a fresh directory under `staging_parent`, validating:
    - Manifest JSON syntax, `status == "COMMITTED"`, `snapshot_id`, contract version,
      configuration hashes, provenance fields, and `data_content_digest`.
    - `schemas.json` SHA-256 against `manifest["schemas_sha256"]`.
    - Every referenced Parquet file's remote existence, byte size, SHA-256 checksum,
      exact PyArrow schema contract, and row count.
    - Sample inventory consistency (`samples.parquet` row count == `manifest["sample_count"]`,
      categories match `manifest["categories"]`).

    Caller owns cleanup or atomic promotion of the returned `verified_dir`.
    """
    staging_parent.mkdir(parents=True, exist_ok=True)
    verified_dir = staging_parent / f".verify_{snapshot_id}_{int(time.time() * 1000)}_{id(storage) & 0xFFFF:x}"
    verified_dir.mkdir(parents=True, exist_ok=True)

    manifest_rel = gold_snapshot_file_path(snapshot_id, "manifest.json")
    try:
        manifest_info = remote_entries.get(manifest_rel)
        if manifest_info is None or manifest_info.is_dir or manifest_info.size_bytes <= 0:
            raise SnapshotIntegrityError(
                f"Remote committed manifest missing or invalid at {manifest_rel!r}"
            )
        manifest_local = verified_dir / "manifest.json"
        storage.download_file(manifest_rel, manifest_local, skip_if_exists=False)
        manifest_sha = sha256_file(manifest_local)

        if expected_manifest_sha256 is not None and manifest_sha != expected_manifest_sha256:
            raise SnapshotIntegrityError(
                f"Remote manifest SHA-256 mismatch for {snapshot_id!r}: "
                f"expected={expected_manifest_sha256}, remote={manifest_sha}"
            )

        try:
            manifest: dict[str, Any] = json.loads(manifest_local.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise SnapshotIntegrityError(
                f"Corrupted remote manifest JSON for {snapshot_id!r}: {exc}"
            ) from exc

        if not isinstance(manifest, dict):
            raise SnapshotIntegrityError(f"Remote manifest for {snapshot_id!r} is not a JSON object")
        if manifest.get("status") != "COMMITTED":
            raise SnapshotIntegrityError(
                f"Remote manifest for {snapshot_id!r} has status={manifest.get('status')!r}, not COMMITTED"
            )
        if str(manifest.get("snapshot_id") or "") != snapshot_id:
            raise SnapshotIntegrityError(
                f"Remote manifest snapshot_id mismatch: expected={snapshot_id!r}, got={manifest.get('snapshot_id')!r}"
            )

        contract_ver = str(manifest.get("contract_version") or "")
        if contract_ver not in GOLD_SCHEMAS_BY_VERSION:
            raise SnapshotIntegrityError(
                f"Remote manifest for {snapshot_id!r} references unsupported contract_version={contract_ver!r}"
            )

        remote_digest = str(manifest.get("data_content_digest") or "")
        if not remote_digest:
            raise SnapshotIntegrityError(f"Remote manifest for {snapshot_id!r} is missing data_content_digest")
        if expected_data_digest is not None and remote_digest != expected_data_digest:
            raise SnapshotImmutabilityError(
                f"Remote snapshot {snapshot_id!r} data_content_digest conflict: "
                f"expected={expected_data_digest}, remote={remote_digest}"
            )
        if expected_dataset_version is not None and str(manifest.get("dataset_version") or "") != expected_dataset_version:
            raise SnapshotImmutabilityError(
                f"Remote snapshot {snapshot_id!r} dataset_version conflict: "
                f"expected={expected_dataset_version!r}, remote={manifest.get('dataset_version')!r}"
            )
        if (
            expected_preprocessing_version is not None
            and str(manifest.get("preprocessing_version") or "") != expected_preprocessing_version
        ):
            raise SnapshotImmutabilityError(
                f"Remote snapshot {snapshot_id!r} preprocessing_version conflict: "
                f"expected={expected_preprocessing_version!r}, remote={manifest.get('preprocessing_version')!r}"
            )
        if (
            expected_config_hash is not None
            and str(manifest.get("preprocessing_config_hash") or "") != expected_config_hash
        ):
            raise SnapshotImmutabilityError(
                f"Remote snapshot {snapshot_id!r} preprocessing_config_hash conflict: "
                f"expected={expected_config_hash!r}, remote={manifest.get('preprocessing_config_hash')!r}"
            )

        # Download & verify schemas.json
        schemas_rel = gold_snapshot_file_path(snapshot_id, "schemas.json")
        schemas_info = remote_entries.get(schemas_rel)
        if schemas_info is None or schemas_info.is_dir or schemas_info.size_bytes <= 0:
            raise SnapshotIntegrityError(f"Remote schemas.json missing for {snapshot_id!r}")
        schemas_local = verified_dir / "schemas.json"
        storage.download_file(schemas_rel, schemas_local, skip_if_exists=False)
        expected_schemas_sha = manifest.get("schemas_sha256")
        if expected_schemas_sha and sha256_file(schemas_local) != expected_schemas_sha:
            raise SnapshotIntegrityError(f"Remote schemas.json SHA-256 mismatch for {snapshot_id!r}")
        try:
            schemas_doc: dict[str, Any] = json.loads(schemas_local.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise SnapshotIntegrityError(f"Corrupted remote schemas.json for {snapshot_id!r}: {exc}") from exc

        artifacts = manifest.get("artifacts") or {}
        expected_tables = set(GOLD_SCHEMAS_BY_VERSION[contract_ver].keys())
        if set(artifacts.keys()) != expected_tables:
            raise SnapshotIntegrityError(
                f"Remote manifest artifact table set mismatch for {snapshot_id!r}: "
                f"missing={sorted(expected_tables - set(artifacts.keys()))}, "
                f"extra={sorted(set(artifacts.keys()) - expected_tables)}"
            )

        # Download & verify every Parquet artifact referenced by the manifest
        for table_name, meta in sorted(artifacts.items()):
            art_rel = gold_snapshot_file_path(snapshot_id, f"{table_name}.parquet")
            art_info = remote_entries.get(art_rel)
            expected_sz = int(meta["size_bytes"])
            if art_info is None or art_info.is_dir or art_info.size_bytes != expected_sz:
                raise SnapshotIntegrityError(
                    f"Remote Gold artifact {art_rel!r} missing or size mismatch: "
                    f"expected={expected_sz}, remote={art_info}"
                )
            art_local = verified_dir / f"{table_name}.parquet"
            storage.download_file(art_rel, art_local, skip_if_exists=False)
            actual_sha = sha256_file(art_local)
            if actual_sha != str(meta["sha256"]):
                raise SnapshotIntegrityError(
                    f"Remote Gold artifact {art_rel!r} SHA-256 mismatch: "
                    f"manifest={meta['sha256']}, actual={actual_sha}"
                )
            actual_rows = validate_parquet_file_contract(
                art_local, table_name, contract_version=contract_ver
            )
            if actual_rows != int(meta["row_count"]):
                raise SnapshotIntegrityError(
                    f"Remote Gold artifact {art_rel!r} row count mismatch: "
                    f"manifest={meta['row_count']}, actual={actual_rows}"
                )

        # Verify sample inventory and category provenance consistency
        samples_tbl = pq.read_table(verified_dir / "samples.parquet", columns=["sample_pk", "category_name"])
        if "sample_count" in manifest and samples_tbl.num_rows != int(manifest["sample_count"]):
            raise SnapshotIntegrityError(
                f"Remote snapshot {snapshot_id!r} sample_count mismatch: "
                f"manifest={manifest['sample_count']}, samples.parquet={samples_tbl.num_rows}"
            )
        cats_tbl = pq.read_table(verified_dir / "categories.parquet", columns=["name"])
        actual_cats = sorted(set(cats_tbl.column("name").to_pylist()))
        manifest_cats = sorted(set(manifest.get("categories") or []))
        if manifest_cats != actual_cats:
            raise SnapshotIntegrityError(
                f"Remote snapshot {snapshot_id!r} categories inventory mismatch: "
                f"manifest={manifest_cats}, categories.parquet={actual_cats}"
            )

        # Final independent directory-level contract check
        verify_snapshot_directory(verified_dir)
        return manifest, manifest_sha, schemas_doc, verified_dir
    except Exception:
        shutil.rmtree(verified_dir, ignore_errors=True)
        raise


def _verify_remote_matches_local_committed(
    *,
    storage: StorageBackend,
    snapshot_id: str,
    local_snapshot_dir: Path,
    expected_manifest_sha256: str,
) -> None:
    """Verify remote committed manifest and all referenced Parquet artifacts match a verified local snapshot."""
    manifest_local = local_snapshot_dir / "manifest.json"
    manifest_rel = gold_snapshot_file_path(snapshot_id, "manifest.json")
    remote_entries = _remote_snapshot_entries(storage, snapshot_id)
    manifest_info = remote_entries.get(manifest_rel)
    if (
        manifest_info is None
        or manifest_info.is_dir
        or manifest_info.size_bytes != manifest_local.stat().st_size
    ):
        raise SnapshotIntegrityError(
            f"Committed snapshot {snapshot_id!r} remote manifest missing or size mismatch at {manifest_rel!r}"
        )
    if not storage.matches_local_file(manifest_local, manifest_info, manifest_rel):
        raise SnapshotIntegrityError(
            f"Committed snapshot {snapshot_id!r} remote manifest checksum mismatch at {manifest_rel!r}"
        )

    manifest = json.loads(manifest_local.read_text(encoding="utf-8"))
    names = ["schemas.json", *(f"{name}.parquet" for name in sorted(manifest["artifacts"]))]
    for name in names:
        art_rel = gold_snapshot_file_path(snapshot_id, name)
        art_info = remote_entries.get(art_rel)
        art_local = local_snapshot_dir / name
        if art_info is None or not storage.matches_local_file(art_local, art_info, art_rel):
            raise SnapshotIntegrityError(
                f"Committed snapshot {snapshot_id!r} remote artifact checksum mismatch at {art_rel!r}"
            )


def _reconcile_gold_snapshot_unlocked(
    *,
    cfg: VistaConfig,
    storage: StorageBackend,
    db: DatabaseSessionManager,
    snapshot_id: str,
    expected_data_digest: str | None = None,
    expected_manifest_sha256: str | None = None,
    update_latest_pointer: bool = False,
    upload_to_remote: bool = True,
    run_id: str | None = None,
) -> GoldSnapshotReconciliationResult:
    """Internal reconciliation implementation (caller MUST hold `_snapshot_lock_path`)."""
    gold_root = cfg.local_gold_dir / "mvtec_3d_ad"
    snapshots_root = gold_root / "snapshots"
    staging_root = gold_root / "_staging"
    snapshots_root.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=True, exist_ok=True)

    final_local_dir = snapshots_root / snapshot_id
    remote_prefix = gold_snapshot_prefix(snapshot_id)
    remote_prefix_uri = storage.full_uri(remote_prefix)
    manifest_remote_rel = gold_snapshot_file_path(snapshot_id, "manifest.json")
    manifest_remote_uri = storage.full_uri(manifest_remote_rel)

    with db.session() as sess:
        db_snap = MetadataRepository(sess).get_snapshot(snapshot_id)

    db_status = db_snap.status if db_snap is not None else None
    db_digest = db_snap.data_content_digest if db_snap is not None else None
    db_manifest_sha = db_snap.manifest_sha256 if db_snap is not None else None

    if expected_data_digest is not None and db_digest is not None and db_digest != expected_data_digest:
        raise SnapshotImmutabilityError(
            f"Snapshot {snapshot_id!r} PostgreSQL digest conflict: "
            f"db={db_digest}, expected={expected_data_digest}"
        )

    eff_expected_digest = expected_data_digest or db_digest
    eff_expected_manifest_sha = expected_manifest_sha256 or (
        db_manifest_sha if db_status in ("COMMITTED", "REMOTE_COMMITTED") else None
    )

    remote_entries = _remote_snapshot_entries(storage, snapshot_id) if upload_to_remote else {}
    remote_manifest_info = remote_entries.get(manifest_remote_rel)
    remote_has_manifest = remote_manifest_info is not None and not remote_manifest_info.is_dir

    # Case 1: Remote committed manifest exists -> verify fully and reconcile local + PostgreSQL
    if remote_has_manifest:
        manifest, remote_manifest_sha, schemas_doc, verified_dir = _verify_remote_committed_snapshot(
            storage=storage,
            snapshot_id=snapshot_id,
            staging_parent=staging_root,
            remote_entries=remote_entries,
            expected_data_digest=eff_expected_digest,
            expected_manifest_sha256=eff_expected_manifest_sha,
            expected_dataset_version=db_snap.dataset_version if db_snap is not None else None,
            expected_preprocessing_version=db_snap.preprocessing_version if db_snap is not None else None,
            expected_config_hash=db_snap.config_hash if db_snap is not None else None,
        )
        local_reconstructed = False
        try:
            local_valid = False
            if final_local_dir.is_dir() and (final_local_dir / "manifest.json").is_file():
                try:
                    local_ver = verify_snapshot_directory(final_local_dir)
                    if local_ver.manifest_sha256 == remote_manifest_sha:
                        local_valid = True
                    else:
                        raise SnapshotIntegrityError(
                            f"Local snapshot {snapshot_id!r} manifest SHA-256 mismatch vs remote: "
                            f"local={local_ver.manifest_sha256}, remote={remote_manifest_sha}"
                        )
                except SnapshotIntegrityError:
                    raise
                except Exception:
                    # Damaged or incomplete local copy -> safely reconstruct from verified remote
                    local_valid = False

            if not local_valid:
                _atomic_promote_directory(verified_dir, final_local_dir)
                local_reconstructed = True
            else:
                shutil.rmtree(verified_dir, ignore_errors=True)
        except Exception:
            shutil.rmtree(verified_dir, ignore_errors=True)
            raise

        # Reconcile PostgreSQL GoldSnapshot + GoldExport records transactionally (zero duplicates)
        tables_schemas = schemas_doc.get("tables") or {}
        artifacts = manifest.get("artifacts") or {}
        db_reconciled = db_status != "COMMITTED"
        with db.session() as sess:
            acquire_postgres_transaction_lock(sess, f"vista:gold:{snapshot_id}")
            repo = MetadataRepository(sess)
            prov = manifest.get("provenance") or {}
            repo.reconcile_commit_snapshot(
                snapshot_id=snapshot_id,
                dataset_version=str(manifest["dataset_version"]),
                preprocessing_version=str(manifest["preprocessing_version"]),
                config_hash=str(manifest["preprocessing_config_hash"]),
                data_content_digest=str(manifest["data_content_digest"]),
                categories_json=json.dumps(sorted(manifest.get("categories") or [])),
                sample_count=int(manifest.get("sample_count", 0)),
                train_manifest_hashes_json=json.dumps(
                    manifest.get("train_manifest_hashes") or {}, sort_keys=True
                ),
                source_archives_json=json.dumps(
                    manifest.get("source_archives") or [], sort_keys=True
                ),
                code_provenance=str(manifest.get("code_provenance") or "unknown"),
                local_snapshot_dir=str(final_local_dir),
                remote_prefix_uri=remote_prefix_uri,
                manifest_remote_uri=manifest_remote_uri,
                manifest_sha256=remote_manifest_sha,
                telemetry_cutoff_utc=_parse_iso_dt(manifest.get("telemetry_cutoff_utc")),
                run_id=run_id or manifest.get("run_id"),
                contract_version=str(manifest.get("contract_version") or ""),
                source_dataset_fingerprint=prov.get("source_dataset_fingerprint"),
                validation_rules_version=prov.get("validation_rules_version"),
                validation_config_hash=prov.get("validation_config_hash"),
                quality_extractor_version=prov.get("quality_extractor_version"),
                quality_config_hash=prov.get("quality_config_hash"),
                fg_method_version=prov.get("foreground_strategy_version"),
                normalization_version=prov.get("normalization_version"),
                dependency_env_fingerprint=prov.get("dependency_environment_fingerprint"),
                provenance_json=json.dumps(prov, sort_keys=True) if prov else None,
            )
            for table_name, meta in sorted(artifacts.items()):
                tbl_schema = tables_schemas.get(table_name)
                if tbl_schema is None:
                    schema_obj = GOLD_SCHEMAS_BY_VERSION[str(manifest["contract_version"])][table_name]
                    tbl_schema = [{"name": f.name, "type": str(f.type)} for f in schema_obj]
                repo.record_gold_export(
                    snapshot_id=snapshot_id,
                    dataset_version=str(manifest["dataset_version"]),
                    table_name=table_name,
                    row_count=int(meta["row_count"]),
                    schema_json=json.dumps(tbl_schema),
                    local_path=str(final_local_dir / f"{table_name}.parquet"),
                    remote_uri=str(meta["remote_uri"]),
                    sha256=str(meta["sha256"]),
                    size_bytes=int(meta["size_bytes"]),
                    run_id=run_id or manifest.get("run_id"),
                )

        latest_updated = False
        if update_latest_pointer:
            _write_latest_pointer(
                gold_root,
                storage,
                snapshot_id=snapshot_id,
                manifest_sha256=remote_manifest_sha,
                manifest_remote_uri=manifest_remote_uri,
                upload_to_remote=upload_to_remote,
            )
            latest_updated = True

        action = (
            "reconciled_from_remote"
            if db_reconciled
            else ("reconstructed_local" if local_reconstructed else "verified_consistent")
        )
        log.info(
            "gold_snapshot_reconciled",
            snapshot_id=snapshot_id,
            action=action,
            local_reconstructed=local_reconstructed,
            db_reconciled=db_reconciled,
            latest_pointer_updated=latest_updated,
        )
        return GoldSnapshotReconciliationResult(
            snapshot_id=snapshot_id,
            action=action,
            status="COMMITTED",
            local_snapshot_dir=final_local_dir,
            remote_prefix_uri=remote_prefix_uri,
            manifest_remote_uri=manifest_remote_uri,
            manifest_sha256=remote_manifest_sha,
            data_content_digest=str(manifest["data_content_digest"]),
            local_reconstructed=local_reconstructed,
            db_reconciled=db_reconciled,
            latest_pointer_updated=latest_updated,
            verified_tables=len(artifacts),
        )

    # Case 2: Remote manifest absent while PostgreSQL says COMMITTED or REMOTE_COMMITTED -> FAIL CLOSED (I4)
    if upload_to_remote and db_status in ("COMMITTED", "REMOTE_COMMITTED"):
        raise SnapshotIntegrityError(
            f"Discrepancy detected for snapshot {snapshot_id!r}: PostgreSQL status is "
            f"{db_status!r}, but remote committed manifest is missing at {manifest_remote_rel!r}"
        )

    # Case 2b: Local-only mode (upload_to_remote=False) with verified local manifest
    if not upload_to_remote and final_local_dir.is_dir() and (final_local_dir / "manifest.json").is_file():
        local_ver = verify_snapshot_directory(final_local_dir)
        manifest = json.loads((final_local_dir / "manifest.json").read_text(encoding="utf-8"))
        if eff_expected_digest is not None and manifest.get("data_content_digest") != eff_expected_digest:
            raise SnapshotImmutabilityError(
                f"Local snapshot {snapshot_id!r} data_content_digest conflict"
            )
        schemas_doc = json.loads((final_local_dir / "schemas.json").read_text(encoding="utf-8"))
        tables_schemas = schemas_doc.get("tables") or {}
        artifacts = manifest.get("artifacts") or {}
        db_reconciled = db_status != "COMMITTED"
        with db.session() as sess:
            acquire_postgres_transaction_lock(sess, f"vista:gold:{snapshot_id}")
            repo = MetadataRepository(sess)
            repo.reconcile_commit_snapshot(
                snapshot_id=snapshot_id,
                dataset_version=str(manifest["dataset_version"]),
                preprocessing_version=str(manifest["preprocessing_version"]),
                config_hash=str(manifest["preprocessing_config_hash"]),
                data_content_digest=str(manifest["data_content_digest"]),
                categories_json=json.dumps(sorted(manifest.get("categories") or [])),
                sample_count=int(manifest.get("sample_count", 0)),
                train_manifest_hashes_json=json.dumps(
                    manifest.get("train_manifest_hashes") or {}, sort_keys=True
                ),
                source_archives_json=json.dumps(
                    manifest.get("source_archives") or [], sort_keys=True
                ),
                code_provenance=str(manifest.get("code_provenance") or "unknown"),
                local_snapshot_dir=str(final_local_dir),
                remote_prefix_uri=remote_prefix_uri,
                manifest_remote_uri=manifest_remote_uri,
                manifest_sha256=local_ver.manifest_sha256,
                telemetry_cutoff_utc=_parse_iso_dt(manifest.get("telemetry_cutoff_utc")),
                run_id=run_id or manifest.get("run_id"),
            )
            for table_name, meta in sorted(artifacts.items()):
                tbl_schema = tables_schemas.get(table_name, [])
                repo.record_gold_export(
                    snapshot_id=snapshot_id,
                    dataset_version=str(manifest["dataset_version"]),
                    table_name=table_name,
                    row_count=int(meta["row_count"]),
                    schema_json=json.dumps(tbl_schema),
                    local_path=str(final_local_dir / f"{table_name}.parquet"),
                    remote_uri=str(meta["remote_uri"]),
                    sha256=str(meta["sha256"]),
                    size_bytes=int(meta["size_bytes"]),
                    run_id=run_id or manifest.get("run_id"),
                )
        latest_updated = False
        if update_latest_pointer:
            _write_latest_pointer(
                gold_root,
                storage,
                snapshot_id=snapshot_id,
                manifest_sha256=local_ver.manifest_sha256,
                manifest_remote_uri=manifest_remote_uri,
                upload_to_remote=False,
            )
            latest_updated = True
        return GoldSnapshotReconciliationResult(
            snapshot_id=snapshot_id,
            action="reconciled_local" if db_reconciled else "verified_consistent",
            status="COMMITTED",
            local_snapshot_dir=final_local_dir,
            remote_prefix_uri=remote_prefix_uri,
            manifest_remote_uri=manifest_remote_uri,
            manifest_sha256=local_ver.manifest_sha256,
            data_content_digest=str(manifest["data_content_digest"]),
            local_reconstructed=False,
            db_reconciled=db_reconciled,
            latest_pointer_updated=latest_updated,
            verified_tables=len(artifacts),
        )

    # Case 3: Neither remote nor local has a committed manifest -> clean up incomplete local state
    if final_local_dir.exists() and not (final_local_dir / "manifest.json").is_file():
        shutil.rmtree(final_local_dir, ignore_errors=True)
    for orphan in staging_root.glob(f"{snapshot_id}_*"):
        if orphan.is_dir():
            shutil.rmtree(orphan, ignore_errors=True)

    db_reconciled = False
    terminal_status = "ABSENT"
    if db_snap is not None:
        if db_snap.status in ("STAGED", "REMOTE_ARTIFACTS_VERIFIED"):
            with db.session() as sess:
                MetadataRepository(sess).fail_snapshot(snapshot_id)
            db_reconciled = True
        terminal_status = "FAILED"

    return GoldSnapshotReconciliationResult(
        snapshot_id=snapshot_id,
        action="incomplete_uncommitted" if db_snap is not None else "absent",
        status=terminal_status,
        local_snapshot_dir=final_local_dir,
        remote_prefix_uri=remote_prefix_uri,
        manifest_remote_uri=manifest_remote_uri,
        manifest_sha256=None,
        data_content_digest=db_digest,
        local_reconstructed=False,
        db_reconciled=db_reconciled,
        latest_pointer_updated=False,
        verified_tables=0,
    )


def reconcile_gold_snapshot(
    *,
    cfg: VistaConfig,
    storage: StorageBackend,
    db: DatabaseSessionManager,
    snapshot_id: str,
    expected_data_digest: str | None = None,
    expected_manifest_sha256: str | None = None,
    update_latest_pointer: bool = False,
    upload_to_remote: bool = True,
    run_id: str | None = None,
) -> GoldSnapshotReconciliationResult:
    """Idempotently reconcile PostgreSQL, local filesystem, and remote storage for one Gold snapshot."""
    gold_root = cfg.local_gold_dir / "mvtec_3d_ad"
    gold_root.mkdir(parents=True, exist_ok=True)
    with interprocess_file_lock(_snapshot_lock_path(gold_root, snapshot_id)), db.session() as publication:
        acquire_postgres_transaction_lock(publication, "vista:gold:publication")
        return _reconcile_gold_snapshot_unlocked(
            cfg=cfg,
            storage=storage,
            db=db,
            snapshot_id=snapshot_id,
            expected_data_digest=expected_data_digest,
            expected_manifest_sha256=expected_manifest_sha256,
            update_latest_pointer=update_latest_pointer,
            upload_to_remote=upload_to_remote,
            run_id=run_id,
        )


def repair_latest_snapshot_pointer(
    *,
    cfg: VistaConfig,
    storage: StorageBackend,
    db: DatabaseSessionManager,
    snapshot_id: str | None = None,
    upload_to_remote: bool = True,
) -> dict[str, Any]:
    """Safely repair local and remote `LATEST_SNAPSHOT.json` without modifying any committed snapshot."""
    gold_root = cfg.local_gold_dir / "mvtec_3d_ad"
    gold_root.mkdir(parents=True, exist_ok=True)

    with db.session() as sess:
        repo = MetadataRepository(sess)
        target = (
            repo.get_snapshot(snapshot_id)
            if snapshot_id is not None
            else repo.get_latest_committed_snapshot()
        )
        if target is None:
            raise FileNotFoundError(
                f"No committed Gold snapshot found to repair LATEST_SNAPSHOT.json (requested={snapshot_id!r})"
            )
        if target.status != "COMMITTED":
            raise SnapshotIntegrityError(
                f"Refusing to point LATEST_SNAPSHOT.json to non-COMMITTED snapshot {target.snapshot_id!r} "
                f"(status={target.status!r})"
            )
        target_id = target.snapshot_id

    rec = reconcile_gold_snapshot(
        cfg=cfg,
        storage=storage,
        db=db,
        snapshot_id=target_id,
        update_latest_pointer=True,
        upload_to_remote=upload_to_remote,
    )
    return {
        "snapshot_id": rec.snapshot_id,
        "manifest_sha256": rec.manifest_sha256,
        "manifest_remote_uri": rec.manifest_remote_uri,
        "local_reconstructed": rec.local_reconstructed,
        "latest_pointer_updated": rec.latest_pointer_updated,
    }


def reconcile_all_gold_snapshots(
    *,
    cfg: VistaConfig,
    storage: StorageBackend,
    db: DatabaseSessionManager,
    repair_latest_pointer: bool = True,
    upload_to_remote: bool = True,
) -> list[GoldSnapshotReconciliationResult]:
    """Discover and reconcile all Gold snapshots across PostgreSQL and remote storage."""
    snapshot_ids: set[str] = set()
    with db.session() as sess:
        for snap in MetadataRepository(sess).list_snapshots():
            snapshot_ids.add(snap.snapshot_id)

    if upload_to_remote:
        try:
            entries = storage.list_entries("gold/mvtec_3d_ad/snapshots", max_depth=2)
            for entry in entries:
                if entry.is_dir:
                    continue
                parts = entry.path.split("/")
                # gold/mvtec_3d_ad/snapshots/<snapshot_id>/manifest.json
                if len(parts) == 5 and parts[4] == "manifest.json":
                    snapshot_ids.add(parts[3])
        except Exception as exc:  # noqa: BLE001
            log.warning("remote_snapshot_discovery_warning", error=str(exc))

    results: list[GoldSnapshotReconciliationResult] = []
    for sid in sorted(snapshot_ids):
        results.append(
            reconcile_gold_snapshot(
                cfg=cfg,
                storage=storage,
                db=db,
                snapshot_id=sid,
                update_latest_pointer=False,
                upload_to_remote=upload_to_remote,
            )
        )

    if repair_latest_pointer:
        with db.session() as sess:
            latest = MetadataRepository(sess).get_latest_committed_snapshot()
        if latest is not None:
            repair_latest_snapshot_pointer(
                cfg=cfg,
                storage=storage,
                db=db,
                snapshot_id=latest.snapshot_id,
                upload_to_remote=upload_to_remote,
            )

    return results


@dataclass(frozen=True)
class SnapshotExportScope:
    """Explicit version scope preventing cross-version dataset contamination in Gold exports."""

    dataset_name: str
    dataset_version: str
    categories: tuple[str, ...] | None
    validation_rules_version: str
    validation_config_hash: str
    preprocessing_version: str
    preprocessing_config_hash: str
    quality_extractor_version: str
    quality_config_hash: str
    fg_method_version: str
    norm_version: str
    gold_contract_version: str

    @classmethod
    def from_config(
        cls,
        cfg: VistaConfig,
        *,
        categories: tuple[str, ...] | list[str] | None = None,
    ) -> "SnapshotExportScope":
        cats = tuple(sorted(set(categories))) if categories is not None else None
        return cls(
            dataset_name=cfg.dataset_name,
            dataset_version=cfg.dataset_version,
            categories=cats,
            validation_rules_version=cfg.validation.rules_version,
            validation_config_hash=cfg.validation.config_hash,
            preprocessing_version=cfg.preprocessing.version,
            preprocessing_config_hash=cfg.preprocessing.config_hash,
            quality_extractor_version=cfg.quality.extractor_version,
            quality_config_hash=cfg.quality.config_hash,
            fg_method_version=cfg.quality.fg_method_version,
            norm_version=cfg.quality.norm_version,
            gold_contract_version=CONTRACT_VERSION,
        )


def publish_gold_datasets(
    *,
    cfg: VistaConfig,
    storage: StorageBackend,
    db: DatabaseSessionManager,
    run_id: str,
    upload_to_remote: bool = True,
    categories: tuple[str, ...] | list[str] | None = None,
    scope: SnapshotExportScope | None = None,
    exclude_in_flight_stage_run_id: int | None = None,
    require_complete_mvtec: bool = False,
    _fail_after_staging_for_test: bool = False,
    _crash_hook: Callable[[str], None] | None = None,
    _extraction_hook: Callable[[str, Any], None] | None = None,
) -> GoldSnapshotPublishResult:
    """Publish an immutable, content-addressed Gold dataset snapshot via crash-recoverable staged->committed protocol.

    Transactional & version-isolation guarantees:
    - Extracts all contributing tables inside a single read-only snapshot transaction
      (`REPEATABLE READ READ ONLY` on PostgreSQL) and closes the DB transaction before
      performing Parquet serialization or external network uploads.
    - Scopes every exported dataset table strictly to one `SnapshotExportScope`
      (dataset version, category set, validation version, preprocessing version/config hash,
      foreground strategy version, and normalization version) to eliminate cross-version
      contamination and accidental duplicate grain.
    - Note: PostgreSQL, local filesystem, and remote object storage do not form a distributed
      atomic transaction. Safety is achieved by writing remote `manifest.json` last after
      cryptographic verification of all data artifacts and supporting idempotent reconciliation
      across all interruption boundaries.
    """
    if require_complete_mvtec and (
        not upload_to_remote
        or set(cfg.categories) != set(OFFICIAL_CATEGORIES)
        or cfg.dataset_name != "mvtec_3d_ad"
    ):
        raise SnapshotIntegrityError("Complete MVTec publication requires the official catalog and durable storage")
    active_scope = scope or SnapshotExportScope.from_config(cfg, categories=categories)
    gold_root = cfg.local_gold_dir / "mvtec_3d_ad"
    snapshots_root = gold_root / "snapshots"
    staging_root = gold_root / "_staging"
    snapshots_root.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=True, exist_ok=True)

    def _fire_hook(point: str) -> None:
        if _crash_hook is not None:
            _crash_hook(point)

    telemetry_cutoff = datetime.now(timezone.utc)

    # 1. Single-pass, strictly version-scoped extraction inside ONE read-only snapshot transaction
    table_rows: dict[str, list[dict[str, Any]]] = {}
    with db.read_only_snapshot_session() as sess:
        # 1a. Scoped samples
        sample_stmt = (
            select(Sample)
            .where(Sample.dataset_version == active_scope.dataset_version)
            .order_by(Sample.sample_pk)
        )
        if active_scope.categories is not None:
            sample_stmt = sample_stmt.where(Sample.category_name.in_(active_scope.categories))
        scoped_samples = list(sess.execute(sample_stmt).scalars())
        scoped_pks = [s.sample_pk for s in scoped_samples]
        scoped_categories = sorted({s.category_name for s in scoped_samples})

        if _extraction_hook is not None:
            _extraction_hook("after_samples", sess)

        # 1b. Scoped categories (only categories present in the scoped dataset version)
        if scoped_categories:
            cat_orm = list(
                sess.execute(
                    select(Category)
                    .where(Category.name.in_(scoped_categories))
                    .order_by(Category.category_id)
                ).scalars()
            )
        else:
            cat_orm = []

        # 1c. Scoped validation, silver, quality, normalization, ML features, and lineage
        if scoped_pks:
            val_orm = list(
                sess.execute(
                    select(ValidationResult)
                    .where(
                        ValidationResult.sample_pk.in_(scoped_pks),
                        ValidationResult.validation_version == active_scope.validation_rules_version,
                        ValidationResult.validation_config_hash == active_scope.validation_config_hash,
                    )
                    .order_by(ValidationResult.validation_id)
                ).scalars()
            )
            sil_orm = list(
                sess.execute(
                    select(SilverArtifact)
                    .where(
                        SilverArtifact.sample_pk.in_(scoped_pks),
                        SilverArtifact.preprocessing_version == active_scope.preprocessing_version,
                        SilverArtifact.config_hash == active_scope.preprocessing_config_hash,
                    )
                    .order_by(SilverArtifact.artifact_id)
                ).scalars()
            )
            qual_orm = list(
                sess.execute(
                    select(QualityMetric)
                    .where(
                        QualityMetric.sample_pk.in_(scoped_pks),
                        QualityMetric.preprocessing_version == active_scope.preprocessing_version,
                        QualityMetric.config_hash == active_scope.preprocessing_config_hash,
                        QualityMetric.quality_extractor_version == active_scope.quality_extractor_version,
                        QualityMetric.quality_config_hash == active_scope.quality_config_hash,
                        QualityMetric.fg_method_version == active_scope.fg_method_version,
                    )
                    .order_by(QualityMetric.metric_id)
                ).scalars()
            )
            norm_art_by_cat: dict[str, NormalizationArtifact] = {}
            for na in sess.execute(
                select(NormalizationArtifact)
                .where(
                    NormalizationArtifact.dataset_version == active_scope.dataset_version,
                    NormalizationArtifact.category_name.in_(scoped_categories),
                    NormalizationArtifact.preprocessing_version == active_scope.preprocessing_version,
                    NormalizationArtifact.config_hash == active_scope.preprocessing_config_hash,
                    NormalizationArtifact.quality_extractor_version == active_scope.quality_extractor_version,
                    NormalizationArtifact.quality_config_hash == active_scope.quality_config_hash,
                    NormalizationArtifact.fg_method_version == active_scope.fg_method_version,
                    NormalizationArtifact.norm_version == active_scope.norm_version,
                )
                .order_by(NormalizationArtifact.norm_artifact_id)
            ).scalars():
                norm_art_by_cat[na.category_name] = na

            norm_orm = sorted(norm_art_by_cat.values(), key=lambda x: x.norm_artifact_id)
            active_norm_ids = [na.norm_artifact_id for na in norm_orm]
            if active_norm_ids:
                ml_norm_orm = list(
                    sess.execute(
                        select(MLNormalizedFeature)
                        .where(
                            MLNormalizedFeature.sample_pk.in_(scoped_pks),
                            MLNormalizedFeature.norm_artifact_id.in_(active_norm_ids),
                            MLNormalizedFeature.dataset_version == active_scope.dataset_version,
                            MLNormalizedFeature.preprocessing_version == active_scope.preprocessing_version,
                            MLNormalizedFeature.config_hash == active_scope.preprocessing_config_hash,
                        )
                        .order_by(MLNormalizedFeature.norm_feature_id)
                    ).scalars()
                )
            else:
                ml_norm_orm = []

            lineage_orm = list(
                sess.execute(
                    select(ArtifactLineage)
                    .where(
                        ArtifactLineage.sample_pk.in_(scoped_pks),
                        ArtifactLineage.transformation_version == active_scope.preprocessing_version,
                        ArtifactLineage.config_hash == active_scope.preprocessing_config_hash,
                    )
                    .order_by(ArtifactLineage.lineage_id)
                ).scalars()
            )
        else:
            val_orm = []
            sil_orm = []
            qual_orm = []
            norm_art_by_cat = {}
            norm_orm = []
            ml_norm_orm = []
            lineage_orm = []

        if _extraction_hook is not None:
            _extraction_hook("after_derived_tables", sess)

        # 1d. Operational telemetry (Domain B) at the exact same DB snapshot boundary
        pr_orm = list(sess.execute(select(PipelineRun).order_by(PipelineRun.started_at)).scalars())
        sr_stmt = select(StageRun).order_by(StageRun.stage_run_id)
        if exclude_in_flight_stage_run_id is not None:
            sr_stmt = sr_stmt.where(StageRun.stage_run_id != exclude_in_flight_stage_run_id)
        sr_orm = list(sess.execute(sr_stmt).scalars())

        # 1e. Scoped Bronze archives (strictly filtered by dataset_version + scoped categories)
        if scoped_categories:
            archives_orm = list(
                sess.execute(
                    select(BronzeArchive)
                    .where(
                        BronzeArchive.dataset_version == active_scope.dataset_version,
                        BronzeArchive.category_name.in_(scoped_categories),
                    )
                    .order_by(BronzeArchive.category_name, BronzeArchive.archive_id)
                ).scalars()
            )
        else:
            archives_orm = []

        archive_rel_by_id: dict[int, str] = {}
        archive_rel_by_cat: dict[str, str] = {}
        source_archives = []
        for a in archives_orm:
            rel_p = bronze_archive_path(
                a.category_name, a.archive_filename, dataset_version=a.dataset_version
            )
            archive_rel_by_id[a.archive_id] = rel_p
            archive_rel_by_cat[a.category_name] = rel_p
            source_archives.append(
                {
                    "category_name": a.category_name,
                    "dataset_version": a.dataset_version,
                    "archive_filename": a.archive_filename,
                    "relative_path": rel_p,
                    "sha256": a.sha256,
                    "md5": a.md5,
                    "size_bytes": a.size_bytes,
                    "remote_uri": a.remote_uri,
                }
            )

        # 1f. Scoped Silver shards (strictly matching shards referenced by scoped SilverArtifacts)
        referenced_shards = sorted(
            {
                sa.shard_relpath
                for sa in sil_orm
                if sa.status == "SUCCEEDED" and sa.shard_relpath
            }
        )
        if referenced_shards:
            shard_manifests_orm = list(
                sess.execute(
                    select(FileManifest)
                    .where(
                        FileManifest.layer == "silver",
                        FileManifest.modality.like("silver_shard_%"),
                        FileManifest.status == "COMMITTED",
                        FileManifest.relative_path.in_(referenced_shards),
                    )
                    .order_by(FileManifest.category_name, FileManifest.modality)
                ).scalars()
            )
        else:
            shard_manifests_orm = []

        silver_shards = [
            {
                "category_name": sm.category_name,
                "split": sm.modality.removeprefix("silver_shard_"),
                "relative_path": sm.relative_path,
                "remote_uri": sm.remote_uri,
                "size_bytes": sm.size_bytes,
                "sha256": sm.sha256,
                "md5": sm.md5,
            }
            for sm in shard_manifests_orm
        ]

        if _extraction_hook is not None:
            _extraction_hook("before_transaction_end", sess)

        # Materialize plain Python dicts while read-only snapshot session is active;
        # the DB transaction closes immediately after this block (before any disk/network I/O).
        orm_table_map: list[tuple[str, list[Any]]] = [
            ("categories", cat_orm),
            ("samples", scoped_samples),
            ("validation_results", val_orm),
            ("quality_metrics", qual_orm),
            ("normalization_artifacts", norm_orm),
            ("ml_normalized_features", ml_norm_orm),
            ("silver_artifacts", sil_orm),
            ("artifact_lineage", lineage_orm),
            ("pipeline_runs", pr_orm),
            ("stage_runs", sr_orm),
        ]
        for table_name, orm_rows in orm_table_map:
            schema = GOLD_SCHEMAS[table_name]
            table_rows[table_name] = [_row_to_dict(r, schema) for r in orm_rows]

        # Enforce strict 1-row-per-sample_pk grain inside the scoped snapshot (fail closed on ambiguity)
        val_by_pk: dict[int, ValidationResult] = {}
        for vr in val_orm:
            if vr.sample_pk in val_by_pk:
                raise SnapshotIntegrityError(
                    f"Ambiguous duplicate ValidationResult rows for sample_pk={vr.sample_pk} in scope {active_scope}"
                )
            val_by_pk[vr.sample_pk] = vr

        sil_by_pk: dict[int, SilverArtifact] = {}
        for sa_row in sil_orm:
            if sa_row.sample_pk in sil_by_pk:
                raise SnapshotIntegrityError(
                    f"Ambiguous duplicate SilverArtifact rows for sample_pk={sa_row.sample_pk} in scope {active_scope}"
                )
            sil_by_pk[sa_row.sample_pk] = sa_row

        qual_by_pk: dict[int, QualityMetric] = {}
        for qm in qual_orm:
            if qm.sample_pk in qual_by_pk:
                raise SnapshotIntegrityError(
                    f"Ambiguous duplicate QualityMetric rows for sample_pk={qm.sample_pk} in scope {active_scope}"
                )
            qual_by_pk[qm.sample_pk] = qm

        ml_norm_by_pk: dict[int, MLNormalizedFeature] = {}
        for nf in ml_norm_orm:
            if nf.sample_pk in ml_norm_by_pk:
                raise SnapshotIntegrityError(
                    f"Ambiguous duplicate MLNormalizedFeature rows for sample_pk={nf.sample_pk} in scope {active_scope}"
                )
            ml_norm_by_pk[nf.sample_pk] = nf

        train_manifest_hashes = {
            cat: na.train_manifest_hash for cat, na in sorted(norm_art_by_cat.items())
        }
        norm_params_hashes = {
            cat: na.params_sha256 for cat, na in sorted(norm_art_by_cat.items())
        }

        # Build strictly separated ML partitions from the scoped single-snapshot rows
        train_rows: list[dict[str, Any]] = []
        eval_rows: list[dict[str, Any]] = []

        for s in scoped_samples:
            vr = val_by_pk.get(s.sample_pk)
            sa_row = sil_by_pk.get(s.sample_pk)
            qm = qual_by_pk.get(s.sample_pk)
            nf = ml_norm_by_pk.get(s.sample_pk)
            if not is_ml_eligible_validation(vr):
                continue
            if sa_row is None or sa_row.status != "SUCCEEDED":
                continue

            shared_ml_norm = {
                "norm_artifact_id": nf.norm_artifact_id if nf else None,
                "train_manifest_hash": nf.train_manifest_hash if nf else None,
                "fg_area_ratio": qm.fg_area_ratio if qm else None,
                "fg_rgb_3d_iou": qm.fg_rgb_3d_iou if qm else None,
                "fg_rgb_brightness_mean": qm.fg_rgb_brightness_mean if qm else None,
                "fg_rgb_laplacian_var": qm.fg_rgb_laplacian_var if qm else None,
                "fg_missing_3d_ratio": qm.fg_missing_3d_ratio if qm else None,
                "norm_fg_rgb_brightness": nf.norm_fg_rgb_brightness if nf else None,
                "norm_fg_rgb_contrast_rms": nf.norm_fg_rgb_contrast_rms if nf else None,
                "norm_fg_rgb_laplacian_var": nf.norm_fg_rgb_laplacian_var if nf else None,
                "norm_fg_rgb_saturation": nf.norm_fg_rgb_saturation if nf else None,
                "norm_fg_missing_3d_ratio": nf.norm_fg_missing_3d_ratio if nf else None,
                "norm_fg_z_std": nf.norm_fg_z_std if nf else None,
                "norm_fg_area_ratio": nf.norm_fg_area_ratio if nf else None,
                "norm_fg_rgb_3d_iou": nf.norm_fg_rgb_3d_iou if nf else None,
                "train_ref_rgb_outlier_flag": nf.train_ref_rgb_outlier_flag if nf else False,
                "train_ref_geometry_outlier_flag": nf.train_ref_geometry_outlier_flag if nf else False,
            }

            arch_rel = (
                archive_rel_by_id.get(s.bronze_archive_id)
                if s.bronze_archive_id is not None
                else None
            ) or archive_rel_by_cat.get(s.category_name)
            default_silver_pref = silver_category_prefix(
                sa_row.preprocessing_version,
                sa_row.config_hash,
                s.category_name,
                dataset_version=s.dataset_version,
            )
            shard_rel = sa_row.shard_relpath or f"{default_silver_pref}/shards/{s.split}.tar"
            member_rel = sa_row.shard_member_path or f"{s.defect_type}/{s.sample_id}.npz"

            if s.split in ("train", "validation"):
                train_rows.append(
                    {
                        "sample_pk": s.sample_pk,
                        "sample_key": s.sample_key,
                        "dataset_version": s.dataset_version,
                        "category_name": s.category_name,
                        "partition": s.split,
                        "split": s.split,
                        "sample_id": s.sample_id,
                        "rgb_relpath": s.rgb_relpath,
                        "rgb_sha256": s.rgb_sha256,
                        "xyz_relpath": s.xyz_relpath,
                        "xyz_sha256": s.xyz_sha256,
                        "bronze_archive_relpath": arch_rel,
                        "validation_status": vr.status,
                        "preprocessing_version": sa_row.preprocessing_version,
                        "config_hash": sa_row.config_hash,
                        "silver_relpath": sa_row.depth_relpath,
                        "silver_remote_uri": sa_row.depth_remote_uri,
                        "silver_shard_relpath": shard_rel,
                        "silver_member_path": member_rel,
                        "silver_sha256": sa_row.depth_sha256,
                        "normal_reliable": sa_row.normal_reliable,
                        "rgb_brightness_mean": qm.rgb_brightness_mean if qm else None,
                        "rgb_laplacian_var": qm.rgb_laplacian_var if qm else None,
                        "valid_point_ratio": qm.valid_point_ratio if qm else None,
                        "missing_point_ratio": qm.missing_point_ratio if qm else None,
                        **shared_ml_norm,
                    }
                )
            elif s.split == "test":
                eval_rows.append(
                    {
                        "sample_pk": s.sample_pk,
                        "sample_key": s.sample_key,
                        "dataset_version": s.dataset_version,
                        "category_name": s.category_name,
                        "partition": "test",
                        "split": "test",
                        "usage": "benchmark_evaluation_only",
                        "sample_id": s.sample_id,
                        "defect_type": s.defect_type,
                        "is_anomalous_benchmark": s.is_anomalous_benchmark,
                        "rgb_relpath": s.rgb_relpath,
                        "rgb_sha256": s.rgb_sha256,
                        "xyz_relpath": s.xyz_relpath,
                        "xyz_sha256": s.xyz_sha256,
                        "bronze_archive_relpath": arch_rel,
                        "gt_relpath": s.gt_relpath,
                        "gt_sha256": s.gt_sha256,
                        "validation_status": vr.status,
                        "preprocessing_version": sa_row.preprocessing_version,
                        "config_hash": sa_row.config_hash,
                        "silver_relpath": sa_row.depth_relpath,
                        "silver_remote_uri": sa_row.depth_remote_uri,
                        "silver_shard_relpath": shard_rel,
                        "silver_member_path": member_rel,
                        "silver_sha256": sa_row.depth_sha256,
                        "normal_reliable": sa_row.normal_reliable,
                        **shared_ml_norm,
                    }
                )

        table_rows["training_ready_samples"] = train_rows
        table_rows["evaluation_samples"] = eval_rows
        if require_complete_mvtec:
            official = set(OFFICIAL_CATEGORIES)
            partitions = {(row["category_name"], row["partition"]) for row in (*train_rows, *eval_rows)}
            expected_partitions = {(name, partition) for name in official for partition in ("train", "validation", "test")}
            eligible = {row["sample_pk"] for row in (*train_rows, *eval_rows)}
            expected_eligible = {
                pk for pk, row in val_by_pk.items()
                if is_ml_eligible_validation(row)
            }
            scoped_train = {}
            for row in train_rows:
                if row["partition"] == "train":
                    scoped_train.setdefault(row["category_name"], []).append({
                        "sample_key": row["sample_key"], "split": "train",
                        "rgb_sha256": row["rgb_sha256"], "xyz_sha256": row["xyz_sha256"],
                    })
            norm_mismatch = {
                cat for cat, records in scoped_train.items()
                if cat not in norm_art_by_cat
                or norm_art_by_cat[cat].train_sample_count != len(records)
                or norm_art_by_cat[cat].train_manifest_hash != compute_train_manifest_hash(records)
            }
            if (
                set(scoped_categories) != official
                or len(source_archives) != len(official)
                or set(archive_rel_by_cat) != official
                or set(val_by_pk) != set(scoped_pks)
                or set(norm_art_by_cat) != official
                or partitions != expected_partitions
                or eligible != expected_eligible
                or norm_mismatch
                or {shard["relative_path"] for shard in silver_shards} != set(referenced_shards)
                or not eligible <= set(qual_by_pk) & set(ml_norm_by_pk)
                or any(
                    not quality_supports_ml(qual_by_pk[pk].valid_point_ratio, qual_by_pk[pk].rgb_brightness_mean)
                    or ml_norm_by_pk[pk].train_manifest_hash !=
                    norm_art_by_cat[ml_norm_by_pk[pk].category_name].train_manifest_hash
                    or ml_norm_by_pk[pk].norm_artifact_id !=
                    norm_art_by_cat[ml_norm_by_pk[pk].category_name].norm_artifact_id
                    for pk in eligible
                )
                or any(
                    not row["bronze_archive_relpath"] or not row["silver_shard_relpath"]
                    or not row["train_manifest_hash"]
                    for row in (*train_rows, *eval_rows)
                )
            ):
                raise SnapshotIntegrityError(
                    f"Complete MVTec publication gates failed. Indexed categories: {scoped_categories!r}"
                )

    # 2. Compute deterministic provenance fingerprints & content-addressed snapshot ID
    src_fingerprint = source_dataset_fingerprint(source_archives)
    dep_env_fingerprint, dep_env_versions = dependency_environment_fingerprint()
    data_digest = _compute_canonical_data_digest(
        table_rows,
        dataset_version=active_scope.dataset_version,
        preprocessing_version=active_scope.preprocessing_version,
        config_hash=active_scope.preprocessing_config_hash,
        validation_rules_version=active_scope.validation_rules_version,
        validation_config_hash=active_scope.validation_config_hash,
        quality_extractor_version=active_scope.quality_extractor_version,
        quality_config_hash=active_scope.quality_config_hash,
        fg_method_version=active_scope.fg_method_version,
        normalization_version=active_scope.norm_version,
        source_fingerprint=src_fingerprint,
    )
    ver_slug = active_scope.dataset_version.replace(".", "_")
    snapshot_id = (
        f"snap_{ver_slug}_{active_scope.preprocessing_version}_{active_scope.preprocessing_config_hash[:8]}"
        f"_{data_digest[:12]}"
    )

    final_local_dir = snapshots_root / snapshot_id
    remote_prefix = gold_snapshot_prefix(snapshot_id)
    remote_prefix_uri = storage.full_uri(remote_prefix)
    manifest_remote_rel = gold_snapshot_file_path(snapshot_id, "manifest.json")
    manifest_remote_uri = storage.full_uri(manifest_remote_rel)

    # 3. Acquire single-writer lock for this snapshot_id and run idempotent reuse / crash reconciliation
    def _build_reused_publish_result(local_dir: Path, manifest_sha: str) -> GoldSnapshotPublishResult:
        manifest = json.loads((local_dir / "manifest.json").read_text(encoding="utf-8"))
        reused_tables = [
            GoldTableExportResult(
                table_name=tname,
                row_count=int(meta["row_count"]),
                local_path=local_dir / f"{tname}.parquet",
                remote_uri=str(meta["remote_uri"]),
                sha256=str(meta["sha256"]),
                size_bytes=int(meta["size_bytes"]),
            )
            for tname, meta in sorted(manifest["artifacts"].items())
        ]
        return GoldSnapshotPublishResult(
            snapshot_id=snapshot_id,
            status="COMMITTED",
            reused_existing=True,
            data_content_digest=data_digest,
            local_snapshot_dir=local_dir,
            remote_prefix_uri=remote_prefix_uri,
            manifest_remote_uri=manifest_remote_uri,
            manifest_sha256=manifest_sha,
            telemetry_cutoff_utc=str(manifest.get("telemetry_cutoff_utc", "")),
            train_manifest_hashes=dict(manifest.get("train_manifest_hashes") or {}),
            tables=reused_tables,
        )

    with interprocess_file_lock(_snapshot_lock_path(gold_root, snapshot_id)), db.session() as publication:
        acquire_postgres_transaction_lock(publication, "vista:gold:publication")
        with db.session() as sess:
            existing_snap = MetadataRepository(sess).get_snapshot(snapshot_id)

        if existing_snap is not None and existing_snap.status == "COMMITTED":
            if existing_snap.data_content_digest != data_digest:
                raise SnapshotImmutabilityError(
                    f"Committed snapshot {snapshot_id!r} digest conflict"
                )
            if final_local_dir.is_dir() and (final_local_dir / "manifest.json").is_file():
                ver = verify_snapshot_directory(final_local_dir)
                if existing_snap.manifest_sha256 and ver.manifest_sha256 != existing_snap.manifest_sha256:
                    raise SnapshotIntegrityError(
                        f"Committed snapshot {snapshot_id!r} local manifest SHA-256 mismatch vs DB: "
                        f"db={existing_snap.manifest_sha256}, local={ver.manifest_sha256}"
                    )
                if upload_to_remote:
                    _verify_remote_matches_local_committed(
                        storage=storage,
                        snapshot_id=snapshot_id,
                        local_snapshot_dir=final_local_dir,
                        expected_manifest_sha256=ver.manifest_sha256,
                    )
                _write_latest_pointer(
                    gold_root,
                    storage,
                    snapshot_id=snapshot_id,
                    manifest_sha256=ver.manifest_sha256,
                    manifest_remote_uri=manifest_remote_uri,
                    upload_to_remote=upload_to_remote,
                )
                log.info("gold_snapshot_reused_idempotent", snapshot_id=snapshot_id)
                return _build_reused_publish_result(final_local_dir, ver.manifest_sha256)

            # Local directory is missing/incomplete for a COMMITTED snapshot -> reconcile from remote (I4, I5)
            rec = _reconcile_gold_snapshot_unlocked(
                cfg=cfg,
                storage=storage,
                db=db,
                snapshot_id=snapshot_id,
                expected_data_digest=data_digest,
                expected_manifest_sha256=existing_snap.manifest_sha256,
                update_latest_pointer=True,
                upload_to_remote=upload_to_remote,
                run_id=run_id,
            )
            assert rec.manifest_sha256 is not None
            return _build_reused_publish_result(final_local_dir, rec.manifest_sha256)

        # If a remote committed manifest already exists while DB is STAGED/REMOTE_COMMITTED/FAILED/absent,
        # reconcile safely instead of deadlocking (I3, I5, I8, I9)!
        if upload_to_remote:
            existing_remote_manifest = _remote_snapshot_entries(storage, snapshot_id).get(manifest_remote_rel)
            if existing_remote_manifest is not None and not existing_remote_manifest.is_dir:
                rec = _reconcile_gold_snapshot_unlocked(
                    cfg=cfg,
                    storage=storage,
                    db=db,
                    snapshot_id=snapshot_id,
                    expected_data_digest=data_digest,
                    update_latest_pointer=True,
                    upload_to_remote=True,
                    run_id=run_id,
                )
                assert rec.manifest_sha256 is not None
                return _build_reused_publish_result(final_local_dir, rec.manifest_sha256)
        elif final_local_dir.is_dir() and (final_local_dir / "manifest.json").is_file():
            rec = _reconcile_gold_snapshot_unlocked(
                cfg=cfg,
                storage=storage,
                db=db,
                snapshot_id=snapshot_id,
                expected_data_digest=data_digest,
                update_latest_pointer=True,
                upload_to_remote=False,
                run_id=run_id,
            )
            assert rec.manifest_sha256 is not None
            return _build_reused_publish_result(final_local_dir, rec.manifest_sha256)

        # 4. Crash-recoverable staged -> remote verified -> remote committed -> metadata committed protocol
        _fire_hook("before_staging")

        stage_dir = staging_root / f"{snapshot_id}_{run_id[:8]}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)

        categories_list = sorted({r["name"] for r in table_rows["categories"]})
        sample_count = len(table_rows["samples"])
        code_prov = _git_code_provenance(cfg.project_root)
        provenance_block: dict[str, Any] = {
            "source_dataset_fingerprint": src_fingerprint,
            "validation_rules_version": active_scope.validation_rules_version,
            "validation_config_hash": active_scope.validation_config_hash,
            "validation_config": cfg.validation.canonical_dict(),
            "preprocessing_version": active_scope.preprocessing_version,
            "preprocessing_config_hash": active_scope.preprocessing_config_hash,
            "preprocessing_config": cfg.preprocessing.canonical_dict(),
            "quality_extractor_version": active_scope.quality_extractor_version,
            "quality_config_hash": active_scope.quality_config_hash,
            "quality_config": cfg.quality.canonical_dict(),
            "foreground_strategy_version": active_scope.fg_method_version,
            "normalization_version": active_scope.norm_version,
            "normalization_params_sha256": norm_params_hashes,
            "train_manifest_sha256": train_manifest_hashes,
            "gold_contract_version": CONTRACT_VERSION,
            "code_revision": code_prov,
            "dependency_environment_fingerprint": dep_env_fingerprint,
            "dependency_environment_versions": dep_env_versions,
        }

        with db.session() as sess:
            acquire_postgres_transaction_lock(sess, f"vista:gold:{snapshot_id}")
            MetadataRepository(sess).create_or_reuse_staged_snapshot(
                snapshot_id=snapshot_id,
                dataset_version=cfg.dataset_version,
                preprocessing_version=cfg.preprocessing.version,
                config_hash=cfg.preprocessing.config_hash,
                data_content_digest=data_digest,
                status="STAGED",
                categories_json=json.dumps(categories_list),
                sample_count=sample_count,
                train_manifest_hashes_json=json.dumps(train_manifest_hashes, sort_keys=True),
                source_archives_json=json.dumps(source_archives, sort_keys=True),
                code_provenance=code_prov,
                local_snapshot_dir=str(final_local_dir),
                remote_prefix_uri=remote_prefix_uri,
                manifest_remote_uri=manifest_remote_uri,
                contract_version=CONTRACT_VERSION,
                source_dataset_fingerprint=src_fingerprint,
                validation_rules_version=active_scope.validation_rules_version,
                validation_config_hash=active_scope.validation_config_hash,
                quality_extractor_version=active_scope.quality_extractor_version,
                quality_config_hash=active_scope.quality_config_hash,
                fg_method_version=active_scope.fg_method_version,
                normalization_version=active_scope.norm_version,
                dependency_env_fingerprint=dep_env_fingerprint,
                provenance_json=json.dumps(provenance_block, sort_keys=True),
                telemetry_cutoff_utc=telemetry_cutoff,
                run_id=run_id,
            )

        remote_manifest_uploaded = False
        pg_committed = False
        try:
            table_results: list[GoldTableExportResult] = []
            schemas_doc: dict[str, list[dict[str, str]]] = {}

            for idx, table_name in enumerate(sorted(GOLD_SCHEMAS.keys())):
                schema = GOLD_SCHEMAS[table_name]
                rows = table_rows.get(table_name, [])
                staged_pq = stage_dir / f"{table_name}.parquet"
                row_count = _write_parquet_table(rows, schema, staged_pq)
                file_sha = sha256_file(staged_pq)
                file_sz = staged_pq.stat().st_size
                remote_rel = gold_snapshot_file_path(snapshot_id, f"{table_name}.parquet")
                remote_uri = storage.full_uri(remote_rel)

                schemas_doc[table_name] = [{"name": f.name, "type": str(f.type)} for f in schema]
                table_results.append(
                    GoldTableExportResult(
                        table_name=table_name,
                        row_count=row_count,
                        local_path=final_local_dir / f"{table_name}.parquet",
                        remote_uri=remote_uri,
                        sha256=file_sha,
                        size_bytes=file_sz,
                    )
                )
                if idx == 1:
                    _fire_hook("during_parquet_generation")

            schemas_local = stage_dir / "schemas.json"
            schemas_local.write_text(
                json.dumps(
                    {
                        "snapshot_id": snapshot_id,
                        "contract_version": CONTRACT_VERSION,
                        "dataset_version": cfg.dataset_version,
                        "tables": schemas_doc,
                    },
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            schemas_sha = sha256_file(schemas_local)

            _fire_hook("after_local_staging")
            if _fail_after_staging_for_test:
                raise RuntimeError("Simulated interruption during staged snapshot publication")

            # Upload data Parquet files + schemas.json FIRST (without manifest.json!)
            if upload_to_remote:
                if storage.exists(manifest_remote_rel):
                    raise SnapshotImmutabilityError(
                        f"Remote committed manifest appeared concurrently at {manifest_remote_rel!r}; "
                        "run reconcile_gold_snapshot before retrying"
                    )
                if _crash_hook is not None:
                    # Upload first artifact before firing mid-upload hook so partial remote upload is exercised
                    first_file = sorted(
                        p for p in stage_dir.iterdir() if p.is_file() and p.name != "manifest.json"
                    )[0]
                    storage.upload_file(
                        first_file,
                        gold_snapshot_file_path(snapshot_id, first_file.name),
                        overwrite=False,
                    )
                    _fire_hook("during_remote_upload")
                storage.upload_directory(stage_dir, remote_prefix, overwrite=False)
                _fire_hook("after_remote_upload")
                _verify_remote_staged_artifacts(
                    storage=storage, snapshot_id=snapshot_id, staged_dir=stage_dir
                )
                with db.session() as sess:
                    MetadataRepository(sess).mark_snapshot_remote_verified(snapshot_id)
                _fire_hook("after_remote_verification")

            # Build committed manifest.json ONLY after all data artifacts are staged & verified remotely
            created_at_iso = datetime.now(timezone.utc).isoformat()
            manifest_payload = {
                "snapshot_id": snapshot_id,
                "status": "COMMITTED",
                "contract_version": CONTRACT_VERSION,
                "dataset_name": cfg.dataset_name,
                "dataset_version": cfg.dataset_version,
                "preprocessing_version": cfg.preprocessing.version,
                "preprocessing_config_hash": cfg.preprocessing.config_hash,
                "preprocessing_config": cfg.preprocessing.canonical_dict(),
                "data_content_digest": data_digest,
                "code_provenance": code_prov,
                "provenance": provenance_block,
                "created_at": created_at_iso,
                "telemetry_cutoff_utc": telemetry_cutoff.isoformat(),
                "run_id": run_id,
                "categories": categories_list,
                "sample_count": sample_count,
                "train_manifest_hashes": train_manifest_hashes,
                "source_archives": source_archives,
                "silver_shards": silver_shards,
                "schemas_sha256": schemas_sha,
                "artifacts": {
                    r.table_name: {
                        "row_count": r.row_count,
                        "sha256": r.sha256,
                        "size_bytes": r.size_bytes,
                        "remote_uri": r.remote_uri,
                    }
                    for r in table_results
                },
            }
            manifest_local = stage_dir / "manifest.json"
            manifest_local.write_text(
                json.dumps(manifest_payload, indent=2, sort_keys=True), encoding="utf-8"
            )
            manifest_sha = sha256_file(manifest_local)

            # Independently verify staged directory before publishing remote commit marker
            verify_snapshot_directory(stage_dir)

            _fire_hook("before_manifest_upload")

            # Remote commit marker: upload manifest.json LAST (overwrite=False)
            if upload_to_remote:
                storage.upload_file(manifest_local, manifest_remote_rel, overwrite=False)
                remote_manifest_uploaded = True
                _fire_hook("after_manifest_upload")
                with db.session() as sess:
                    MetadataRepository(sess).mark_snapshot_remote_committed(
                        snapshot_id, manifest_sha256=manifest_sha
                    )

            # Atomic local promotion: move staged dir into immutable snapshots/<snapshot_id>/
            if final_local_dir.exists():
                if (final_local_dir / "manifest.json").is_file():
                    existing_local_ver = verify_snapshot_directory(final_local_dir)
                    if existing_local_ver.manifest_sha256 != manifest_sha:
                        raise SnapshotImmutabilityError(
                            f"Local committed snapshot already exists at {final_local_dir} with differing manifest"
                        )
                    shutil.rmtree(stage_dir, ignore_errors=True)
                else:
                    _atomic_promote_directory(stage_dir, final_local_dir)
            else:
                stage_dir.replace(final_local_dir)

            _fire_hook("before_pg_commit")

            # Persist committed snapshot & GoldExport rows in one PostgreSQL transaction
            with db.session() as sess:
                acquire_postgres_transaction_lock(sess, f"vista:gold:{snapshot_id}")
                repo = MetadataRepository(sess)
                repo.commit_snapshot(
                    snapshot_id,
                    manifest_sha256=manifest_sha,
                    local_snapshot_dir=str(final_local_dir),
                    telemetry_cutoff_utc=telemetry_cutoff,
                )
                for r in table_results:
                    repo.record_gold_export(
                        snapshot_id=snapshot_id,
                        dataset_version=cfg.dataset_version,
                        table_name=r.table_name,
                        row_count=r.row_count,
                        schema_json=json.dumps(schemas_doc[r.table_name]),
                        local_path=str(r.local_path),
                        remote_uri=r.remote_uri,
                        sha256=r.sha256,
                        size_bytes=r.size_bytes,
                        run_id=run_id,
                    )
            pg_committed = True

            _fire_hook("after_pg_commit")

            # Update mutable LATEST_SNAPSHOT.json pointer ONLY after snapshot is committed
            _write_latest_pointer(
                gold_root,
                storage,
                snapshot_id=snapshot_id,
                manifest_sha256=manifest_sha,
                manifest_remote_uri=manifest_remote_uri,
                upload_to_remote=upload_to_remote,
                _crash_hook=_crash_hook,
            )

            log.info(
                "gold_snapshot_committed",
                snapshot_id=snapshot_id,
                tables=len(table_results),
                manifest_sha256=manifest_sha,
            )
            return GoldSnapshotPublishResult(
                snapshot_id=snapshot_id,
                status="COMMITTED",
                reused_existing=False,
                data_content_digest=data_digest,
                local_snapshot_dir=final_local_dir,
                remote_prefix_uri=remote_prefix_uri,
                manifest_remote_uri=manifest_remote_uri,
                manifest_sha256=manifest_sha,
                telemetry_cutoff_utc=telemetry_cutoff.isoformat(),
                train_manifest_hashes=train_manifest_hashes,
                tables=table_results,
            )
        except Exception:
            if not pg_committed and not remote_manifest_uploaded:
                with db.session() as sess:
                    MetadataRepository(sess).fail_snapshot(snapshot_id)
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
            raise


def _write_latest_pointer(
    gold_root: Path,
    storage: StorageBackend,
    *,
    snapshot_id: str,
    manifest_sha256: str,
    manifest_remote_uri: str,
    upload_to_remote: bool,
    _crash_hook: Callable[[str], None] | None = None,
) -> None:
    """Single-writer protected update of mutable local and remote `LATEST_SNAPSHOT.json`."""
    ptr_local = gold_root / "LATEST_SNAPSHOT.json"
    ptr_payload = {
        "snapshot_id": snapshot_id,
        "manifest_sha256": manifest_sha256,
        "manifest_remote_uri": manifest_remote_uri,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    with interprocess_file_lock(_latest_pointer_lock_path(gold_root)):
        tmp = atomic_temp_path(ptr_local)
        try:
            tmp.write_text(json.dumps(ptr_payload, indent=2, sort_keys=True), encoding="utf-8")
            tmp.replace(ptr_local)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        if _crash_hook is not None:
            _crash_hook("during_latest_pointer_update")
        if upload_to_remote:
            storage.upload_file(ptr_local, gold_latest_pointer_path(), overwrite=True)
