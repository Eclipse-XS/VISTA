"""Crash-injection, reconciliation, and concurrency tests for Gold snapshot commit recovery (P0)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
from sqlalchemy import func, select

from vista.analytics.gold_publisher import (
    publish_gold_datasets,
    reconcile_all_gold_snapshots,
    reconcile_gold_snapshot,
    repair_latest_snapshot_pointer,
    resolve_latest_snapshot_dir,
)
from vista.config import (
    CategorySpec,
    DatabaseConfig,
    PreprocessingConfig,
    QualityConfig,
    StorageConfig,
    ValidationConfig,
    VistaConfig,
)
from vista.contracts.schemas import verify_snapshot_directory
from vista.metadata.database import DatabaseSessionManager, create_db_engine
from vista.metadata.models import ArtifactLineage, GoldExport, GoldSnapshot
from vista.metadata.repository import (
    MetadataRepository,
    SnapshotImmutabilityError,
    SnapshotIntegrityError,
)
from vista.preprocessing.processor import transform_category_to_silver
from vista.quality.extractor import extract_category_quality
from vista.storage import LocalStorageBackend
from vista.storage.paths import gold_latest_pointer_path, gold_snapshot_file_path

from .test_snapshots_and_contracts import _setup_mini_pipeline

ALL_11_CRASH_POINTS: tuple[str, ...] = (
    "before_staging",
    "during_parquet_generation",
    "after_local_staging",
    "during_remote_upload",
    "after_remote_upload",
    "after_remote_verification",
    "before_manifest_upload",
    "after_manifest_upload",
    "before_pg_commit",
    "after_pg_commit",
    "during_latest_pointer_update",
)


def _fresh_db(cfg: VistaConfig) -> DatabaseSessionManager:
    engine = create_db_engine(cfg.database)
    return DatabaseSessionManager(engine)


def _concurrent_publish_worker(args: tuple[str, str, str, str, str]) -> tuple[str, bool, str]:
    db_url, ws_root, cache_dir, data_dir, run_id = args
    cfg = VistaConfig(
        project_root=Path(__file__).resolve().parents[2],
        dataset_name="mvtec_3d_ad",
        dataset_version="1.0.0",
        source_homepage="",
        source_downloads_page="",
        license="CC BY-NC-SA 4.0",
        citation="",
        storage=StorageConfig(
            backend="local",
            remote="local",
            root=ws_root,
            local_cache_dir=Path(cache_dir),
            local_data_dir=Path(data_dir),
        ),
        database=DatabaseConfig(url_override=db_url),
        validation=ValidationConfig(),
        preprocessing=PreprocessingConfig(version="silver_v1", save_depth_preview_png=False),
        quality=QualityConfig(),
        categories={
            "cable_gland": CategorySpec(
                "cable_gland", "https://x", "cable_gland.tar.xz", 1, "manufactured"
            )
        },
    )
    storage = LocalStorageBackend(Path(ws_root))
    db = _fresh_db(cfg)
    try:
        res = publish_gold_datasets(cfg=cfg, storage=storage, db=db, run_id=run_id)
        return res.snapshot_id, res.reused_existing, res.manifest_sha256
    finally:
        db.engine.dispose()


@pytest.mark.parametrize("crash_point", ALL_11_CRASH_POINTS)
def test_gold_commit_11_point_crash_injection_matrix(tmp_path: Path, crash_point: str) -> None:
    """Every critical interruption boundary must recover deterministically with zero duplicates."""
    cfg_v1, storage, db, cat_root = _setup_mini_pipeline(tmp_path)

    # First commit an existing historical snapshot (must remain 100% untouched throughout!)
    snap_existing = publish_gold_datasets(cfg=cfg_v1, storage=storage, db=db, run_id="r1")
    existing_manifest_sha = snap_existing.manifest_sha256
    existing_remote_manifest_bytes = (
        storage.root_dir / gold_snapshot_file_path(snap_existing.snapshot_id, "manifest.json")
    ).read_bytes()

    # Prepare a second distinct version (silver_v2) whose publication will suffer crash injection
    cfg_v2 = replace(
        cfg_v1,
        preprocessing=PreprocessingConfig(version="silver_v2", save_depth_preview_png=False),
    )
    transform_category_to_silver(
        cfg=cfg_v2, storage=storage, db=db, category="cable_gland", category_root=cat_root, run_id="r1"
    )
    extract_category_quality(
        cfg=cfg_v2, db=db, category="cable_gland", category_root=cat_root, run_id="r1"
    )
    with db.session() as sess:
        lineage_before = sess.execute(select(func.count(ArtifactLineage.lineage_id))).scalar_one()

    class _InjectedCrash(RuntimeError):
        pass

    def _hook(point: str) -> None:
        if point == crash_point:
            raise _InjectedCrash(f"Injected crash at {point}")

    with pytest.raises(_InjectedCrash, match=crash_point):
        publish_gold_datasets(
            cfg=cfg_v2, storage=storage, db=db, run_id="r1", _crash_hook=_hook
        )

    # Simulate process restart: dispose old engine, open brand-new DB session manager & storage backend
    db.engine.dispose()
    db_restarted = _fresh_db(cfg_v2)
    storage_restarted = LocalStorageBackend(Path(cfg_v2.storage.root))
    try:
        # Before reconciliation, LATEST_SNAPSHOT.json must NEVER point to an unverified/invalid snapshot
        latest_dir = resolve_latest_snapshot_dir(cfg_v2)
        assert verify_snapshot_directory(latest_dir).status == "COMMITTED"

        # 1. Explicit idempotent reconciliation pass after crash
        recs = reconcile_all_gold_snapshots(
            cfg=cfg_v2, storage=storage_restarted, db=db_restarted, repair_latest_pointer=True
        )
        assert any(r.snapshot_id == snap_existing.snapshot_id and r.status == "COMMITTED" for r in recs)

        # 2. Retry publication cleanly -> must commit deterministically (or reuse reconciled commit)
        snap_recovered = publish_gold_datasets(
            cfg=cfg_v2, storage=storage_restarted, db=db_restarted, run_id="r1"
        )
        assert snap_recovered.status == "COMMITTED"
        assert snap_recovered.snapshot_id != snap_existing.snapshot_id
        ver_new = verify_snapshot_directory(snap_recovered.local_snapshot_dir)
        assert ver_new.snapshot_id == snap_recovered.snapshot_id
        assert ver_new.verified_tables == 12

        # Reconciling again must be completely idempotent
        rec_again = reconcile_gold_snapshot(
            cfg=cfg_v2,
            storage=storage_restarted,
            db=db_restarted,
            snapshot_id=snap_recovered.snapshot_id,
            update_latest_pointer=True,
        )
        assert rec_again.status == "COMMITTED"
        assert rec_again.action == "verified_consistent"
        assert rec_again.local_reconstructed is False
        assert rec_again.db_reconciled is False

        # Verify original committed snapshot is 100% untouched (I6)
        assert verify_snapshot_directory(snap_existing.local_snapshot_dir).manifest_sha256 == existing_manifest_sha
        assert (
            storage_restarted.root_dir
            / gold_snapshot_file_path(snap_existing.snapshot_id, "manifest.json")
        ).read_bytes() == existing_remote_manifest_bytes

        # Verify local and remote LATEST_SNAPSHOT.json both point to snap_recovered (I7)
        local_ptr = json.loads(
            (cfg_v2.local_gold_dir / "mvtec_3d_ad" / "LATEST_SNAPSHOT.json").read_text(encoding="utf-8")
        )
        remote_ptr = json.loads(
            storage_restarted.read_bytes(gold_latest_pointer_path()).decode("utf-8")
        )
        assert local_ptr["snapshot_id"] == snap_recovered.snapshot_id
        assert remote_ptr["snapshot_id"] == snap_recovered.snapshot_id
        assert local_ptr["manifest_sha256"] == snap_recovered.manifest_sha256
        assert remote_ptr["manifest_sha256"] == snap_recovered.manifest_sha256

        # Verify ZERO duplicate GoldSnapshot, GoldExport, or ArtifactLineage rows (I8)
        with db_restarted.session() as sess:
            snaps = sess.execute(select(GoldSnapshot)).scalars().all()
            assert len(snaps) == 2
            assert all(s.status == "COMMITTED" for s in snaps)
            exports = sess.execute(select(GoldExport)).scalars().all()
            assert len(exports) == 24  # 12 tables x 2 snapshots, zero duplicates
            lineage_after = sess.execute(select(func.count(ArtifactLineage.lineage_id))).scalar_one()
            assert lineage_after == lineage_before
    finally:
        db_restarted.engine.dispose()


def test_reconcile_after_remote_commit_with_lost_local_dir_and_uncommitted_db_in_fresh_process(
    tmp_path: Path,
) -> None:
    """I3 + I5: Remote manifest valid + DB FAILED/STAGED + local Gold dir deleted -> fresh process recovers."""
    cfg, storage, db, _ = _setup_mini_pipeline(tmp_path)

    def _crash_post_manifest(point: str) -> None:
        if point == "after_manifest_upload":
            raise RuntimeError("Hard crash immediately after remote manifest publication")

    with pytest.raises(RuntimeError, match="Hard crash"):
        publish_gold_datasets(cfg=cfg, storage=storage, db=db, run_id="r1", _crash_hook=_crash_post_manifest)

    # Confirm DB is NOT COMMITTED, force FAILED to prove reconciliation recovers from FAILED too,
    # and wipe the entire local snapshots + staging directories!
    with db.session() as sess:
        snap = sess.execute(select(GoldSnapshot)).scalar_one()
        snap_id = snap.snapshot_id
        assert snap.status != "COMMITTED"
        snap.status = "FAILED"
    db.engine.dispose()

    shutil.rmtree(cfg.local_gold_dir / "mvtec_3d_ad" / "snapshots", ignore_errors=True)
    shutil.rmtree(cfg.local_gold_dir / "mvtec_3d_ad" / "_staging", ignore_errors=True)

    # Recover from a brand-new OS subprocess!
    recovery_script = (
        "import json; from pathlib import Path; "
        "from vista.config import VistaConfig, StorageConfig, DatabaseConfig, ValidationConfig, PreprocessingConfig, QualityConfig, CategorySpec; "
        "from vista.metadata.database import create_db_engine, DatabaseSessionManager; "
        "from vista.storage import LocalStorageBackend; "
        "from vista.analytics.gold_publisher import reconcile_gold_snapshot; "
        f"cfg = VistaConfig(project_root=Path({str(cfg.project_root)!r}), dataset_name='mvtec_3d_ad', dataset_version='1.0.0', "
        "source_homepage='', source_downloads_page='', license='CC BY-NC-SA 4.0', citation='', "
        f"storage=StorageConfig(backend='local', remote='local', root={str(cfg.storage.root)!r}, "
        f"local_cache_dir=Path({str(cfg.storage.local_cache_dir)!r}), local_data_dir=Path({str(cfg.storage.local_data_dir)!r})), "
        f"database=DatabaseConfig(url_override={cfg.database.sqlalchemy_url!r}), "
        "validation=ValidationConfig(), preprocessing=PreprocessingConfig(version='silver_v1', save_depth_preview_png=False), "
        "quality=QualityConfig(), categories={'cable_gland': CategorySpec('cable_gland', 'https://x', 'cable_gland.tar.xz', 1, 'manufactured')}); "
        f"st = LocalStorageBackend(Path({str(cfg.storage.root)!r})); "
        "db = DatabaseSessionManager(create_db_engine(cfg.database)); "
        f"res = reconcile_gold_snapshot(cfg=cfg, storage=st, db=db, snapshot_id={snap_id!r}, update_latest_pointer=True); "
        "print(json.dumps({'status': res.status, 'action': res.action, 'local_reconstructed': res.local_reconstructed, 'db_reconciled': res.db_reconciled, 'verified_tables': res.verified_tables}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", recovery_script],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["status"] == "COMMITTED"
    assert out["action"] == "reconciled_from_remote"
    assert out["local_reconstructed"] is True
    assert out["db_reconciled"] is True
    assert out["verified_tables"] == 12

    # Verify reconstructed local directory and DB state
    reconstructed_dir = cfg.local_gold_dir / "mvtec_3d_ad" / "snapshots" / snap_id
    assert verify_snapshot_directory(reconstructed_dir).snapshot_id == snap_id
    db2 = _fresh_db(cfg)
    try:
        with db2.session() as sess:
            s = MetadataRepository(sess).get_snapshot(snap_id)
            assert s is not None and s.status == "COMMITTED"
            exports = sess.execute(select(GoldExport).where(GoldExport.snapshot_id == snap_id)).scalars().all()
            assert len(exports) == 12
    finally:
        db2.engine.dispose()


def test_detects_remote_missing_corrupted_and_digest_conflicts_fail_closed(tmp_path: Path, monkeypatch) -> None:
    """I4 + I9: Missing/corrupt remote manifest or artifacts and digest conflicts MUST fail closed."""
    cfg, storage, db, _ = _setup_mini_pipeline(tmp_path)
    snap = publish_gold_datasets(cfg=cfg, storage=storage, db=db, run_id="r1")
    stat = storage.stat
    with monkeypatch.context() as provider:
        provider.setattr(storage, "stat", lambda key: None if key.endswith("/manifest.json") else stat(key))
        check = reconcile_gold_snapshot(cfg=cfg, storage=storage, db=db, snapshot_id=snap.snapshot_id)
        assert check.manifest_sha256 == snap.manifest_sha256

    # 1. Corrupt a remote Parquet artifact (same-size flip -> MD5/SHA-256 mismatch)
    remote_samples = storage.root_dir / gold_snapshot_file_path(snap.snapshot_id, "samples.parquet")
    orig_samples = remote_samples.read_bytes()
    flipped = bytes([orig_samples[0] ^ 0xFF]) + orig_samples[1:]
    remote_samples.write_bytes(flipped)
    with pytest.raises(SnapshotIntegrityError):
        reconcile_gold_snapshot(cfg=cfg, storage=storage, db=db, snapshot_id=snap.snapshot_id)
    with pytest.raises(SnapshotIntegrityError):
        publish_gold_datasets(cfg=cfg, storage=storage, db=db, run_id="r1")
    remote_samples.write_bytes(orig_samples)

    # 2. Delete remote manifest while PostgreSQL says COMMITTED (I4)
    remote_manifest = storage.root_dir / gold_snapshot_file_path(snap.snapshot_id, "manifest.json")
    orig_manifest = remote_manifest.read_bytes()
    remote_manifest.unlink()
    with pytest.raises(SnapshotIntegrityError, match="missing"):
        reconcile_gold_snapshot(cfg=cfg, storage=storage, db=db, snapshot_id=snap.snapshot_id)
    with pytest.raises(SnapshotIntegrityError, match="missing"):
        publish_gold_datasets(cfg=cfg, storage=storage, db=db, run_id="r1")
    remote_manifest.write_bytes(orig_manifest)

    # 3. Digest conflict fails closed (I9)
    with pytest.raises(SnapshotImmutabilityError, match="digest conflict"):
        reconcile_gold_snapshot(
            cfg=cfg,
            storage=storage,
            db=db,
            snapshot_id=snap.snapshot_id,
            expected_data_digest="f" * 64,
        )

    # 4. Stale LATEST_SNAPSHOT.json pointer is repaired without altering committed snapshot (I7)
    ptr_file = cfg.local_gold_dir / "mvtec_3d_ad" / "LATEST_SNAPSHOT.json"
    ptr_file.write_text(json.dumps({"snapshot_id": "stale_old_snap", "manifest_sha256": "0" * 64}), encoding="utf-8")
    repaired = repair_latest_snapshot_pointer(cfg=cfg, storage=storage, db=db)
    assert repaired["snapshot_id"] == snap.snapshot_id
    assert repaired["manifest_sha256"] == snap.manifest_sha256
    assert json.loads(ptr_file.read_text(encoding="utf-8"))["snapshot_id"] == snap.snapshot_id
    assert verify_snapshot_directory(snap.local_snapshot_dir).manifest_sha256 == snap.manifest_sha256


def test_concurrent_gold_publishers_serialize_safely_with_zero_duplicates(tmp_path: Path) -> None:
    """Two concurrent processes publishing the same snapshot must serialize and produce 0 duplicates."""
    cfg, storage, db, _ = _setup_mini_pipeline(tmp_path)
    with db.session() as sess:
        MetadataRepository(sess).start_pipeline_run("test", "cable_gland", "1.0.0", "silver_v1", run_id="r2")
    db.engine.dispose()

    args_list = [
        (
            cfg.database.sqlalchemy_url,
            str(cfg.storage.root),
            str(cfg.storage.local_cache_dir),
            str(cfg.storage.local_data_dir),
            rid,
        )
        for rid in ("r1", "r2")
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_concurrent_publish_worker, args_list))

    assert len(results) == 2
    assert results[0][0] == results[1][0]  # identical snapshot_id
    assert results[0][2] == results[1][2]  # identical manifest_sha256
    # Exactly one committed fresh, one reused idempotently
    assert sorted(r[1] for r in results) == [False, True]

    db_check = _fresh_db(cfg)
    try:
        with db_check.session() as sess:
            assert sess.execute(select(func.count(GoldSnapshot.snapshot_id))).scalar_one() == 1
            assert sess.execute(select(func.count(GoldExport.export_id))).scalar_one() == 12
    finally:
        db_check.engine.dispose()
