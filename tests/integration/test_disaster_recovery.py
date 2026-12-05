"""Operational PostgreSQL disaster recovery tests: manifest hygiene, tamper detection, and full destructive drill."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tarfile
import uuid
from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile
from sqlalchemy import select, text

from vista.analytics.gold_publisher import publish_gold_datasets
from vista.config import (
    CategorySpec,
    DatabaseConfig,
    PreprocessingConfig,
    QualityConfig,
    StorageConfig,
    ValidationConfig,
    VistaConfig,
)
from vista.contracts import VistaMultimodalDataset, verify_snapshot_directory
from vista.ingestion.ingestor import ingest_category_to_bronze
from vista.metadata.backup import (
    BACKUP_FORMAT_VERSION,
    DUMP_FILENAME,
    MANIFEST_FILENAME,
    RESTORE_RECEIPT_FILENAME,
    BackupIntegrityError,
    BackupSecurityError,
    DatabaseBackupError,
    _strip_pg17_session_gucs,
    create_database_backup,
    prune_local_backups,
    reconcile_recovered_platform,
    restore_database_backup,
    verify_database_backup,
)
from vista.metadata.database import DatabaseSessionManager, create_db_engine, init_db
from vista.metadata.models import ArtifactLineage, Sample
from vista.metadata.repository import MetadataRepository
from vista.preprocessing.processor import transform_category_to_silver
from vista.quality.extractor import extract_category_quality
from vista.storage import (
    LocalStorageBackend,
    cleanup_verified_category_cache,
    md5_file,
    sha256_file,
)
from vista.storage.paths import postgres_backup_file_path
from vista.validation.validator import validate_category


def _build_synthetic_archive(root: Path, *, category: str, seed_base: int) -> Path:
    src = root / f"src_{category}"
    h, w = 24, 24
    specs = [
        ("train", "good", "000", False),
        ("train", "good", "001", False),
        ("train", "good", "002", False),
        ("validation", "good", "000", False),
        ("test", "good", "000", False),
        ("test", "crack", "001", True),
    ]
    for i, (split, defect, sid, has_gt) in enumerate(specs):
        rng = np.random.default_rng(seed_base + i)
        rgb_dir = src / category / split / defect / "rgb"
        xyz_dir = src / category / split / defect / "xyz"
        rgb_dir.mkdir(parents=True, exist_ok=True)
        xyz_dir.mkdir(parents=True, exist_ok=True)

        bgr = rng.integers(50, 210, size=(h, w, 3), dtype=np.uint8)
        cv2.imwrite(str(rgb_dir / f"{sid}.png"), bgr)

        yy, xx = np.meshgrid(np.linspace(-0.04, 0.04, h), np.linspace(-0.04, 0.04, w), indexing="ij")
        zz = np.full((h, w), 0.55 + 0.01 * i, dtype=np.float32)
        zz[6:18, 6:18] += 0.012
        zz[:2, :] = 0.0
        xyz = np.stack([xx.astype(np.float32), yy.astype(np.float32), zz], axis=-1)
        tifffile.imwrite(str(xyz_dir / f"{sid}.tiff"), xyz)

        if has_gt:
            gt_dir = src / category / split / defect / "gt"
            gt_dir.mkdir(parents=True, exist_ok=True)
            gt = np.zeros((h, w), dtype=np.uint8)
            gt[8:14, 8:14] = 255
            cv2.imwrite(str(gt_dir / f"{sid}.png"), gt)

    archive_path = root / f"{category}.tar.xz"
    with tarfile.open(archive_path, "w:xz") as tf:
        tf.add(src / category, arcname=category)
    return archive_path


def _make_cfg(local_root: Path, *, db_cfg: DatabaseConfig) -> VistaConfig:
    data_dir = local_root / "data"
    cache_dir = data_dir / "cache"
    return VistaConfig(
        project_root=local_root,
        dataset_name="mvtec_3d_ad",
        dataset_version="1.0.0",
        source_homepage="",
        source_downloads_page="",
        license="CC BY-NC-SA 4.0",
        citation="",
        storage=StorageConfig(
            backend="local",
            remote="local",
            root=str(local_root / "ws"),
            local_cache_dir=cache_dir,
            local_data_dir=data_dir,
        ),
        database=db_cfg,
        preprocessing=PreprocessingConfig(version="silver_v1", save_depth_preview_png=False),
        validation=ValidationConfig(),
        quality=QualityConfig(),
        categories={
            "cable_gland": CategorySpec(
                name="cable_gland",
                url="https://example.invalid/cg.tar.xz",
                archive_filename="cable_gland.tar.xz",
                approx_size_mb=1,
                material_type="industrial",
            ),
            "dowel": CategorySpec(
                name="dowel",
                url="https://example.invalid/dw.tar.xz",
                archive_filename="dowel.tar.xz",
                approx_size_mb=1,
                material_type="wood",
            ),
        },
    )


def test_backup_manifest_hygiene_tamper_detection_and_retention(tmp_path: Path, monkeypatch) -> None:
    """Offline tests for backup verification fail-closed checks, credential hygiene, and pruning."""
    # 1. SQLite database is cleanly rejected
    sqlite_cfg = DatabaseConfig(url_override=f"sqlite:///{tmp_path / 'local.db'}")
    with pytest.raises(DatabaseBackupError, match="requires a PostgreSQL"):
        create_database_backup(sqlite_cfg, tmp_path / "backups")

    # 2. Tampered dump (SHA-256 / size mismatch) fails closed BEFORE pg_restore
    bdir = tmp_path / "backups" / "pg_backup_20261201T000000Z_aaa11111"
    bdir.mkdir(parents=True)
    dump = bdir / DUMP_FILENAME
    dump.write_bytes(b"original-dump-payload-123456")
    manifest = {
        "backup_format_version": BACKUP_FORMAT_VERSION,
        "backup_id": bdir.name,
        "created_at_utc": "2026-12-01T00:00:00+00:00",
        "dump_filename": DUMP_FILENAME,
        "dump_size_bytes": dump.stat().st_size,
        "dump_sha256": sha256_file(dump),
        "dump_md5": md5_file(dump),
        "schema_version": "002_transformation_versioning_and_constraints",
        "table_row_counts": {"samples": 12},
        "committed_snapshot_ids": [],
    }
    (bdir / MANIFEST_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")

    # Bit-flip same-size corruption -> SHA-256 mismatch
    dump.write_bytes(b"CORRUPTD-dump-payload-123456")
    with pytest.raises(BackupIntegrityError, match="dump_sha256 mismatch"):
        verify_database_backup(bdir)

    # 3. Secret leakage in manifest -> BackupSecurityError
    secret_dir = tmp_path / "backups" / "pg_backup_20261201T000001Z_bbb22222"
    secret_dir.mkdir(parents=True)
    (secret_dir / DUMP_FILENAME).write_bytes(b"payload")
    leaked = dict(
        manifest,
        backup_id=secret_dir.name,
        leaked_token="ya" + "29." + "a0AfH6SMFakeOAuthToken123456",
    )
    (secret_dir / MANIFEST_FILENAME).write_text(json.dumps(leaked), encoding="utf-8")
    with pytest.raises(BackupSecurityError, match="google_oauth_access_token"):
        verify_database_backup(secret_dir)

    # 4. Retention protects the last verified restore and ignores newer corrupt backups.
    monkeypatch.setattr("vista.metadata.backup.find_pg_binary", lambda name: name)
    monkeypatch.setattr(
        "vista.metadata.backup.subprocess.run",
        lambda args, **kwargs: subprocess.CompletedProcess(args, 0, "1; TABLE samples\n", ""),
    )
    prune_root = tmp_path / "prune_root"
    prune_root.mkdir()
    unrelated = prune_root / "keep_unrelated_notes"
    unrelated.mkdir()
    (unrelated / "readme.txt").write_text("do not delete", encoding="utf-8")

    directories = []
    for idx in range(6):
        bid = f"pg_backup_2026120{idx + 1}T000000Z_0000000{idx}"
        d = prune_root / bid
        d.mkdir()
        directories.append(d)
        archive = d / DUMP_FILENAME
        archive.write_bytes(b"verified fixture")
        (d / MANIFEST_FILENAME).write_text(
            json.dumps(
                {
                    "backup_format_version": BACKUP_FORMAT_VERSION,
                    "backup_id": bid,
                    "created_at_utc": f"2026-12-0{idx + 1}T00:00:00+00:00",
                    "dump_size_bytes": archive.stat().st_size,
                    "dump_sha256": sha256_file(archive),
                }
            ),
            encoding="utf-8",
        )
    (directories[-1] / DUMP_FILENAME).write_bytes(b"corrupt fixture!")
    assert prune_local_backups(prune_root, keep_last=2) == []
    oldest = directories[0]
    (oldest / RESTORE_RECEIPT_FILENAME).write_text(
        json.dumps({
            "backup_id": oldest.name,
            "manifest_sha256": sha256_file(oldest / MANIFEST_FILENAME),
            "dump_sha256": sha256_file(oldest / DUMP_FILENAME),
        }), encoding="utf-8",
    )
    try:
        (prune_root / "linked-backup").symlink_to(oldest, target_is_directory=True)
    except OSError:
        pass  # Some Windows installations restrict creating directory symlinks.
    pruned = prune_local_backups(
        prune_root,
        keep_last=2,
    )
    assert pruned == [
        "pg_backup_20261203T000000Z_00000002",
        "pg_backup_20261202T000000Z_00000001",
    ]
    assert oldest.is_dir()
    assert directories[-1].is_dir()
    assert (prune_root / "pg_backup_20261204T000000Z_00000003").is_dir()
    assert (prune_root / "pg_backup_20261205T000000Z_00000004").is_dir()
    assert unrelated.is_dir()

    # 5. Cross-major PG17+ -> PG16 session GUC filter strips only `SET transaction_timeout`
    sample_sql = "SET statement_timeout = 0;\nSET transaction_timeout = 0;\nCREATE TABLE t (id int);\n"
    cleaned_sql = _strip_pg17_session_gucs(sample_sql)
    assert "transaction_timeout" not in cleaned_sql
    assert "SET statement_timeout = 0;" in cleaned_sql
    assert "CREATE TABLE t (id int);" in cleaned_sql


@pytest.mark.postgres
def test_postgresql_destructive_disaster_recovery_drill(tmp_path: Path, monkeypatch) -> None:
    """Full disposable-DB disaster recovery drill: populate -> backup -> DROP DB + wipe disk -> restore -> reconcile -> recover samples."""
    pg_cfg = DatabaseConfig.load()
    admin_url = f"postgresql+psycopg://{pg_cfg.user}:{pg_cfg.password}@{pg_cfg.host}:{pg_cfg.port}/postgres"
    admin_engine = create_db_engine(DatabaseConfig(url_override=admin_url))
    run_tok = uuid.uuid4().hex[:8]
    src_db_name = f"vista_dr_src_{run_tok}"
    restored_db_name = f"vista_dr_restored_{run_tok}"

    def _drop_disposable_db(db_name: str) -> None:
        with admin_engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.execute(
                text(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    "WHERE datname = :db_name AND pid <> pg_backend_pid()"
                ),
                {"db_name": db_name},
            )
            conn.execute(text(f'DROP DATABASE IF EXISTS "{db_name}"'))

    try:
        with admin_engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{src_db_name}"'))
            conn.execute(text(f'DROP DATABASE IF EXISTS "{restored_db_name}"'))
            conn.execute(text(f'CREATE DATABASE "{src_db_name}"'))
    except Exception as exc:
        if os.environ.get("VISTA_REQUIRE_POSTGRES") == "1":
            pytest.fail(
                f"PostgreSQL is required (VISTA_REQUIRE_POSTGRES=1) at {pg_cfg.host}:{pg_cfg.port} "
                f"but connection failed: {exc}"
            )
        pytest.skip(f"Local PostgreSQL server not reachable at {pg_cfg.host}:{pg_cfg.port}: {exc}")

    src_db_cfg = DatabaseConfig(
        host=pg_cfg.host,
        port=pg_cfg.port,
        database=src_db_name,
        user=pg_cfg.user,
        password=pg_cfg.password,
    )
    restored_db_cfg = DatabaseConfig(
        host=pg_cfg.host,
        port=pg_cfg.port,
        database=restored_db_name,
        user=pg_cfg.user,
        password=pg_cfg.password,
    )

    try:
        # 1. Populate disposable source PostgreSQL DB with full 2-category pipeline
        src_host_root = tmp_path / "host_original"
        durable_remote = LocalStorageBackend(tmp_path / "durable_remote_workspace")
        src_cfg = _make_cfg(src_host_root, db_cfg=src_db_cfg)
        src_engine = create_db_engine(src_db_cfg)
        init_db(src_engine)
        src_db = DatabaseSessionManager(src_engine)

        with src_db.session() as sess:
            MetadataRepository(sess).start_pipeline_run(
                "dr-drill-ingest", "all", "1.0.0", "silver_v1", run_id="dr-run-1"
            )

        archives_root = tmp_path / "synthetic_sources"
        for idx, cat in enumerate(("cable_gland", "dowel")):
            arch = _build_synthetic_archive(archives_root, category=cat, seed_base=100 + idx * 50)
            ing = ingest_category_to_bronze(
                cfg=src_cfg,
                storage=durable_remote,
                db=src_db,
                category=cat,
                run_id="dr-run-1",
                local_archive_override=arch,
            )
            validate_category(
                cfg=src_cfg,
                storage=durable_remote,
                db=src_db,
                category=cat,
                category_root=ing.extracted_dir,
                run_id="dr-run-1",
            )
            transform_category_to_silver(
                cfg=src_cfg,
                storage=durable_remote,
                db=src_db,
                category=cat,
                category_root=ing.extracted_dir,
                run_id="dr-run-1",
            )
            extract_category_quality(
                cfg=src_cfg,
                db=src_db,
                category=cat,
                category_root=ing.extracted_dir,
                run_id="dr-run-1",
            )

        snap = publish_gold_datasets(
            cfg=src_cfg,
            storage=durable_remote,
            db=src_db,
            run_id="dr-run-1",
            upload_to_remote=True,
        )
        orig_ver = verify_snapshot_directory(snap.local_snapshot_dir)

        for cat in ("cable_gland", "dowel"):
            cleanup_verified_category_cache(
                cfg=src_cfg, storage=durable_remote, db=src_db, category=cat, dry_run=False
            )

        # Capture ground-truth DB sample identities & lineage before disaster
        with src_db.session() as sess:
            orig_sample_keys = sorted(
                (s.sample_key, s.rgb_sha256, s.xyz_sha256)
                for s in sess.execute(select(Sample)).scalars().all()
            )
            orig_lineage = sorted(
                (
                    ln.sample_pk,
                    ln.source_uri,
                    ln.source_sha256,
                    ln.target_uri,
                    ln.target_sha256,
                    ln.transformation_version,
                )
                for ln in sess.execute(select(ArtifactLineage)).scalars().all()
            )
        assert len(orig_sample_keys) == 12
        assert len(orig_lineage) == 12

        # 2. Create & verify PostgreSQL backup (also uploaded to durable remote workspace)
        backup_root = tmp_path / "pg_backups"
        real_run = subprocess.run
        wrote_concurrently = False

        def dump_then_commit(args, **kwargs):
            nonlocal wrote_concurrently
            result = real_run(args, **kwargs)
            if "--format=custom" in args:
                with src_engine.begin() as conn:
                    conn.execute(text(
                        "INSERT INTO samples (sample_key,dataset_version,category_name,split,defect_type,"
                        "sample_id,discovered_at) VALUES ('late-audit-sample','1.0.0','dowel','train','good','late',now())"
                    ))
                    conn.execute(text("UPDATE samples SET rgb_sha256=:new WHERE sample_pk=1"), {"new": "a" * 64})
                wrote_concurrently = True
            return result

        with monkeypatch.context() as instrumentation:
            instrumentation.setattr("vista.metadata.backup.subprocess.run", dump_then_commit)
            bkp = create_database_backup(
                src_db_cfg, backup_root, storage=durable_remote, upload_to_remote=True, keep_last_local=3,
            )
        assert wrote_concurrently
        assert bkp.table_row_counts["samples"] == 12
        assert bkp.table_row_counts["artifact_lineage"] == 12
        assert snap.snapshot_id in bkp.committed_snapshot_ids
        assert durable_remote.exists(postgres_backup_file_path(bkp.backup_id, DUMP_FILENAME))
        assert durable_remote.exists(postgres_backup_file_path(bkp.backup_id, MANIFEST_FILENAME))
        manifest_raw = Path(bkp.manifest_path).read_text(encoding="utf-8")
        if pg_cfg.password and len(pg_cfg.password) >= 4:
            assert pg_cfg.password not in manifest_raw

        ver_bkp = verify_database_backup(Path(bkp.backup_dir))
        assert ver_bkp.ok is True
        assert ver_bkp.pg_restore_toc_entries > 0

        # 3. DESTRUCTIVE FAILURE SIMULATION: DROP disposable source DB + wipe original host disk!
        src_engine.dispose()
        _drop_disposable_db(src_db_name)
        shutil.rmtree(src_host_root)
        assert not src_host_root.exists()

        # 4. Create fresh isolated recovery DB and restore from verified backup
        with admin_engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.execute(text(f'CREATE DATABASE "{restored_db_name}"'))

        restore_res = restore_database_backup(Path(bkp.backup_dir), restored_db_cfg)
        assert restore_res.schema_migrations_verified is True
        assert restore_res.restored_table_row_counts == bkp.table_row_counts
        assert restore_res.committed_snapshot_ids == bkp.committed_snapshot_ids

        # 5. Reconcile Gold snapshots onto brand-new empty host directory
        recovered_host_root = tmp_path / "host_recovered"
        rec_cfg = _make_cfg(recovered_host_root, db_cfg=restored_db_cfg)
        rec_engine = create_db_engine(restored_db_cfg)
        try:
            rec_db = DatabaseSessionManager(rec_engine)
            rec_summary = reconcile_recovered_platform(
                cfg=rec_cfg,
                storage=durable_remote,
                db=rec_db,
                repair_latest_pointer=True,
                upload_to_remote=True,
            )
            assert rec_summary["committed_verified_count"] == 1
            rec_snap_info = rec_summary["verified_snapshots"][snap.snapshot_id]
            assert rec_snap_info["local_reconstructed"] is True
            assert rec_snap_info["manifest_sha256"] == orig_ver.manifest_sha256

            # Verify restored operational metadata identities & lineage match 100%
            with rec_db.session() as sess:
                rec_sample_keys = sorted(
                    (s.sample_key, s.rgb_sha256, s.xyz_sha256)
                    for s in sess.execute(select(Sample)).scalars().all()
                )
                rec_lineage = sorted(
                    (
                        ln.sample_pk,
                        ln.source_uri,
                        ln.source_sha256,
                        ln.target_uri,
                        ln.target_sha256,
                        ln.transformation_version,
                    )
                    for ln in sess.execute(select(ArtifactLineage)).scalars().all()
                )
            assert rec_sample_keys == orig_sample_keys
            assert rec_lineage == orig_lineage

            # 6. Instantiate a brand-new VistaMultimodalDataset on empty local cache & recover samples
            reconstructed_snap_dir = (
                rec_cfg.local_gold_dir / "mvtec_3d_ad" / "snapshots" / snap.snapshot_id
            )
            train_ds = VistaMultimodalDataset(
                snapshot_dir=reconstructed_snap_dir,
                local_bronze_root=rec_cfg.local_bronze_dir,
                local_silver_root=rec_cfg.local_silver_dir,
                local_cache_dir=rec_cfg.storage.local_cache_dir,
                partition="train",
                storage_backend=durable_remote,
                hydrate_mode="on_demand",
            )
            val_ds = VistaMultimodalDataset(
                snapshot_dir=reconstructed_snap_dir,
                local_bronze_root=rec_cfg.local_bronze_dir,
                local_silver_root=rec_cfg.local_silver_dir,
                local_cache_dir=rec_cfg.storage.local_cache_dir,
                partition="validation",
                storage_backend=durable_remote,
                hydrate_mode="on_demand",
            )
            test_ds = VistaMultimodalDataset(
                snapshot_dir=reconstructed_snap_dir,
                local_bronze_root=rec_cfg.local_bronze_dir,
                local_silver_root=rec_cfg.local_silver_dir,
                local_cache_dir=rec_cfg.storage.local_cache_dir,
                partition="test",
                include_benchmark_labels=True,
                storage_backend=durable_remote,
                hydrate_mode="on_demand",
            )
            assert len(train_ds) == 6  # 2 categories x 3 train
            assert len(val_ds) == 2  # 2 categories x 1 validation
            assert len(test_ds) == 4  # 2 categories x 2 test

            recovered_keys: set[str] = set()
            for ds in (train_ds, val_ds, test_ds):
                for i in range(len(ds)):
                    sample = ds[i]
                    recovered_keys.add(sample.sample_key)
                    assert sample.rgb.shape == (24, 24, 3)
                    assert sample.depth.shape == (24, 24)
                    assert sample.normals.shape == (24, 24, 3)
                    assert sample.valid_mask.shape == (24, 24)
                    assert int(sample.valid_mask.sum()) > 0
            assert recovered_keys == {k for k, _, _ in orig_sample_keys}
            print(
                json.dumps(
                    {
                        "drill_backup_id": bkp.backup_id,
                        "source_db_dropped": src_db_name,
                        "restored_db_target": restored_db_name,
                        "pg_server_version": bkp.pg_server_version,
                        "schema_version": restore_res.schema_version,
                        "restored_table_row_counts": restore_res.restored_table_row_counts,
                        "restored_snapshot_ids": restore_res.committed_snapshot_ids,
                        "reconstructed_manifest_sha256": rec_snap_info["manifest_sha256"],
                        "recovered_samples_total": len(recovered_keys),
                        "restore_duration_seconds": restore_res.duration_seconds,
                    },
                    indent=2,
                )
            )
        finally:
            rec_engine.dispose()
    finally:
        _drop_disposable_db(src_db_name)
        _drop_disposable_db(restored_db_name)
        admin_engine.dispose()
