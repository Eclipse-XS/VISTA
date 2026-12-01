"""Tests for transactionally consistent Gold exports (REPEATABLE READ) and cross-version isolation."""

from __future__ import annotations

import json
import os
import tarfile
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest
import tifffile
from sqlalchemy import select, text
from sqlalchemy.exc import OperationalError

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
from vista.metadata.database import DatabaseSessionManager, create_db_engine, init_db
from vista.metadata.models import GoldSnapshot, Sample, SilverArtifact
from vista.metadata.repository import MetadataRepository
from vista.preprocessing.processor import transform_category_to_silver
from vista.quality.extractor import extract_category_quality
from vista.storage import LocalStorageBackend
from vista.validation.validator import VALIDATION_VERSION, validate_category


def _make_sample(
    rgb_path: Path,
    xyz_path: Path,
    *,
    seed: int,
    rgb_bias: int = 0,
    z_offset: float = 0.0,
    gt_path: Path | None = None,
    defect: bool = False,
) -> None:
    rng = np.random.default_rng(seed)
    h, w = 32, 32
    rgb = np.full((h, w, 3), 12, dtype=np.uint8)
    patch = rng.integers(100, 160, size=(16, 16, 3), dtype=np.int32) + rgb_bias
    rgb[8:24, 8:24] = np.clip(patch, 20, 245).astype(np.uint8)
    rgb_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(rgb_path), rgb)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    z = np.full((h, w), 0.66 + z_offset, dtype=np.float32)
    z[8:24, 8:24] = 0.62 + z_offset + rng.normal(0, 0.0005, size=(16, 16)).astype(np.float32)
    xyz = np.stack([xx * 0.002, yy * 0.002, z], axis=-1)
    xyz_path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(xyz_path), xyz, photometric="rgb")

    if gt_path is not None:
        gt_path.parent.mkdir(parents=True, exist_ok=True)
        gt = np.zeros((h, w), dtype=np.uint8)
        if defect:
            gt[12:18, 12:18] = 255
        cv2.imwrite(str(gt_path), gt)


def _build_versioned_archive(
    tmp_path: Path,
    *,
    category: str,
    tag: str,
    seed_base: int,
    rgb_bias: int,
    z_offset: float,
) -> Path:
    src = tmp_path / f"src_{tag}_{category}" / category
    for i in range(3):
        _make_sample(
            src / "train/good/rgb" / f"{i:03d}.png",
            src / "train/good/xyz" / f"{i:03d}.tiff",
            seed=seed_base + i,
            rgb_bias=rgb_bias,
            z_offset=z_offset,
        )
    _make_sample(
        src / "validation/good/rgb/000.png",
        src / "validation/good/xyz/000.tiff",
        seed=seed_base + 20,
        rgb_bias=rgb_bias,
        z_offset=z_offset,
    )
    _make_sample(
        src / "test/good/rgb/000.png",
        src / "test/good/xyz/000.tiff",
        seed=seed_base + 30,
        rgb_bias=rgb_bias,
        z_offset=z_offset,
        gt_path=src / "test/good/gt/000.png",
        defect=False,
    )
    _make_sample(
        src / "test/hole/rgb/000.png",
        src / "test/hole/xyz/000.tiff",
        seed=seed_base + 31,
        rgb_bias=rgb_bias,
        z_offset=z_offset,
        gt_path=src / "test/hole/gt/000.png",
        defect=True,
    )
    archive = tmp_path / f"{tag}_{category}.tar.xz"
    with tarfile.open(archive, "w:xz") as tf:
        tf.add(src, arcname=category)
    return archive


def _make_cfg(
    tmp_path: Path,
    *,
    db_url: str,
    dataset_version: str,
    preprocessing: PreprocessingConfig,
) -> VistaConfig:
    ws = tmp_path / "ws"
    return VistaConfig(
        project_root=Path(__file__).resolve().parents[2],
        dataset_name="mvtec_3d_ad",
        dataset_version=dataset_version,
        source_homepage="",
        source_downloads_page="",
        license="CC BY-NC-SA 4.0",
        citation="",
        storage=StorageConfig(
            backend="local",
            remote="local",
            root=str(ws),
            local_cache_dir=tmp_path / "cache",
            local_data_dir=tmp_path / "data",
        ),
        database=DatabaseConfig(url_override=db_url),
        validation=ValidationConfig(),
        preprocessing=preprocessing,
        quality=QualityConfig(),
        categories={
            "cable_gland": CategorySpec(
                "cable_gland", "https://example.invalid/cg.tar.xz", "cable_gland.tar.xz", 1, "manufactured"
            ),
            "cookie": CategorySpec(
                "cookie", "https://example.invalid/ck.tar.xz", "cookie.tar.xz", 1, "organic"
            ),
        },
        mlflow_mode="disabled",
    )


def test_cross_version_isolation_2x2_dataset_and_silver_matrix(tmp_path: Path) -> None:
    """Dataset {1.0.0, 2.0.0} x Silver {silver_v1, silver_v2} with overlapping IDs never contaminate."""
    db_file = tmp_path / "multi_ver.sqlite"
    db_url = f"sqlite:///{db_file.as_posix()}"
    storage = LocalStorageBackend(tmp_path / "ws")

    prep_v1 = PreprocessingConfig(version="silver_v1", normal_max_step_meters=0.05, save_depth_preview_png=False)
    prep_v2 = PreprocessingConfig(version="silver_v2", normal_max_step_meters=0.08, save_depth_preview_png=False)

    cfg_1_v1 = _make_cfg(tmp_path, db_url=db_url, dataset_version="1.0.0", preprocessing=prep_v1)
    cfg_1_v2 = _make_cfg(tmp_path, db_url=db_url, dataset_version="1.0.0", preprocessing=prep_v2)
    cfg_2_v1 = _make_cfg(tmp_path, db_url=db_url, dataset_version="2.0.0", preprocessing=prep_v1)
    cfg_2_v2 = _make_cfg(tmp_path, db_url=db_url, dataset_version="2.0.0", preprocessing=prep_v2)

    engine = create_db_engine(cfg_1_v1.database)
    init_db(engine)
    db = DatabaseSessionManager(engine)

    with db.session() as sess:
        repo = MetadataRepository(sess)
        for rid, dv, pv in [
            ("r-1-v1", "1.0.0", "silver_v1"),
            ("r-1-v2", "1.0.0", "silver_v2"),
            ("r-2-v1", "2.0.0", "silver_v1"),
            ("r-2-v2", "2.0.0", "silver_v2"),
        ]:
            repo.start_pipeline_run("multi-ver", "cable_gland", dv, pv, run_id=rid)

    # Distinct content archives for Dataset 1.0.0 vs Dataset 2.0.0 with identical sample_ids!
    arch_1_cg = _build_versioned_archive(
        tmp_path, category="cable_gland", tag="d1", seed_base=10, rgb_bias=0, z_offset=0.0
    )
    arch_2_cg = _build_versioned_archive(
        tmp_path, category="cable_gland", tag="d2", seed_base=500, rgb_bias=35, z_offset=0.10
    )
    arch_2_ck = _build_versioned_archive(
        tmp_path, category="cookie", tag="d2", seed_base=900, rgb_bias=-20, z_offset=-0.05
    )

    # 1. Populate Dataset 1.0.0 + silver_v1 ONLY, publish clean baseline snapshot
    ing_1_cg = ingest_category_to_bronze(
        cfg=cfg_1_v1, storage=storage, db=db, category="cable_gland", run_id="r-1-v1", local_archive_override=arch_1_cg
    )
    validate_category(cfg=cfg_1_v1, storage=storage, db=db, category="cable_gland", category_root=ing_1_cg.extracted_dir, run_id="r-1-v1")
    transform_category_to_silver(cfg=cfg_1_v1, storage=storage, db=db, category="cable_gland", category_root=ing_1_cg.extracted_dir, run_id="r-1-v1")
    extract_category_quality(cfg=cfg_1_v1, db=db, category="cable_gland", category_root=ing_1_cg.extracted_dir, run_id="r-1-v1")
    snap_1_v1_clean = publish_gold_datasets(cfg=cfg_1_v1, storage=storage, db=db, run_id="r-1-v1")

    # 2. Now populate Dataset 1.0.0 + silver_v2, AND Dataset 2.0.0 (cable_gland + cookie) x {silver_v1, silver_v2}
    transform_category_to_silver(cfg=cfg_1_v2, storage=storage, db=db, category="cable_gland", category_root=ing_1_cg.extracted_dir, run_id="r-1-v2")
    extract_category_quality(cfg=cfg_1_v2, db=db, category="cable_gland", category_root=ing_1_cg.extracted_dir, run_id="r-1-v2")

    ing_2_cg = ingest_category_to_bronze(
        cfg=cfg_2_v1, storage=storage, db=db, category="cable_gland", run_id="r-2-v1", local_archive_override=arch_2_cg
    )
    ing_2_ck = ingest_category_to_bronze(
        cfg=cfg_2_v1, storage=storage, db=db, category="cookie", run_id="r-2-v1", local_archive_override=arch_2_ck
    )
    for cat, root in (("cable_gland", ing_2_cg.extracted_dir), ("cookie", ing_2_ck.extracted_dir)):
        validate_category(cfg=cfg_2_v1, storage=storage, db=db, category=cat, category_root=root, run_id="r-2-v1")
        transform_category_to_silver(cfg=cfg_2_v1, storage=storage, db=db, category=cat, category_root=root, run_id="r-2-v1")
        extract_category_quality(cfg=cfg_2_v1, db=db, category=cat, category_root=root, run_id="r-2-v1")
        transform_category_to_silver(cfg=cfg_2_v2, storage=storage, db=db, category=cat, category_root=root, run_id="r-2-v2")
        extract_category_quality(cfg=cfg_2_v2, db=db, category=cat, category_root=root, run_id="r-2-v2")

    # 3. Re-publish (1.0.0, silver_v1) AFTER unrelated versions exist -> MUST be 100% unaffected!
    snap_1_v1_after = publish_gold_datasets(cfg=cfg_1_v1, storage=storage, db=db, run_id="r-1-v1")
    assert snap_1_v1_after.snapshot_id == snap_1_v1_clean.snapshot_id
    assert snap_1_v1_after.data_content_digest == snap_1_v1_clean.data_content_digest
    assert snap_1_v1_after.reused_existing is True

    # 4. Publish all remaining 3 combinations
    snap_1_v2 = publish_gold_datasets(cfg=cfg_1_v2, storage=storage, db=db, run_id="r-1-v2")
    snap_2_v1 = publish_gold_datasets(cfg=cfg_2_v1, storage=storage, db=db, run_id="r-2-v1")
    snap_2_v2 = publish_gold_datasets(cfg=cfg_2_v2, storage=storage, db=db, run_id="r-2-v2")

    all_snaps = [
        ("1.0.0", prep_v1, {"cable_gland"}, 6, snap_1_v1_clean),
        ("1.0.0", prep_v2, {"cable_gland"}, 6, snap_1_v2),
        ("2.0.0", prep_v1, {"cable_gland", "cookie"}, 12, snap_2_v1),
        ("2.0.0", prep_v2, {"cable_gland", "cookie"}, 12, snap_2_v2),
    ]
    assert len({s.snapshot_id for *_, s in all_snaps}) == 4

    for dv, prep, expected_cats, expected_n, snap in all_snaps:
        ver = verify_snapshot_directory(snap.local_snapshot_dir)
        assert ver.verified_tables == 12
        manifest = json.loads((snap.local_snapshot_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["dataset_version"] == dv
        assert manifest["preprocessing_version"] == prep.version
        assert manifest["preprocessing_config_hash"] == prep.config_hash
        assert set(manifest["categories"]) == expected_cats
        assert all(a["dataset_version"] == dv for a in manifest["source_archives"])
        assert {a["category_name"] for a in manifest["source_archives"]} == expected_cats
        assert all(f"{prep.version}_{prep.config_hash}" in sh["relative_path"] for sh in manifest["silver_shards"])
        if dv == "2.0.0":
            assert all("/2.0.0/" in sh["relative_path"] for sh in manifest["silver_shards"])
        else:
            assert all("/2.0.0/" not in sh["relative_path"] for sh in manifest["silver_shards"])

        samples_tbl = pq.read_table(snap.local_snapshot_dir / "samples.parquet")
        assert samples_tbl.num_rows == expected_n
        assert set(samples_tbl.column("dataset_version").to_pylist()) == {dv}
        sample_pks = set(samples_tbl.column("sample_pk").to_pylist())
        assert len(sample_pks) == expected_n  # no duplicate grain

        for tbl_name in ("validation_results", "silver_artifacts", "quality_metrics", "ml_normalized_features", "artifact_lineage"):
            t = pq.read_table(snap.local_snapshot_dir / f"{tbl_name}.parquet")
            pks = t.column("sample_pk").to_pylist()
            assert len(pks) == expected_n
            assert set(pks) == sample_pks  # strictly 1:1 with scoped samples, zero cross-version rows

        sil_tbl = pq.read_table(snap.local_snapshot_dir / "silver_artifacts.parquet")
        assert set(sil_tbl.column("preprocessing_version").to_pylist()) == {prep.version}
        assert set(sil_tbl.column("config_hash").to_pylist()) == {prep.config_hash}

        norm_tbl = pq.read_table(snap.local_snapshot_dir / "normalization_artifacts.parquet")
        assert norm_tbl.num_rows == len(expected_cats)
        assert set(norm_tbl.column("dataset_version").to_pylist()) == {dv}
        assert set(norm_tbl.column("preprocessing_version").to_pylist()) == {prep.version}

        tr_tbl = pq.read_table(snap.local_snapshot_dir / "training_ready_samples.parquet")
        ev_tbl = pq.read_table(snap.local_snapshot_dir / "evaluation_samples.parquet")
        assert tr_tbl.num_rows == 4 * len(expected_cats)  # 3 train + 1 val per category
        assert ev_tbl.num_rows == 2 * len(expected_cats)  # 2 test per category
        assert set(tr_tbl.column("dataset_version").to_pylist()) == {dv}
        assert set(ev_tbl.column("dataset_version").to_pylist()) == {dv}

    # 5. Cold-cache loader recovery from 1.0.0 vs 2.0.0 yields exact distinct depth/RGB values!
    cold = tmp_path / "cold_multi"
    ds_1 = VistaMultimodalDataset(
        snapshot_dir=snap_1_v1_clean.local_snapshot_dir,
        local_bronze_root=cold / "bronze",
        local_silver_root=cold / "silver",
        local_cache_dir=cold / "cache",
        partition="train",
        category="cable_gland",
        storage_backend=storage,
    )
    ds_2 = VistaMultimodalDataset(
        snapshot_dir=snap_2_v2.local_snapshot_dir,
        local_bronze_root=cold / "bronze",
        local_silver_root=cold / "silver",
        local_cache_dir=cold / "cache",
        partition="train",
        category="cable_gland",
        storage_backend=storage,
    )
    s1 = ds_1[0]
    s2 = ds_2[0]
    assert abs(float(np.nanmean(s2.depth)) - float(np.nanmean(s1.depth)) - 0.10) < 0.01

    # 6. Verify read_only_snapshot_session enforces read-only on SQLite
    with db.read_only_snapshot_session() as ro_sess:
        with pytest.raises(OperationalError):
            ro_sess.execute(
                text(
                    "INSERT INTO categories (name, material_type, source_url, archive_filename, approx_size_mb, created_at) "
                    "VALUES ('ro_blocked', 'x', '', '', 0, '2026-01-01')"
                )
            )
    db.engine.dispose()


@pytest.mark.postgres
def test_postgresql_repeatable_read_concurrent_writer_and_rollback(tmp_path: Path) -> None:
    """Real PostgreSQL REPEATABLE READ snapshot isolation under concurrent writes and extraction rollback."""
    pg_cfg = DatabaseConfig.load()
    admin_url = f"postgresql+psycopg://{pg_cfg.user}:{pg_cfg.password}@{pg_cfg.host}:{pg_cfg.port}/postgres"
    admin_engine = create_db_engine(DatabaseConfig(url_override=admin_url))
    test_db_name = f"vista_rr_test_{abs(hash(str(tmp_path))) % 1_000_000}"
    try:
        with admin_engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{test_db_name}"'))
            conn.execute(text(f'CREATE DATABASE "{test_db_name}"'))
    except Exception as exc:
        if os.environ.get("VISTA_REQUIRE_POSTGRES") == "1":
            pytest.fail(
                f"PostgreSQL is required (VISTA_REQUIRE_POSTGRES=1) at {pg_cfg.host}:{pg_cfg.port} "
                f"but connection failed: {exc}"
            )
        pytest.skip(f"Local PostgreSQL server not reachable at {pg_cfg.host}:{pg_cfg.port}: {exc}")

    test_pg_url = f"postgresql+psycopg://{pg_cfg.user}:{pg_cfg.password}@{pg_cfg.host}:{pg_cfg.port}/{test_db_name}"
    pg_engine = create_db_engine(DatabaseConfig(url_override=test_pg_url))
    try:
        init_db(pg_engine)
        db = DatabaseSessionManager(pg_engine)
        storage = LocalStorageBackend(tmp_path / "ws")
        prep = PreprocessingConfig(version="silver_v1", save_depth_preview_png=False)
        cfg = _make_cfg(tmp_path, db_url=test_pg_url, dataset_version="1.0.0", preprocessing=prep)

        with db.session() as sess:
            MetadataRepository(sess).start_pipeline_run("rr-test", "cable_gland", "1.0.0", "silver_v1", run_id="rr-1")

        arch = _build_versioned_archive(
            tmp_path, category="cable_gland", tag="pg1", seed_base=10, rgb_bias=0, z_offset=0.0
        )
        ing = ingest_category_to_bronze(
            cfg=cfg, storage=storage, db=db, category="cable_gland", run_id="rr-1", local_archive_override=arch
        )
        validate_category(cfg=cfg, storage=storage, db=db, category="cable_gland", category_root=ing.extracted_dir, run_id="rr-1")
        transform_category_to_silver(cfg=cfg, storage=storage, db=db, category="cable_gland", category_root=ing.extracted_dir, run_id="rr-1")
        extract_category_quality(cfg=cfg, db=db, category="cable_gland", category_root=ing.extracted_dir, run_id="rr-1")

        # 1. Verify PostgreSQL read_only_snapshot_session uses REPEATABLE READ + READ ONLY
        with db.read_only_snapshot_session() as ro_sess:
            iso = ro_sess.execute(text("SHOW transaction_isolation")).scalar_one()
            ro = ro_sess.execute(text("SHOW transaction_read_only")).scalar_one()
            assert iso.lower() == "repeatable read"
            assert ro.lower() == "on"

        # 2. Test rollback during extraction -> ZERO committed Gold snapshot
        def _abort_mid_extract(phase: str, _sess) -> None:
            if phase == "after_samples":
                raise RuntimeError("Simulated DB extraction error requiring rollback")

        with pytest.raises(RuntimeError, match="Simulated DB extraction error"):
            publish_gold_datasets(
                cfg=cfg, storage=storage, db=db, run_id="rr-1", _extraction_hook=_abort_mid_extract
            )
        with db.session() as sess:
            assert sess.execute(select(GoldSnapshot)).scalars().all() == []
        assert not (cfg.local_gold_dir / "mvtec_3d_ad" / "LATEST_SNAPSHOT.json").exists()

        # 3. Concurrent writer test: while publish_gold is inside REPEATABLE READ after reading `samples`,
        #    a separate PostgreSQL transaction commits a brand-new sample + silver artifact AND mutates
        #    an existing SilverArtifact status to 'FAILED'. The REPEATABLE READ export MUST NOT observe
        #    either concurrent mutation!
        concurrent_writer_committed = False

        def _concurrent_write_hook(phase: str, _sess) -> None:
            nonlocal concurrent_writer_committed
            if phase != "after_samples":
                return
            with db.session() as w_sess:
                repo = MetadataRepository(w_sess)
                new_s = repo.upsert_sample(
                    sample_key="1.0.0:cable_gland:train:good:999",
                    dataset_version="1.0.0",
                    category_name="cable_gland",
                    split="train",
                    defect_type="good",
                    is_anomalous_benchmark=False,
                    sample_id="999",
                    rgb_relpath="train/good/rgb/999.png",
                    xyz_relpath="train/good/xyz/999.tiff",
                    rgb_sha256="a" * 64,
                    xyz_sha256="b" * 64,
                )
                repo.upsert_validation_result(
                    sample_pk=new_s.sample_pk,
                    run_id="rr-1",
                    validation_version=VALIDATION_VERSION,
                    status="PASS",
                    rgb_present=True,
                    xyz_present=True,
                    rgb_decoded=True,
                    xyz_decoded=True,
                    spatial_aligned=True,
                )
                repo.upsert_silver_artifact(
                    sample_pk=new_s.sample_pk,
                    run_id="rr-1",
                    preprocessing_version=prep.version,
                    config_hash=prep.config_hash,
                    config_json="{}",
                    depth_relpath="silver/mvtec_3d_ad/silver_v1/cable_gland/train/good/999.npz",
                    depth_remote_uri="local://x#good/999.npz",
                    shard_relpath="silver/mvtec_3d_ad/silver_v1/cable_gland/shards/train.tar",
                    shard_member_path="good/999.npz",
                    depth_sha256="c" * 64,
                    depth_size_bytes=10,
                    valid_mask_relpath="silver/mvtec_3d_ad/silver_v1/cable_gland/train/good/999.npz",
                    valid_mask_sha256="c" * 64,
                    spatial_alignment_verified=True,
                    status="SUCCEEDED",
                )
                # Also mutate an existing SilverArtifact row to FAILED concurrently!
                first_sa = w_sess.execute(
                    select(SilverArtifact).order_by(SilverArtifact.artifact_id)
                ).scalars().first()
                assert first_sa is not None
                first_sa.status = "FAILED"
            concurrent_writer_committed = True

        snap = publish_gold_datasets(
            cfg=cfg, storage=storage, db=db, run_id="rr-1", _extraction_hook=_concurrent_write_hook
        )
        assert concurrent_writer_committed is True
        assert snap.status == "COMMITTED"

        # Exported snapshot MUST reflect the coherent pre-writer revision (6 samples, ALL 6 SUCCEEDED!)
        samples_tbl = pq.read_table(snap.local_snapshot_dir / "samples.parquet")
        val_tbl = pq.read_table(snap.local_snapshot_dir / "validation_results.parquet")
        sil_tbl = pq.read_table(snap.local_snapshot_dir / "silver_artifacts.parquet")
        tr_tbl = pq.read_table(snap.local_snapshot_dir / "training_ready_samples.parquet")
        ev_tbl = pq.read_table(snap.local_snapshot_dir / "evaluation_samples.parquet")

        assert samples_tbl.num_rows == 6
        assert val_tbl.num_rows == 6
        assert sil_tbl.num_rows == 6
        assert set(sil_tbl.column("status").to_pylist()) == {"SUCCEEDED"}
        assert set(sil_tbl.column("sample_pk").to_pylist()) == set(samples_tbl.column("sample_pk").to_pylist())
        assert tr_tbl.num_rows == 4
        assert ev_tbl.num_rows == 2

        # Confirm the concurrent writes REALLY DID commit in PostgreSQL (visible to a subsequent session!)
        with db.session() as check_sess:
            all_pks = check_sess.execute(select(Sample.sample_pk)).scalars().all()
            assert len(all_pks) == 7
            statuses = set(check_sess.execute(select(SilverArtifact.status)).scalars().all())
            assert "FAILED" in statuses
    finally:
        pg_engine.dispose()
        with admin_engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.execute(
                text(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    f"WHERE datname = '{test_db_name}' AND pid <> pg_backend_pid()"
                )
            )
            conn.execute(text(f'DROP DATABASE IF EXISTS "{test_db_name}"'))
        admin_engine.dispose()
