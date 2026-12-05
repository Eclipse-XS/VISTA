"""Tests for complete transformation versioning, config identity separation, migrations, and v1/v2/v3 compatibility."""

from __future__ import annotations

import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import func, select, text

from vista.analytics.duckdb_runner import run_dbt_build
from vista.analytics.gold_publisher import publish_gold_datasets
from vista.config import (
    DEFAULT_QUALITY_CONFIG_HASH,
    DEFAULT_VALIDATION_CONFIG_HASH,
    DatabaseConfig,
    QualityConfig,
    ValidationConfig,
    dependency_environment_fingerprint,
    source_dataset_fingerprint,
)
from vista.contracts import VistaMultimodalDataset, verify_snapshot_directory
from vista.contracts.schemas import (
    CONTRACT_VERSION,
    CONTRACT_VERSION_V2,
    GOLD_SCHEMAS_V1,
    GOLD_SCHEMAS_V2,
    LEGACY_CONTRACT_VERSION,
)
from vista.ingestion.ingestor import ingest_category_to_bronze
from vista.metadata.database import (
    SCHEMA_VERSION,
    DatabaseSessionManager,
    check_pre_migration,
    create_db_engine,
    init_db,
    verify_schema_migrations,
)
from vista.metadata.models import (
    NormalizationArtifact,
    QualityMetric,
    ValidationResult,
)
from vista.metadata.repository import MetadataRepository
from vista.preprocessing.processor import transform_category_to_silver
from vista.quality.extractor import extract_category_quality
from vista.storage import LocalStorageBackend, sha256_file
from vista.validation.validator import validate_category

from .test_snapshots_and_contracts import _setup_mini_pipeline


def test_meaningful_vs_irrelevant_config_identities_and_historical_coexistence(tmp_path: Path) -> None:
    """Meaningful validation/quality/foreground/normalizer changes create distinct versions without mutating history."""
    cfg_base, storage, db, cat_root = _setup_mini_pipeline(tmp_path)
    snap_base = publish_gold_datasets(cfg=cfg_base, storage=storage, db=db, run_id="r1")

    # 1. Irrelevant runtime changes MUST NOT alter config hashes or snapshot identity
    cfg_irrelevant = replace(
        cfg_base,
        preprocessing=replace(
            cfg_base.preprocessing,
            batch_size=128,
            cleanup_local_bronze_after_silver=True,
        ),
        max_local_cache_gb=12.0,
        min_free_disk_gb=0.5,
        mlflow_experiment="different-exp-name",
    )
    assert cfg_irrelevant.validation.config_hash == cfg_base.validation.config_hash
    assert cfg_irrelevant.preprocessing.config_hash == cfg_base.preprocessing.config_hash
    assert cfg_irrelevant.quality.config_hash == cfg_base.quality.config_hash
    snap_irrelevant = publish_gold_datasets(cfg=cfg_irrelevant, storage=storage, db=db, run_id="r1")
    assert snap_irrelevant.snapshot_id == snap_base.snapshot_id
    assert snap_irrelevant.data_content_digest == snap_base.data_content_digest
    assert snap_irrelevant.reused_existing is True

    # 2. Validation threshold change -> distinct validation_config_hash, preserves old rows, new snapshot!
    cfg_val_strict = replace(
        cfg_base,
        validation=ValidationConfig(min_valid_3d_ratio_warn=0.99, near_duplicate_dhash_distance=0),
    )
    assert cfg_val_strict.validation.config_hash != cfg_base.validation.config_hash
    validate_category(cfg=cfg_val_strict, storage=storage, db=db, category="cable_gland", category_root=cat_root, run_id="r1")
    snap_val_strict = publish_gold_datasets(cfg=cfg_val_strict, storage=storage, db=db, run_id="r1")
    assert snap_val_strict.snapshot_id != snap_base.snapshot_id

    with db.session() as sess:
        val_total = sess.execute(select(func.count(ValidationResult.validation_id))).scalar_one()
        val_hashes = set(sess.execute(select(ValidationResult.validation_config_hash)).scalars().all())
        assert val_total == 12  # 6 historical + 6 new version coexisting!
        assert val_hashes == {cfg_base.validation.config_hash, cfg_val_strict.validation.config_hash}

    # 3. Quality threshold change -> distinct quality_config_hash + new immutable NormalizationArtifact!
    cfg_qual_alt = replace(
        cfg_base,
        quality=QualityConfig(underexposed_threshold=25, overexposed_threshold=220, outlier_robust_z_threshold=2.5),
    )
    assert cfg_qual_alt.quality.config_hash != cfg_base.quality.config_hash
    extract_category_quality(cfg=cfg_qual_alt, db=db, category="cable_gland", category_root=cat_root, run_id="r1")
    snap_qual_alt = publish_gold_datasets(cfg=cfg_qual_alt, storage=storage, db=db, run_id="r1")
    assert snap_qual_alt.snapshot_id != snap_base.snapshot_id

    # 4. Foreground algorithm change -> distinct fg_method_version + new QualityMetric & NormalizationArtifact!
    cfg_fg_v2 = replace(
        cfg_base,
        quality=QualityConfig(fg_method_version="fg_otsu_holefill_lcc_v2"),
    )
    assert cfg_fg_v2.quality.config_hash != cfg_base.quality.config_hash
    extract_category_quality(cfg=cfg_fg_v2, db=db, category="cable_gland", category_root=cat_root, run_id="r1")
    snap_fg_v2 = publish_gold_datasets(cfg=cfg_fg_v2, storage=storage, db=db, run_id="r1")
    assert snap_fg_v2.snapshot_id != snap_base.snapshot_id
    assert snap_fg_v2.snapshot_id != snap_qual_alt.snapshot_id

    # 5. Normalizer version change -> new immutable NormalizationArtifact!
    cfg_norm_v2 = replace(
        cfg_base,
        quality=QualityConfig(norm_version="norm_v2"),
    )
    extract_category_quality(cfg=cfg_norm_v2, db=db, category="cable_gland", category_root=cat_root, run_id="r1")
    snap_norm_v2 = publish_gold_datasets(cfg=cfg_norm_v2, storage=storage, db=db, run_id="r1")
    assert snap_norm_v2.snapshot_id != snap_base.snapshot_id

    # Verify all historical QualityMetric and NormalizationArtifact versions coexist cleanly
    with db.session() as sess:
        qm_total = sess.execute(select(func.count(QualityMetric.metric_id))).scalar_one()
        na_total = sess.execute(select(func.count(NormalizationArtifact.norm_artifact_id))).scalar_one()
        assert qm_total == 24  # 6 samples x 4 distinct quality configs (base, qual_alt, fg_v2, norm_v2)
        assert na_total == 4

    # 6. Verify all 14 required provenance fields in manifest.json and GoldSnapshot row
    manifest = json.loads((snap_fg_v2.local_snapshot_dir / "manifest.json").read_text(encoding="utf-8"))
    prov = manifest["provenance"]
    required_keys = {
        "source_dataset_fingerprint",
        "validation_rules_version",
        "validation_config_hash",
        "preprocessing_version",
        "preprocessing_config_hash",
        "quality_extractor_version",
        "quality_config_hash",
        "foreground_strategy_version",
        "normalization_version",
        "normalization_params_sha256",
        "train_manifest_sha256",
        "gold_contract_version",
        "code_revision",
        "dependency_environment_fingerprint",
    }
    assert required_keys.issubset(set(prov.keys()))
    assert prov["foreground_strategy_version"] == "fg_otsu_holefill_lcc_v2"
    assert prov["gold_contract_version"] == CONTRACT_VERSION
    assert len(prov["source_dataset_fingerprint"]) == 64
    assert len(prov["dependency_environment_fingerprint"]) == 64

    with db.session() as sess:
        gs = MetadataRepository(sess).get_snapshot(snap_fg_v2.snapshot_id)
        assert gs is not None
        assert gs.fg_method_version == "fg_otsu_holefill_lcc_v2"
        assert gs.quality_config_hash == cfg_fg_v2.quality.config_hash
        assert gs.validation_config_hash == cfg_fg_v2.validation.config_hash
        assert gs.contract_version == CONTRACT_VERSION

    # 7. Source fingerprint changes deterministically when archive checksum changes
    fp1 = source_dataset_fingerprint([{"category_name": "a", "dataset_version": "1.0.0", "archive_filename": "a.tar.xz", "sha256": "1" * 64, "size_bytes": 100}])
    fp2 = source_dataset_fingerprint([{"category_name": "a", "dataset_version": "1.0.0", "archive_filename": "a.tar.xz", "sha256": "2" * 64, "size_bytes": 100}])
    assert fp1 != fp2
    dep_fp_a, _ = dependency_environment_fingerprint()
    dep_fp_b, _ = dependency_environment_fingerprint()
    assert dep_fp_a == dep_fp_b and len(dep_fp_a) == 64

    # 8. Original baseline snapshot remains 100% verifiable and unchanged!
    assert verify_snapshot_directory(snap_base.local_snapshot_dir).manifest_sha256 == snap_base.manifest_sha256
    db.engine.dispose()


def test_contracts_v1_v2_v3_backward_compatibility_with_loader_and_dbt(tmp_path: Path) -> None:
    """Existing contracts_v1 and contracts_v2 snapshots remain verifiable, loadable, and dbt-buildable alongside v3."""
    cfg, storage, db, _ = _setup_mini_pipeline(tmp_path)
    snap_v3 = publish_gold_datasets(cfg=cfg, storage=storage, db=db, run_id="r1")
    assert verify_snapshot_directory(snap_v3.local_snapshot_dir).verified_tables == 12

    # Downgrade copies to genuine contracts_v2 and contracts_v1 directories
    for ver_tag, target_schemas, drop_silver_shards in (
        (CONTRACT_VERSION_V2, GOLD_SCHEMAS_V2, False),
        (LEGACY_CONTRACT_VERSION, GOLD_SCHEMAS_V1, True),
    ):
        legacy_dir = tmp_path / f"snap_{ver_tag}"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        manifest = json.loads((snap_v3.local_snapshot_dir / "manifest.json").read_text(encoding="utf-8"))
        manifest["contract_version"] = ver_tag
        if drop_silver_shards:
            manifest.pop("silver_shards", None)
        for tname, schema in target_schemas.items():
            tbl = pq.read_table(snap_v3.local_snapshot_dir / f"{tname}.parquet")
            downgraded = pa.Table.from_pydict(
                {f.name: tbl.column(f.name).to_pylist() for f in schema},
                schema=schema,
            )
            out_pq = legacy_dir / f"{tname}.parquet"
            pq.write_table(downgraded, out_pq)
            manifest["artifacts"][tname]["sha256"] = sha256_file(out_pq)
            manifest["artifacts"][tname]["size_bytes"] = out_pq.stat().st_size
        shutil.copy2(snap_v3.local_snapshot_dir / "schemas.json", legacy_dir / "schemas.json")
        (legacy_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

        # 1. Contract verification succeeds
        ver = verify_snapshot_directory(legacy_dir)
        assert ver.verified_tables == 12

        # 2. ML Loader reads legacy snapshot cleanly
        ds = VistaMultimodalDataset(
            snapshot_dir=legacy_dir,
            local_bronze_root=cfg.local_bronze_dir,
            local_silver_root=cfg.local_silver_dir,
            partition="train",
        )
        assert len(ds) == 3
        s0 = ds[0]
        assert s0.rgb.shape == (32, 32, 3)

        # 3. dbt build succeeds cleanly on v1 AND v2 AND v3!
        dbt_res = run_dbt_build(cfg, snapshot_dir=legacy_dir)
        assert dbt_res["returncode"] == 0

    # Also verify any real live committed snapshots in repo workspace remain 100% intact
    live_snaps_root = cfg.project_root / "data" / "gold" / "mvtec_3d_ad" / "snapshots"
    if live_snaps_root.is_dir():
        for snap_dir in sorted(p for p in live_snaps_root.iterdir() if p.is_dir()):
            if (snap_dir / "manifest.json").is_file():
                ver = verify_snapshot_directory(snap_dir)
                assert ver.status == "COMMITTED"
                assert ver.verified_tables == 12
    db.engine.dispose()


@pytest.mark.postgres
def test_postgresql_populated_versioning_migration_and_constraint_enforcement(tmp_path: Path) -> None:
    """Migrate a populated legacy PostgreSQL schema to SCHEMA_VERSION preserving all rows and enforcing new constraints."""
    pg_cfg = DatabaseConfig.load()
    admin_url = f"postgresql+psycopg://{pg_cfg.user}:{pg_cfg.password}@{pg_cfg.host}:{pg_cfg.port}/postgres"
    admin_engine = create_db_engine(DatabaseConfig(url_override=admin_url))
    test_db_name = f"vista_mig_test_{abs(hash(str(tmp_path))) % 1_000_000}"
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
        # 1. Initialize & populate realistic rows, then downgrade constraints & drop new columns to simulate pre-002 DB
        init_db(pg_engine)
        db = DatabaseSessionManager(pg_engine)
        cfg_sq, _, _, cat_root = _setup_mini_pipeline(tmp_path / "seed_src")
        cfg_pg = replace(
            cfg_sq,
            database=DatabaseConfig(url_override=test_pg_url),
            storage=replace(
                cfg_sq.storage,
                root=str(tmp_path / "pg_ws"),
                local_cache_dir=tmp_path / "pg_cache",
                local_data_dir=tmp_path / "pg_data",
            ),
        )
        storage_pg = LocalStorageBackend(Path(cfg_pg.storage.root))
        archive_path = tmp_path / "seed_src" / "cable_gland.tar.xz"
        with db.session() as sess:
            MetadataRepository(sess).start_pipeline_run("mig", "cable_gland", "1.0.0", "silver_v1", run_id="m1")
        ing = ingest_category_to_bronze(
            cfg=cfg_pg, storage=storage_pg, db=db, category="cable_gland", run_id="m1", local_archive_override=archive_path
        )
        validate_category(cfg=cfg_pg, storage=storage_pg, db=db, category="cable_gland", category_root=ing.extracted_dir, run_id="m1")
        transform_category_to_silver(cfg=cfg_pg, storage=storage_pg, db=db, category="cable_gland", category_root=ing.extracted_dir, run_id="m1")
        extract_category_quality(cfg=cfg_pg, db=db, category="cable_gland", category_root=ing.extracted_dir, run_id="m1")

        # Simulate legacy pre-002 PostgreSQL schema (old unique constraints, no schema_migrations, no new columns)
        with pg_engine.begin() as conn:
            conn.execute(text("DROP TABLE IF EXISTS schema_migrations"))
            conn.execute(text("ALTER TABLE validation_results DROP CONSTRAINT IF EXISTS uq_validation_sample_ver_cfg"))
            conn.execute(text("ALTER TABLE validation_results DROP COLUMN IF EXISTS validation_config_hash"))
            conn.execute(text("ALTER TABLE validation_results DROP COLUMN IF EXISTS validation_config_json"))
            conn.execute(text("ALTER TABLE validation_results ADD CONSTRAINT uq_validation_sample_version UNIQUE (sample_pk, validation_version)"))
            conn.execute(text("ALTER TABLE quality_metrics DROP CONSTRAINT IF EXISTS uq_quality_sample_ver_cfg"))
            conn.execute(text("ALTER TABLE quality_metrics DROP COLUMN IF EXISTS quality_extractor_version"))
            conn.execute(text("ALTER TABLE quality_metrics DROP COLUMN IF EXISTS quality_config_hash"))
            conn.execute(text("ALTER TABLE quality_metrics DROP COLUMN IF EXISTS quality_config_json"))
            conn.execute(text("ALTER TABLE quality_metrics ADD CONSTRAINT uq_quality_sample_ver UNIQUE (sample_pk, preprocessing_version, config_hash)"))
            conn.execute(text("ALTER TABLE normalization_artifacts DROP COLUMN IF EXISTS quality_extractor_version"))
            conn.execute(text("ALTER TABLE normalization_artifacts DROP COLUMN IF EXISTS quality_config_hash"))
            conn.execute(text("ALTER TABLE normalization_artifacts DROP COLUMN IF EXISTS fg_method_version"))

        # 2. Pre-migration check detects pending migrations & populated rows
        pre = check_pre_migration(pg_engine)
        assert SCHEMA_VERSION in pre["pending_migrations"]
        assert pre["row_counts"]["validation_results"] == 6
        assert pre["row_counts"]["quality_metrics"] == 6

        # 3. Apply idempotent migration TWICE and verify post-migration state
        with ThreadPoolExecutor(max_workers=2) as workers:
            list(workers.map(init_db, (pg_engine, pg_engine)))
        init_db(pg_engine)
        post = verify_schema_migrations(pg_engine)
        assert post["ok"] is True
        assert post["schema_version"] == SCHEMA_VERSION
        with pg_engine.begin() as conn:
            conn.execute(text("ALTER TABLE gold_exports DROP CONSTRAINT uq_gold_export_snapshot_table"))
            conn.execute(text(
                "INSERT INTO gold_exports(snapshot_id,dataset_version,table_name,row_count,schema_json,"
                "local_path,remote_uri,sha256,size_bytes,exported_at) "
                "SELECT 'duplicate','1.0.0','samples',0,'{}','','','digest',0,now() "
                "FROM generate_series(1,2)"
            ))
        with pytest.raises(RuntimeError, match="missing UNIQUE"):
            verify_schema_migrations(pg_engine)
        with pytest.raises(RuntimeError, match="duplicate non-null"):
            init_db(pg_engine)
        with pg_engine.begin() as conn:
            assert conn.execute(text("SELECT count(*) FROM gold_exports")).scalar_one() == 2
            conn.execute(text("DELETE FROM gold_exports WHERE snapshot_id='duplicate'"))
        init_db(pg_engine)
        with pg_engine.begin() as conn:
            conn.execute(text("UPDATE schema_migrations SET checksum='changed' WHERE migration_id=:id"),
                         {"id": SCHEMA_VERSION})
        with pytest.raises(RuntimeError, match="missing_or_changed_migrations"):
            verify_schema_migrations(pg_engine)
        with pg_engine.begin() as conn:
            conn.execute(text("DELETE FROM schema_migrations WHERE migration_id=:id"), {"id": SCHEMA_VERSION})
        init_db(pg_engine)

        # Verify all historical rows preserved & backfilled with exact v1 default hashes
        with db.session() as sess:
            v_rows = sess.execute(select(ValidationResult)).scalars().all()
            q_rows = sess.execute(select(QualityMetric)).scalars().all()
            assert len(v_rows) == 6
            assert all(r.validation_config_hash == DEFAULT_VALIDATION_CONFIG_HASH for r in v_rows)
            assert len(q_rows) == 6
            assert all(r.quality_config_hash == DEFAULT_QUALITY_CONFIG_HASH for r in q_rows)

        # 4. Verify new PostgreSQL constraints allow coexisting config hashes for the same sample_pk!
        cfg_alt = replace(
            cfg_pg,
            validation=ValidationConfig(min_valid_3d_ratio_warn=0.80),
            quality=QualityConfig(fg_method_version="fg_otsu_holefill_lcc_v2"),
        )
        validate_category(cfg=cfg_alt, storage=storage_pg, db=db, category="cable_gland", category_root=ing.extracted_dir, run_id="m1")
        extract_category_quality(cfg=cfg_alt, db=db, category="cable_gland", category_root=ing.extracted_dir, run_id="m1")
        with db.session() as sess:
            assert sess.execute(select(func.count(ValidationResult.validation_id))).scalar_one() == 12
            assert sess.execute(select(func.count(QualityMetric.metric_id))).scalar_one() == 12
            assert sess.execute(select(func.count(NormalizationArtifact.norm_artifact_id))).scalar_one() == 2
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
