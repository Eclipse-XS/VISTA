"""Historical analytical reproducibility tests: Snapshot A -> Snapshot B -> Rebuilt Snapshot A."""

from __future__ import annotations

import json
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile

from vista.analytics.duckdb_runner import (
    OPERATIONAL_TELEMETRY_SQL_FILES,
    execute_analytical_sql_suite,
    run_dbt_build,
)
from vista.analytics.gold_publisher import (
    export_operational_telemetry,
    publish_gold_datasets,
    resolve_snapshot_dir,
)
from vista.analytics.reports import generate_eda_figures_and_reports
from vista.config import (
    CategorySpec,
    DatabaseConfig,
    PreprocessingConfig,
    QualityConfig,
    StorageConfig,
    ValidationConfig,
    VistaConfig,
)
from vista.contracts import verify_snapshot_directory
from vista.ingestion.ingestor import ingest_category_to_bronze
from vista.metadata.database import DatabaseSessionManager, create_db_engine, init_db
from vista.metadata.repository import MetadataRepository
from vista.preprocessing.processor import transform_category_to_silver
from vista.quality.extractor import extract_category_quality
from vista.storage import LocalStorageBackend, sha256_file
from vista.validation.validator import validate_category


def _make_archive(root: Path, *, category: str, seed_base: int, z_shift: float = 0.0) -> Path:
    src = root / f"src_{category}_{seed_base}" / category
    h, w = 28, 28
    specs = [
        ("train", "good", "000", False),
        ("train", "good", "001", False),
        ("train", "good", "002", False),
        ("validation", "good", "000", False),
        ("test", "good", "000", False),
        ("test", "hole", "000", True),
    ]
    for idx, (split, defect, sid, is_defect) in enumerate(specs):
        rng = np.random.default_rng(seed_base + idx)
        rgb = np.full((h, w, 3), 20, dtype=np.uint8)
        rgb[5:23, 5:23] = rng.integers(90, 195, size=(18, 18, 3), dtype=np.uint8)
        rgb_path = src / split / defect / "rgb" / f"{sid}.png"
        rgb_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(rgb_path), rgb)

        yy, xx = np.meshgrid(
            np.linspace(-0.04, 0.04, h, dtype=np.float32),
            np.linspace(-0.04, 0.04, w, dtype=np.float32),
            indexing="ij",
        )
        z = np.full((h, w), 0.60 + z_shift + 0.001 * idx, dtype=np.float32)
        z[6:22, 6:22] = 0.56 + z_shift + rng.normal(0.0, 0.0004, size=(16, 16)).astype(np.float32)
        z[:2, :] = 0.0
        xyz = np.stack([xx, yy, z], axis=-1)
        xyz_path = src / split / defect / "xyz" / f"{sid}.tiff"
        xyz_path.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(str(xyz_path), xyz, photometric="rgb")

        if split == "test":
            gt = np.zeros((h, w), dtype=np.uint8)
            if is_defect:
                gt[10:18, 10:18] = 255
            gt_path = src / split / defect / "gt" / f"{sid}.png"
            gt_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(gt_path), gt)

    archive = root / f"{category}_{seed_base}.tar.xz"
    with tarfile.open(archive, "w:xz") as tf:
        tf.add(src, arcname=category)
    return archive


def _make_cfg(
    tmp_path: Path,
    *,
    db_url: str,
    preprocessing: PreprocessingConfig,
    quality: QualityConfig | None = None,
) -> VistaConfig:
    ws = tmp_path / "remote_ws"
    return VistaConfig(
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
            root=str(ws),
            local_cache_dir=tmp_path / "cache",
            local_data_dir=tmp_path / "data",
        ),
        database=DatabaseConfig(url_override=db_url),
        validation=ValidationConfig(),
        preprocessing=preprocessing,
        quality=quality or QualityConfig(),
        categories={
            "cable_gland": CategorySpec("cable_gland", "https://example.invalid/cg.tar.xz", "cable_gland.tar.xz", 1, "industrial"),
            "cookie": CategorySpec("cookie", "https://example.invalid/ck.tar.xz", "cookie.tar.xz", 1, "organic"),
        },
    )


def _snapshot_tree_hashes(snap_dir: Path) -> dict[str, str]:
    return {
        p.relative_to(snap_dir).as_posix(): sha256_file(p)
        for p in sorted(snap_dir.rglob("*"))
        if p.is_file()
    }


def test_historical_snapshot_analytics_reproducibility_a_to_b_to_rebuilt_a(tmp_path: Path) -> None:
    """Snapshot A -> Snapshot B (different config & newer telemetry) -> Rebuilt A reproduces Domain A identically and attributes Domain B telemetry cutoffs."""
    db_url = f"sqlite:///{(tmp_path / 'meta.sqlite').as_posix()}"
    storage = LocalStorageBackend(tmp_path / "remote_ws")
    prep_a = PreprocessingConfig(version="silver_v1", save_depth_preview_png=False)
    prep_b = PreprocessingConfig(version="silver_v2", normal_max_step_meters=0.05, save_depth_preview_png=False)

    cfg_a = _make_cfg(tmp_path, db_url=db_url, preprocessing=prep_a)
    engine = create_db_engine(cfg_a.database)
    init_db(engine)
    db = DatabaseSessionManager(engine)

    # 1. Build & publish Snapshot A (cable_gland, silver_v1) + initial telemetry T1
    with db.session() as sess:
        repo = MetadataRepository(sess)
        repo.start_pipeline_run("ana-run-a", "cable_gland", "1.0.0", "silver_v1", run_id="run-a")
        st = repo.start_stage_run("run-a", "ingest", "cable_gland")
        repo.finish_stage_run(st.stage_run_id, "SUCCEEDED", items_processed=6)
        repo.finish_pipeline_run("run-a", "SUCCEEDED")

    arch_cg = _make_archive(tmp_path, category="cable_gland", seed_base=10)
    ing_a = ingest_category_to_bronze(
        cfg=cfg_a, storage=storage, db=db, category="cable_gland", run_id="run-a", local_archive_override=arch_cg
    )
    validate_category(cfg=cfg_a, storage=storage, db=db, category="cable_gland", category_root=ing_a.extracted_dir, run_id="run-a")
    transform_category_to_silver(cfg=cfg_a, storage=storage, db=db, category="cable_gland", category_root=ing_a.extracted_dir, run_id="run-a")
    extract_category_quality(cfg=cfg_a, db=db, category="cable_gland", category_root=ing_a.extracted_dir, run_id="run-a")
    snap_a = publish_gold_datasets(cfg=cfg_a, storage=storage, db=db, run_id="run-a")
    snap_a_hashes_before = _snapshot_tree_hashes(snap_a.local_snapshot_dir)

    tel_t1 = export_operational_telemetry(cfg=cfg_a, db=db, out_dir=tmp_path / "telemetry_t1")
    dbt_a1 = run_dbt_build(cfg_a, snapshot_id=snap_a.snapshot_id, telemetry_dir=Path(tel_t1["telemetry_dir"]))
    sql_a1 = execute_analytical_sql_suite(cfg_a, db_path=Path(dbt_a1["duckdb_path"]))
    out_a1 = generate_eda_figures_and_reports(
        cfg_a,
        sql_a1,
        snapshot_id=snap_a.snapshot_id,
        snapshot_dir=Path(dbt_a1["snapshot_dir"]),
        manifest_sha256=dbt_a1["manifest_sha256"],
        telemetry_meta=tel_t1,
        db_path=Path(dbt_a1["duckdb_path"]),
        output_reports_dir=tmp_path / "reports_a1",
        output_figures_dir=tmp_path / "figures_a1",
    )
    mf_a1 = json.loads(Path(out_a1["analytical_run_manifest"]).read_text(encoding="utf-8"))

    # Verify required run-identity fields on run manifest A1
    for req_key in (
        "gold_snapshot_id",
        "gold_manifest_sha256",
        "telemetry_snapshot_or_cutoff",
        "dbt_project_revision",
        "analytical_sql_revision",
        "report_generator_revision",
        "execution_environment",
        "generated_at",
        "domain_a_immutable_dataset_analytics",
        "domain_b_mutable_operational_telemetry",
    ):
        assert req_key in mf_a1
    assert mf_a1["gold_snapshot_id"] == snap_a.snapshot_id
    assert mf_a1["gold_manifest_sha256"] == snap_a.manifest_sha256
    assert mf_a1["domain_a_immutable_dataset_analytics"]["total_samples"] == 6
    assert set(mf_a1["domain_b_mutable_operational_telemetry"]["sql_files"]) == set(OPERATIONAL_TELEMETRY_SQL_FILES)

    # 2. Publish distinct Snapshot B (adds `cookie`, uses `silver_v2`, adds more operational runs -> telemetry T2)
    time.sleep(0.05)  # distinct telemetry cutoff timestamp
    cfg_b = _make_cfg(tmp_path, db_url=db_url, preprocessing=prep_b)
    with db.session() as sess:
        repo = MetadataRepository(sess)
        repo.start_pipeline_run("ana-run-b", "cookie", "1.0.0", "silver_v2", run_id="run-b")
        st1 = repo.start_stage_run("run-b", "ingest", "cookie")
        repo.finish_stage_run(st1.stage_run_id, "FAILED", error_message="simulated retry")
        st2 = repo.start_stage_run("run-b", "ingest", "cookie")
        repo.finish_stage_run(st2.stage_run_id, "SUCCEEDED", items_processed=6)
        repo.finish_pipeline_run("run-b", "SUCCEEDED")

    arch_ck = _make_archive(tmp_path, category="cookie", seed_base=90, z_shift=0.05)
    ing_b = ingest_category_to_bronze(
        cfg=cfg_b, storage=storage, db=db, category="cookie", run_id="run-b", local_archive_override=arch_ck
    )
    validate_category(cfg=cfg_b, storage=storage, db=db, category="cookie", category_root=ing_b.extracted_dir, run_id="run-b")
    transform_category_to_silver(cfg=cfg_b, storage=storage, db=db, category="cable_gland", category_root=ing_a.extracted_dir, run_id="run-b")
    extract_category_quality(cfg=cfg_b, db=db, category="cable_gland", category_root=ing_a.extracted_dir, run_id="run-b")
    transform_category_to_silver(cfg=cfg_b, storage=storage, db=db, category="cookie", category_root=ing_b.extracted_dir, run_id="run-b")
    extract_category_quality(cfg=cfg_b, db=db, category="cookie", category_root=ing_b.extracted_dir, run_id="run-b")
    snap_b = publish_gold_datasets(cfg=cfg_b, storage=storage, db=db, run_id="run-b")
    assert snap_b.snapshot_id != snap_a.snapshot_id

    # LATEST_SNAPSHOT.json now points to Snapshot B
    tel_t2 = export_operational_telemetry(cfg=cfg_b, db=db, out_dir=tmp_path / "telemetry_t2")
    assert tel_t2["telemetry_cutoff_utc"] != tel_t1["telemetry_cutoff_utc"]

    dbt_b = run_dbt_build(cfg_b, telemetry_dir=Path(tel_t2["telemetry_dir"]))
    assert dbt_b["snapshot_id"] == snap_b.snapshot_id
    sql_b = execute_analytical_sql_suite(cfg_b, db_path=Path(dbt_b["duckdb_path"]))
    out_b = generate_eda_figures_and_reports(
        cfg_b,
        sql_b,
        snapshot_id=dbt_b["snapshot_id"],
        snapshot_dir=Path(dbt_b["snapshot_dir"]),
        manifest_sha256=dbt_b["manifest_sha256"],
        telemetry_meta=tel_t2,
        db_path=Path(dbt_b["duckdb_path"]),
        output_reports_dir=tmp_path / "reports_b",
        output_figures_dir=tmp_path / "figures_b",
    )
    mf_b = json.loads(Path(out_b["analytical_run_manifest"]).read_text(encoding="utf-8"))
    assert mf_b["domain_a_immutable_dataset_analytics"]["total_samples"] == 12
    assert mf_b["domain_a_immutable_dataset_analytics"]["dataset_metrics_sha256"] != mf_a1["domain_a_immutable_dataset_analytics"]["dataset_metrics_sha256"]

    # 3. Rebuild Snapshot A using LIVE cfg_b (silver_v2!) and NEWER telemetry T2:
    #    - Must NOT silently substitute Snapshot B
    #    - Must NOT be poisoned by cfg_b.preprocessing (`silver_v2`)
    #    - Domain A immutable dataset metrics MUST match A1 100% identically!
    #    - Domain B mutable operational telemetry MUST reflect newer cutoff T2 and differ from T1!
    dbt_a2 = run_dbt_build(cfg_b, snapshot_id=snap_a.snapshot_id, telemetry_dir=Path(tel_t2["telemetry_dir"]))
    assert dbt_a2["snapshot_id"] == snap_a.snapshot_id
    assert Path(dbt_a2["duckdb_path"]) != Path(dbt_b["duckdb_path"])  # isolated historical DuckDB!
    sql_a2 = execute_analytical_sql_suite(cfg_b, db_path=Path(dbt_a2["duckdb_path"]))
    out_a2 = generate_eda_figures_and_reports(
        cfg_b,
        sql_a2,
        snapshot_id=snap_a.snapshot_id,
        snapshot_dir=Path(dbt_a2["snapshot_dir"]),
        manifest_sha256=dbt_a2["manifest_sha256"],
        telemetry_meta=tel_t2,
        db_path=Path(dbt_a2["duckdb_path"]),
        output_reports_dir=tmp_path / "reports_a2",
        output_figures_dir=tmp_path / "figures_a2",
    )
    mf_a2 = json.loads(Path(out_a2["analytical_run_manifest"]).read_text(encoding="utf-8"))

    # Domain A: 100% IDENTICAL across A1 and rebuilt A2!
    assert mf_a2["gold_snapshot_id"] == snap_a.snapshot_id
    assert mf_a2["gold_manifest_sha256"] == snap_a.manifest_sha256
    assert mf_a2["preprocessing_version"] == "silver_v1"  # came from Snapshot A manifest, NOT live cfg_b!
    assert mf_a2["domain_a_immutable_dataset_analytics"]["total_samples"] == 6
    assert (
        mf_a2["domain_a_immutable_dataset_analytics"]["dataset_metrics_sha256"]
        == mf_a1["domain_a_immutable_dataset_analytics"]["dataset_metrics_sha256"]
    )
    assert (
        mf_a2["domain_a_immutable_dataset_analytics"]["query_digests"]
        == mf_a1["domain_a_immutable_dataset_analytics"]["query_digests"]
    )

    # Domain B: Explicitly attributed to T2 cutoff and distinct from T1!
    assert mf_a2["domain_b_mutable_operational_telemetry"]["telemetry_cutoff_utc"] == tel_t2["telemetry_cutoff_utc"]
    assert mf_a1["domain_b_mutable_operational_telemetry"]["telemetry_cutoff_utc"] == tel_t1["telemetry_cutoff_utc"]
    assert (
        mf_a2["domain_b_mutable_operational_telemetry"]["telemetry_metrics_sha256"]
        != mf_a1["domain_b_mutable_operational_telemetry"]["telemetry_metrics_sha256"]
    )

    # Rebuilding A with original telemetry T1 reproduces BOTH Domain A AND Domain B digests!
    dbt_a3 = run_dbt_build(cfg_b, snapshot_id=snap_a.snapshot_id, telemetry_dir=Path(tel_t1["telemetry_dir"]))
    sql_a3 = execute_analytical_sql_suite(cfg_b, db_path=Path(dbt_a3["duckdb_path"]))
    out_a3 = generate_eda_figures_and_reports(
        cfg_b,
        sql_a3,
        snapshot_id=snap_a.snapshot_id,
        snapshot_dir=Path(dbt_a3["snapshot_dir"]),
        manifest_sha256=dbt_a3["manifest_sha256"],
        telemetry_meta=tel_t1,
        db_path=Path(dbt_a3["duckdb_path"]),
        output_reports_dir=tmp_path / "reports_a3",
        output_figures_dir=tmp_path / "figures_a3",
    )
    mf_a3 = json.loads(Path(out_a3["analytical_run_manifest"]).read_text(encoding="utf-8"))
    assert (
        mf_a3["domain_a_immutable_dataset_analytics"]["dataset_metrics_sha256"]
        == mf_a1["domain_a_immutable_dataset_analytics"]["dataset_metrics_sha256"]
    )
    assert (
        mf_a3["domain_b_mutable_operational_telemetry"]["telemetry_metrics_sha256"]
        == mf_a1["domain_b_mutable_operational_telemetry"]["telemetry_metrics_sha256"]
    )

    # 4. Source Snapshot A was NEVER mutated byte-for-byte
    assert _snapshot_tree_hashes(snap_a.local_snapshot_dir) == snap_a_hashes_before
    assert verify_snapshot_directory(snap_a.local_snapshot_dir).manifest_sha256 == snap_a.manifest_sha256

    # 5. Requesting a nonexistent snapshot_id MUST fail closed (never silently fall back to Snapshot B)
    with pytest.raises(FileNotFoundError, match="refusing to fall back"):
        resolve_snapshot_dir(cfg_b, snapshot_id="snap_does_not_exist_999")
    with pytest.raises(FileNotFoundError, match="refusing to fall back"):
        run_dbt_build(cfg_b, snapshot_id="snap_does_not_exist_999")

    # 6. Generated EDA report embeds exact snapshot ID and analytical code revisions
    eda_text = Path(out_a2["eda_report"]).read_text(encoding="utf-8")
    assert snap_a.snapshot_id in eda_text
    assert mf_a2["dbt_project_revision"][:16] in eda_text
    assert mf_a2["analytical_sql_revision"][:16] in eda_text
    assert tel_t2["telemetry_cutoff_utc"] in eda_text

    print(
        json.dumps(
            {
                "snapshot_a_id": snap_a.snapshot_id,
                "snapshot_b_id": snap_b.snapshot_id,
                "a1_dataset_metrics_sha256": mf_a1["domain_a_immutable_dataset_analytics"]["dataset_metrics_sha256"],
                "b_dataset_metrics_sha256": mf_b["domain_a_immutable_dataset_analytics"]["dataset_metrics_sha256"],
                "a2_rebuilt_with_t2_dataset_metrics_sha256": mf_a2["domain_a_immutable_dataset_analytics"]["dataset_metrics_sha256"],
                "a3_rebuilt_with_t1_dataset_metrics_sha256": mf_a3["domain_a_immutable_dataset_analytics"]["dataset_metrics_sha256"],
                "a1_telemetry_cutoff": tel_t1["telemetry_cutoff_utc"],
                "a2_telemetry_cutoff": tel_t2["telemetry_cutoff_utc"],
                "a1_telemetry_metrics_sha256": mf_a1["domain_b_mutable_operational_telemetry"]["telemetry_metrics_sha256"],
                "a2_telemetry_metrics_sha256": mf_a2["domain_b_mutable_operational_telemetry"]["telemetry_metrics_sha256"],
                "a3_telemetry_metrics_sha256": mf_a3["domain_b_mutable_operational_telemetry"]["telemetry_metrics_sha256"],
                "dbt_project_revision": mf_a1["dbt_project_revision"][:16],
                "analytical_sql_revision": mf_a1["analytical_sql_revision"][:16],
                "report_generator_revision": mf_a1["report_generator_revision"][:16],
            },
            indent=2,
        )
    )

    engine.dispose()
