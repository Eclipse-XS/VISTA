"""Comprehensive integration tests for optional organized XYZ geometry contract & loader access."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tifffile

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
from vista.contracts import (
    XYZ_CONTRACT_VERSION,
    CorruptedCacheError,
    DataContractViolationError,
    VistaMultimodalDataset,
    validate_organized_xyz_contract,
    validate_silver_geometry_consistency,
    verify_snapshot_directory,
)
from vista.contracts.schemas import CONTRACT_VERSION_V2, GOLD_SCHEMAS_V2
from vista.ingestion.ingestor import ingest_category_to_bronze
from vista.metadata.database import DatabaseSessionManager, create_db_engine, init_db
from vista.metadata.repository import MetadataRepository
from vista.preprocessing.processor import transform_category_to_silver
from vista.quality.extractor import extract_category_quality
from vista.quality.normalization import DataLeakageError
from vista.storage import (
    DiskBudgetExceededError,
    LocalStorageBackend,
    cleanup_verified_category_cache,
    sha256_file,
)
from vista.validation.validator import validate_category


def _make_geometry_sample(
    rgb_path: Path,
    xyz_path: Path,
    *,
    seed: int,
    h: int = 40,
    w: int = 40,
    inject_nan: bool = False,
    gt_path: Path | None = None,
    defect: bool = False,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rgb = np.full((h, w, 3), 24, dtype=np.uint8)
    rgb[6 : h - 6, 6 : w - 6] = rng.integers(80, 200, size=(h - 12, w - 12, 3), dtype=np.uint8)
    rgb_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(rgb_path), rgb)

    yy, xx = np.meshgrid(
        np.linspace(-0.05, 0.05, h, dtype=np.float32),
        np.linspace(-0.05, 0.05, w, dtype=np.float32),
        indexing="ij",
    )
    z = np.full((h, w), 0.65 + 0.0002 * seed, dtype=np.float32)
    z[8 : h - 8, 8 : w - 8] = (
        0.60
        + 0.0003 * seed
        + 0.005 * np.sin(xx[8 : h - 8, 8 : w - 8] * 40.0)
        + rng.normal(0.0, 0.0002, size=(h - 16, w - 16)).astype(np.float32)
    )
    # Deterministic zero-depth invalid border (MVTec 3D-AD convention)
    z[:3, :] = 0.0
    xyz = np.stack([xx, yy, z], axis=-1).astype(np.float32)
    if inject_nan:
        xyz[4, 4, :] = np.nan
        xyz[4, 5, 2] = np.nan

    xyz_path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(xyz_path), xyz, photometric="rgb")

    if gt_path is not None:
        gt_path.parent.mkdir(parents=True, exist_ok=True)
        gt = np.zeros((h, w), dtype=np.uint8)
        if defect:
            gt[12:24, 12:24] = 255
        cv2.imwrite(str(gt_path), gt)

    return xyz


def _setup_xyz_snapshot(
    tmp_path: Path, *, category: str = "cable_gland", h: int = 40, w: int = 40, n_train: int = 6
):
    src = tmp_path / f"src_{category}" / category
    expected_xyz: dict[str, np.ndarray] = {}
    for i in range(n_train):
        arr = _make_geometry_sample(
            src / "train/good/rgb" / f"{i:03d}.png",
            src / "train/good/xyz" / f"{i:03d}.tiff",
            seed=10 + i,
            h=h,
            w=w,
            inject_nan=(i == 0),
        )
        expected_xyz[f"1.0.0:{category}:train:good:{i:03d}"] = arr
    for i in range(2):
        arr = _make_geometry_sample(
            src / "validation/good/rgb" / f"{i:03d}.png",
            src / "validation/good/xyz" / f"{i:03d}.tiff",
            seed=50 + i,
            h=h,
            w=w,
        )
        expected_xyz[f"1.0.0:{category}:validation:good:{i:03d}"] = arr
    expected_xyz[f"1.0.0:{category}:test:good:000"] = _make_geometry_sample(
        src / "test/good/rgb/000.png",
        src / "test/good/xyz/000.tiff",
        seed=80,
        h=h,
        w=w,
        gt_path=src / "test/good/gt/000.png",
        defect=False,
    )
    expected_xyz[f"1.0.0:{category}:test:crack:000"] = _make_geometry_sample(
        src / "test/crack/rgb/000.png",
        src / "test/crack/xyz/000.tiff",
        seed=81,
        h=h,
        w=w,
        inject_nan=True,
        gt_path=src / "test/crack/gt/000.png",
        defect=True,
    )

    archive = tmp_path / f"{category}.tar.xz"
    with tarfile.open(archive, "w:xz") as tf:
        tf.add(src, arcname=category)

    ws = tmp_path / "remote_ws"
    storage = LocalStorageBackend(ws)
    db_file = tmp_path / "meta.sqlite"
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
            root=str(ws),
            local_cache_dir=tmp_path / "cache",
            local_data_dir=tmp_path / "data",
        ),
        database=DatabaseConfig(url_override=f"sqlite:///{db_file.as_posix()}"),
        validation=ValidationConfig(),
        preprocessing=PreprocessingConfig(version="silver_v1", save_depth_preview_png=False),
        quality=QualityConfig(),
        categories={
            category: CategorySpec(
                category,
                f"https://example.invalid/{category}.tar.xz",
                f"{category}.tar.xz",
                1,
                "industrial",
            )
        },
    )
    engine = create_db_engine(cfg.database)
    init_db(engine)
    db = DatabaseSessionManager(engine)
    with db.session() as sess:
        MetadataRepository(sess).start_pipeline_run("xyz-test", category, "1.0.0", "silver_v1", run_id="xyz-1")
    ing = ingest_category_to_bronze(
        cfg=cfg, storage=storage, db=db, category=category, run_id="xyz-1", local_archive_override=archive
    )
    validate_category(cfg=cfg, storage=storage, db=db, category=category, category_root=ing.extracted_dir, run_id="xyz-1")
    transform_category_to_silver(cfg=cfg, storage=storage, db=db, category=category, category_root=ing.extracted_dir, run_id="xyz-1")
    extract_category_quality(cfg=cfg, db=db, category=category, category_root=ing.extracted_dir, run_id="xyz-1")
    snap = publish_gold_datasets(cfg=cfg, storage=storage, db=db, run_id="xyz-1")
    cleanup_verified_category_cache(cfg=cfg, storage=storage, db=db, category=category)
    engine.dispose()
    return cfg, storage, snap, expected_xyz


def _worker_fetch_xyz(args: tuple[str, str, str, str, str, int]) -> tuple[str, str, tuple[int, ...]]:
    snap_dir, bronze_root, silver_root, cache_dir, ws_root, idx = args
    ds = VistaMultimodalDataset(
        snapshot_dir=Path(snap_dir),
        local_bronze_root=Path(bronze_root),
        local_silver_root=Path(silver_root),
        local_cache_dir=Path(cache_dir),
        partition="train",
        include_xyz=True,
        storage_backend=LocalStorageBackend(Path(ws_root)),
        hydrate_mode="on_demand",
    )
    sample = ds[idx]
    assert sample.xyz is not None
    assert sample.xyz_metadata is not None
    digest = hashlib.sha256(
        sample.rgb.tobytes()
        + np.nan_to_num(sample.depth, nan=-999.0).tobytes()
        + sample.valid_mask.tobytes()
        + np.nan_to_num(sample.xyz, nan=-999.0).tobytes()
    ).hexdigest()
    return sample.sample_key, digest, sample.xyz.shape


def _torch_collate_identity(batch):
    return batch


def test_organized_xyz_contract_integrity_normals_invalid_points_and_isolation(tmp_path: Path) -> None:
    """Verify organized XYZ contract, Z-vs-depth, normals convention, lazy/hydrated recovery, v2 fallback, and label safety."""
    _cfg, storage, snap, expected_xyz = _setup_xyz_snapshot(tmp_path)

    # 1. Default lightweight mode (`include_xyz=False`) extracts ZERO `.tiff` files and returns xyz=None
    light_root = tmp_path / "cold_light"
    ds_light = VistaMultimodalDataset(
        snapshot_dir=snap.local_snapshot_dir,
        local_bronze_root=light_root / "bronze",
        local_silver_root=light_root / "silver",
        local_cache_dir=light_root / "cache",
        partition="train",
        storage_backend=storage,
        hydrate_mode="on_demand",
    )
    s_light = ds_light[0]
    assert s_light.xyz is None
    assert s_light.xyz_metadata is None
    assert list(light_root.rglob("*.tiff")) == []

    # 2. Optional organized XYZ mode (`include_xyz=True`, hydrate_mode="category") on cold cache
    xyz_cat_root = tmp_path / "cold_xyz_cat"
    ds_train = VistaMultimodalDataset(
        snapshot_dir=snap.local_snapshot_dir,
        local_bronze_root=xyz_cat_root / "bronze",
        local_silver_root=xyz_cat_root / "silver",
        local_cache_dir=xyz_cat_root / "cache",
        partition="train",
        include_xyz=True,
        storage_backend=storage,
        hydrate_mode="category",
    )
    assert len(ds_train) == 6
    assert len(list(xyz_cat_root.rglob("*.tiff"))) == 6

    for idx in range(len(ds_train)):
        s = ds_train[idx]
        assert s.xyz is not None
        assert s.xyz_metadata is not None
        assert s.xyz.dtype == np.float32
        assert s.xyz.shape == (40, 40, 3)
        assert s.xyz.shape[:2] == s.rgb.shape[:2] == s.depth.shape == s.valid_mask.shape

        # Label isolation strictly preserved on train even with include_xyz=True
        assert s.defect_type is None
        assert s.is_anomalous_benchmark is None
        assert s.gt_mask is None

        # Metadata provenance & honest calibration disclosure
        meta = s.xyz_metadata
        assert meta.contract_version == XYZ_CONTRACT_VERSION
        assert meta.coordinate_system == "camera_sensor_frame_mvtec_3d_ad"
        assert meta.units == "meters"
        assert meta.pixel_aligned_with_rgb is True
        assert meta.physical_calibration_verified is False
        assert meta.source_xyz_relpath.endswith(".tiff")
        assert len(meta.source_xyz_sha256) == 64
        assert meta.shape == (40, 40, 3)
        assert meta.valid_point_count + meta.invalid_point_count == 40 * 40

        # Exact round-trip fidelity vs original Bronze source array (including NaNs!)
        orig = expected_xyz[s.sample_key]
        np.testing.assert_allclose(s.xyz, orig, rtol=0.0, atol=0.0, equal_nan=True)

        # Valid mask vs finite XYZ and Z-component vs Silver depth
        valid = s.valid_mask.astype(bool)
        assert np.all(np.isfinite(s.xyz[valid]))
        np.testing.assert_allclose(s.xyz[:, :, 2][valid], s.depth[valid], atol=1e-6, rtol=0.0)
        assert np.all(np.isnan(s.depth[~valid]))

        # Silver normal unit length, camera-facing orientation, and NaN missing-normal distinction
        norm_stats = validate_silver_geometry_consistency(
            depth=s.depth, valid_mask=s.valid_mask, normals=s.normals
        )
        assert norm_stats["has_normals"] is True
        assert int(norm_stats["finite_normal_count"]) > 0
        assert int(norm_stats["nan_normal_count"]) > 0

    # Sample 0 had injected NaNs at (4,4) and (4,5): verify invalid mask & NaN depth
    s0 = ds_train[0]
    assert s0.valid_mask[4, 4] == 0 and s0.valid_mask[4, 5] == 0
    assert np.isnan(s0.depth[4, 4]) and np.isnan(s0.depth[4, 5])
    assert s0.xyz is not None and np.isnan(s0.xyz[4, 4, 2])

    # 3. Label leakage protection on train/val with include_xyz=True
    with pytest.raises(DataLeakageError):
        VistaMultimodalDataset(
            snapshot_dir=snap.local_snapshot_dir,
            local_bronze_root=xyz_cat_root / "bronze",
            local_silver_root=xyz_cat_root / "silver",
            local_cache_dir=xyz_cat_root / "cache",
            partition="train",
            include_benchmark_labels=True,
            include_xyz=True,
            storage_backend=storage,
        )

    # Test partition with include_xyz=True and include_benchmark_labels=True
    xyz_test_root = tmp_path / "cold_xyz_test"
    ds_test = VistaMultimodalDataset(
        snapshot_dir=snap.local_snapshot_dir,
        local_bronze_root=xyz_test_root / "bronze",
        local_silver_root=xyz_test_root / "silver",
        local_cache_dir=xyz_test_root / "cache",
        partition="test",
        include_benchmark_labels=True,
        include_xyz=True,
        storage_backend=storage,
        hydrate_mode="on_demand",
    )
    assert len(ds_test) == 2
    for i in range(len(ds_test)):
        st = ds_test[i]
        assert st.xyz is not None and st.xyz.shape == (40, 40, 3)
        assert st.gt_mask is not None and st.gt_mask.shape == (40, 40)
        assert st.defect_type in ("good", "crack")

    # 4. Tampered cached XYZ file triggers CorruptedCacheError via SHA-256 check
    tiffs = sorted((xyz_cat_root / "bronze").rglob("000.tiff"))
    assert tiffs
    tiffs[0].write_bytes(b"corrupted-tiff-bytes")
    with pytest.raises(CorruptedCacheError):
        _ = ds_train[0]

    # 5. Direct contract validator rejects Z/depth mismatch and zero-vector normals
    valid_sample = ds_train[1]
    assert valid_sample.xyz is not None
    bad_xyz = valid_sample.xyz.copy()
    bad_xyz[20, 20, 2] += 0.25
    with pytest.raises(DataContractViolationError, match="XYZ Z-component disagrees"):
        validate_organized_xyz_contract(
            bad_xyz,
            expected_hw=(40, 40),
            depth=valid_sample.depth,
            valid_mask=valid_sample.valid_mask,
        )
    bad_normals = valid_sample.normals.copy()
    bad_normals[20, 20, :] = [0.0, 0.0, 0.0]
    with pytest.raises(DataContractViolationError, match="Zero-magnitude normal"):
        validate_silver_geometry_consistency(
            depth=valid_sample.depth, valid_mask=valid_sample.valid_mask, normals=bad_normals
        )

    # 6. Backward compatibility: contracts_v2 snapshot without xyz_relpath in training_ready_samples
    #    still resolves organized XYZ seamlessly via samples.parquet fallback!
    v2_dir = tmp_path / "snap_v2_compat"
    shutil.copytree(snap.local_snapshot_dir, v2_dir)
    mf = json.loads((v2_dir / "manifest.json").read_text(encoding="utf-8"))
    mf["contract_version"] = CONTRACT_VERSION_V2
    for tname, v2_schema in GOLD_SCHEMAS_V2.items():
        pq_path = v2_dir / f"{tname}.parquet"
        tbl = pq.read_table(pq_path)
        cols = [tbl.column(f.name) for f in v2_schema]
        v2_tbl = pa.Table.from_arrays(cols, schema=v2_schema)
        pq.write_table(v2_tbl, pq_path)
        mf["artifacts"][tname]["sha256"] = sha256_file(pq_path)
        mf["artifacts"][tname]["size_bytes"] = pq_path.stat().st_size
    (v2_dir / "manifest.json").write_text(json.dumps(mf, indent=2, sort_keys=True), encoding="utf-8")
    assert verify_snapshot_directory(v2_dir).verified_tables == 12

    v2_cold = tmp_path / "cold_v2_xyz"
    ds_v2 = VistaMultimodalDataset(
        snapshot_dir=v2_dir,
        local_bronze_root=v2_cold / "bronze",
        local_silver_root=v2_cold / "silver",
        local_cache_dir=v2_cold / "cache",
        partition="train",
        include_xyz=True,
        storage_backend=storage,
        hydrate_mode="on_demand",
    )
    sv2 = ds_v2[0]
    assert sv2.xyz is not None and sv2.xyz.shape == (40, 40, 3)
    np.testing.assert_allclose(sv2.xyz, expected_xyz[sv2.sample_key], rtol=0.0, atol=0.0, equal_nan=True)


def test_organized_xyz_disk_budget_enforcement(tmp_path: Path) -> None:
    """Tight disk budget allows lightweight RGB+Silver loading but fails closed on larger XYZ extraction."""
    _cfg, storage, snap, _expected_xyz = _setup_xyz_snapshot(tmp_path, h=128, w=128, n_train=4)

    # 4 x 128x128x3 float32 TIFFs ≈ 786 KB uncompressed; set a 100 KB budget -> must fail closed for XYZ
    tight_gb = 100_000 / (1024**3)
    xyz_root = tmp_path / "tight_xyz"
    with pytest.raises(DiskBudgetExceededError):
        VistaMultimodalDataset(
            snapshot_dir=snap.local_snapshot_dir,
            local_bronze_root=xyz_root / "bronze",
            local_silver_root=xyz_root / "silver",
            local_cache_dir=xyz_root / "cache",
            partition="train",
            include_xyz=True,
            storage_backend=storage,
            hydrate_mode="category",
            max_cache_gb=tight_gb,
        )


def test_sample_recovery_reserves_only_the_selected_silver_member(tmp_path: Path) -> None:
    _cfg, storage, snap, expected_xyz = _setup_xyz_snapshot(tmp_path, h=128, w=128, n_train=4)
    manifest = json.loads((snap.local_snapshot_dir / "manifest.json").read_text(encoding="utf-8"))
    train = sorted(
        pq.read_table(
            snap.local_snapshot_dir / "training_ready_samples.parquet", filters=[("partition", "=", "train")]
        ).to_pylist(),
        key=lambda item: item["sample_key"],
    )[0]
    source = pq.read_table(
        snap.local_snapshot_dir / "samples.parquet", filters=[("sample_pk", "=", train["sample_pk"])]
    ).to_pylist()[0]
    archive = manifest["source_archives"][0]
    shard = next(entry for entry in manifest["silver_shards"] if entry["split"] == "train")
    with tarfile.open(storage.root_dir / shard["relative_path"]) as tar:
        member_bytes = tar.getmember(train["silver_member_path"]).size
    size_limit = (
        archive["size_bytes"] + shard["size_bytes"] + source["rgb_size_bytes"]
        + source["xyz_size_bytes"] + member_bytes
    )
    cold = tmp_path / "tight_sample"
    dataset = VistaMultimodalDataset(
        snapshot_dir=snap.local_snapshot_dir, local_bronze_root=cold / "bronze",
        local_silver_root=cold / "silver", local_cache_dir=cold / "cache",
        partition="train", include_xyz=True, storage_backend=storage, hydrate_mode="sample",
        keep_downloaded_archives=True, max_cache_gb=size_limit / 1024**3,
    )
    item = dataset[0]
    assert item.sample_key == train["sample_key"]
    np.testing.assert_array_equal(item.xyz, expected_xyz[item.sample_key])
    assert dataset._recovery.budget_manager.current_cache_bytes() <= size_limit


def test_organized_xyz_multiprocess_processpool_recovery(tmp_path: Path) -> None:
    """Concurrent multi-process cold-cache XYZ recovery stays lock-safe and deterministic."""
    _cfg, storage, snap, _expected_xyz = _setup_xyz_snapshot(tmp_path, n_train=6)

    cold_root = tmp_path / "cold_mp_xyz"
    tasks = [
        (
            str(snap.local_snapshot_dir),
            str(cold_root / "bronze"),
            str(cold_root / "silver"),
            str(cold_root / "cache"),
            str(storage.root_dir),
            idx,
        )
        for idx in range(6)
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker_fetch_xyz, tasks))

    assert len(results) == 6
    assert [r[0] for r in results] == sorted(r[0] for r in results)
    assert all(r[2] == (40, 40, 3) for r in results)
    assert list(cold_root.rglob("*.part")) == []


@pytest.mark.ml_loader
def test_pytorch_dataloader_workers_0_2_4_with_organized_xyz(tmp_path: Path) -> None:
    """CPU PyTorch DataLoader multiworker (0/2/4) deterministic organized XYZ loading."""
    try:
        from torch.utils.data import DataLoader
    except ImportError as exc:
        if os.environ.get("VISTA_REQUIRE_TORCH") == "1":
            pytest.fail(f"PyTorch is required (VISTA_REQUIRE_TORCH=1) but failed to import: {exc}")
        pytest.skip("PyTorch optional extra `.[ml]` not installed; set VISTA_REQUIRE_TORCH=1 to enforce")

    _cfg, storage, snap, _expected_xyz = _setup_xyz_snapshot(tmp_path, n_train=6)

    baseline_keys: list[str] | None = None
    baseline_digests: list[str] | None = None

    for n_workers in (0, 2, 4):
        worker_root = tmp_path / f"torch_xyz_w{n_workers}"
        ds = VistaMultimodalDataset(
            snapshot_dir=snap.local_snapshot_dir,
            local_bronze_root=worker_root / "bronze",
            local_silver_root=worker_root / "silver",
            local_cache_dir=worker_root / "cache",
            partition="train",
            include_xyz=True,
            storage_backend=storage,
            hydrate_mode="category" if n_workers == 2 else "on_demand",
            max_cache_gb=1.0,
        )
        loader = DataLoader(
            ds,
            batch_size=2,
            shuffle=False,
            num_workers=n_workers,
            persistent_workers=(n_workers > 0),
            collate_fn=_torch_collate_identity,
        )
        got_keys: list[str] = []
        got_digests: list[str] = []
        for batch in loader:
            for sample in batch:
                assert sample.xyz is not None and sample.xyz.shape == (40, 40, 3)
                assert sample.xyz_metadata is not None
                assert sample.defect_type is None and sample.gt_mask is None
                got_keys.append(sample.sample_key)
                got_digests.append(
                    hashlib.sha256(
                        sample.rgb.tobytes()
                        + np.nan_to_num(sample.depth, nan=-999.0).tobytes()
                        + np.nan_to_num(sample.xyz, nan=-999.0).tobytes()
                    ).hexdigest()
                )
        if baseline_keys is None:
            baseline_keys = got_keys
            baseline_digests = got_digests
        else:
            assert got_keys == baseline_keys
            assert got_digests == baseline_digests
        assert len(got_keys) == 6
        assert list(worker_root.rglob("*.part")) == []
