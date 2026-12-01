# VISTA — End-to-End Data Contracts & Versioning Specification

Every stage from official MVTec 3D-AD source archives through PyTorch-ready ML loading agrees on explicit, versioned, checksum-verified contracts (`src/vista/contracts/schemas.py`, `src/vista/config.py`).

---

## 1. End-to-End Lifecycle Agreement

| Stage | Identity & Versioning | Physical / Multimodal Conventions | Integrity & Isolation Guarantees |
|---|---|---|---|
| **Source → Bronze** | `dataset_name=mvtec_3d_ad`, `dataset_version=1.0.0` (non-`1.0.0` versions isolated under `<ver>/`), `source_dataset_fingerprint`, `sample_key="{ver}:{cat}:{split}:{defect}:{id}"` | Original `.tar.xz` archives (`CC BY-NC-SA 4.0`); RGB `.png` (uint8, 3-ch), XYZ `.tiff` (float32, 3-ch meters, `+Z` away from camera), GT `.png` (per-class IDs via `class_ids.json`) | Immutable upload (`BronzeImmutabilityError`), SHA-256 + MD5 recorded in `bronze_archives` & `manifest.json["source_archives"]`. |
| **Validation** | `validation_rules_version=val_v1`, `validation_config_hash` (SHA-256 of canonical `ValidationConfig`); statuses `PASS`, `WARN`, `QUARANTINE`, `FAIL` | Verifies RGB/XYZ/GT presence, decoding, exact spatial correspondence `(H, W)`, NaN/Inf/bounds (`max_abs_coordinate=100.0 m`, `zero_depth_epsilon=1e-6 m`), GT class semantics, exact/near duplicates, and cross-split leakage | Unique grain `(sample_pk, validation_version, validation_config_hash)`. Benchmark annotations are **never** silently altered; `FAIL` and `QUARANTINE` samples are excluded from Silver and ML partitions. |
| **Silver** | `preprocessing_version=silver_v1`, `preprocessing_config_hash=172131d30e11d64f` (SHA-256 of canonical `PreprocessingConfig`, excluding irrelevant runtime knobs like `batch_size`) | Byte-deterministic `.npz` bundle per sample: `depth` (`float32 (H, W)`, meters, `NaN` on invalid), `valid_mask` (`uint8 (H, W)` in `{0, 1}`), `normals` (`float32 (H, W, 3)`, unit camera-facing normals `n_z <= 0`, `NaN` where missing/unreliable — distinguishable from valid zero vectors) | Packed into deterministic per-split `.tar` shards (`silver/.../<ver>_<hash>/<cat>/shards/{train,validation,test}.tar`) with persisted SHA-256 & MD5; every DB/Gold remote URI is genuinely addressable (`<shard_uri>#<member>`). |
| **Quality & Normalization** | `quality_extractor_version=qual_v1`, `quality_config_hash`, `fg_method_version=fg_otsu_plane_v1` (or explicit `fg_otsu_holefill_lcc_v2`), `norm_version=norm_v1`, `train_manifest_hash` | Unsupervised raw global + foreground proxies (`fg_rgb` Otsu contrast, `fg_3d` plane residual `> 4 mm`). `fg_missing_3d_ratio` evaluated on `fg_rgb` (non-circular with `valid_3d`). | Unique grain `(sample_pk, preprocessing_version, config_hash, quality_extractor_version, fg_method_version, quality_config_hash)`. **Zero test leakage:** `normalization_artifacts` fitted strictly on eligible `split='train'` samples; immutable on drift; applied frozen to `validation` and `test`. |
| **Gold Snapshots** | Content-addressed `snapshot_id = snap_{ver}_{prep}_{cfg[:8]}_{digest[:12]}`; `CONTRACT_VERSION = contracts_v3`; 14 provenance identifiers in `manifest.json["provenance"]` & `gold_snapshots` | 12 PyArrow-validated Parquet tables + `schemas.json` + atomic `manifest.json` (`status="COMMITTED"` uploaded last); extracted inside one `REPEATABLE READ READ ONLY` PostgreSQL snapshot transaction scoped by `SnapshotExportScope` | Strictly version-scoped (zero cross-version contamination). `training_ready_samples.parquet` contains `train` & `validation` ONLY (zero `defect_type`, zero `is_anomalous_benchmark`, zero within-split EDA z-scores). `evaluation_samples.parquet` contains `test` ONLY (`usage="benchmark_evaluation_only"`). |
| **DuckDB / dbt** | Explicit `VISTA_GOLD_DIR` (`--snapshot-id` fails closed; never falls back to latest) + separate `VISTA_TELEMETRY_DIR` (`telemetry_cutoff_utc`) + `analytical_run_manifest.json` | Dimensional star schema (`dim_category`, `dim_sample`, `fct_validation_results`, `fct_data_quality`, `fct_ml_normalized_features`, `fct_ingestion_runs`, 6 marts); staging views use DuckDB `UNION ALL BY NAME` schema stubs supporting `contracts_v1`/`v2`/`v3` | Domain A (immutable dataset analytics, deterministic `dataset_metrics_sha256`) separated from Domain B (mutable operational telemetry). Enforced by dbt contract, leakage, duplicate-grain, and lineage tests. |
| **ML Loader (`VistaMultimodalDataset`)** | Verifies `manifest.json` & all 12 Parquet schemas before reading a single sample (strictly read-only); supports `contracts_v1`, `contracts_v2`, and `contracts_v3` | Default (`include_xyz=False`): `rgb`, `depth`, `valid_mask`, `normals`, `ml_quality_features`, `train_manifest_hash`, optional test-only `defect_type`/`gt_mask`. Optional (`include_xyz=True`): adds `xyz` (`float32 (H, W, 3)`) + `xyz_metadata` (`OrganizedXYZMetadata`, `xyz_v1`). | Requesting `include_benchmark_labels=True` on `train`/`validation` raises `DataLeakageError`. Restored files verified against SHA-256, spatial `(H, W)`, and XYZ-vs-depth contracts under worker leases and `LocalCacheBudgetManager` budgets. |

---

## 2. Transformation Versioning & Provenance Specification

Every committed `contracts_v3` Gold snapshot persists **14 explicit provenance identifiers** in both `manifest.json["provenance"]` and PostgreSQL `gold_snapshots`:

1. `dataset_version` — canonical dataset revision (`1.0.0`, `2.0.0`, ...).
2. `source_dataset_fingerprint` — SHA-256 over sorted `(category_name, archive_filename, sha256)` of contributing verified Bronze archives.
3. `validation_rules_version` — rule implementation version (`val_v1`).
4. `validation_config_hash` — canonical SHA-256[:16] of `ValidationConfig` (bounds, tolerances, dHash threshold).
5. `preprocessing_version` — Silver transform version (`silver_v1`, `silver_v2`, ...).
6. `preprocessing_config_hash` — canonical SHA-256[:16] of `PreprocessingConfig` (`compute_normals`, `normal_max_step_meters`, `normal_min_valid_neighbor_ratio`, `zero_depth_epsilon`, `save_depth_preview_png`). **Irrelevant runtime-only parameters** (`batch_size`) are explicitly excluded so changing batch size produces the **same** `config_hash` and `snapshot_id`.
7. `quality_extractor_version` — quality feature implementation version (`qual_v1`).
8. `quality_config_hash` — canonical SHA-256[:16] of `QualityConfig` (thresholds, exposure limits, outlier z-threshold, foreground plane parameters).
9. `foreground_strategy_version` — explicit unsupervised foreground strategy (`fg_otsu_plane_v1` or `fg_otsu_holefill_lcc_v2`).
10. `normalization_version` — train-only scaler version (`norm_v1`).
11. `train_manifest_hashes` — per-category deterministic SHA-256 over eligible sorted `train` sample keys & SHA-256 checksums.
12. `gold_contract_version` — Parquet contract schema version (`contracts_v3`).
13. `code_provenance` — git commit SHA (with `-dirty` indicator when uncommitted).
14. `dependency_environment_fingerprint` — canonical SHA-256[:16] of Python version + core scientific/data package versions (`numpy`, `scipy`, `pyarrow`, `opencv`, `tifffile`, `duckdb`, `sqlalchemy`).

**Coexistence Guarantee:** Changing any meaningful validation, preprocessing, foreground, or quality configuration generates a distinct version/hash key, inserts coexisting rows in PostgreSQL without overwriting historical records, creates isolated Silver prefixes (`<ver>_<hash>/`), and publishes a distinct immutable Gold `snapshot_id` while leaving all historical committed snapshots byte-for-byte unchanged.

---

## 3. Gold Schema Evolution & Backward Compatibility (`contracts_v1` ↔ `contracts_v2` ↔ `contracts_v3`)

| Contract Version | Schema Additions | Preserved Existing Snapshots | Compatibility (`schemas.py`, Loader, `dbt`) |
|---|---|---|---|
| `contracts_v1` | Original 12 Gold Parquet schemas (`GOLD_SCHEMAS_V1`) | `snap_1_0_0_silver_v1_172131d3_907737715593` (`cable_gland`), `..._8a27488cf0d1` (`cable_gland, cookie`), `..._0233fc000ae3` (`cable_gland, cookie, dowel`) | `verify_snapshot_directory` dispatches on `manifest["contract_version"]`; `VistaMultimodalDataset` derives shard paths and resolves `xyz_relpath`/`xyz_sha256` from `samples.parquet`; `dbt` staging views backfill absent v2/v3 columns as typed NULLs via `UNION ALL BY NAME`. |
| `contracts_v2` | Adds `shard_relpath` & `shard_member_path` to `silver_artifacts`; adds `bronze_archive_relpath`, `silver_shard_relpath`, `silver_member_path` to ML partition tables; adds `silver_shards` checksum registry & `source_archives[].relative_path` to `manifest.json` | `snap_1_0_0_silver_v1_172131d3_a3cd04efd735` (`cable_gland, cookie, dowel`, 9 verified Silver shards) | Explicit zero-inference shard lookup; `include_xyz=True` falls back cleanly to `samples.parquet` for `xyz_relpath`/`xyz_sha256`; `dbt` staging views backfill absent v3 columns cleanly. |
| `contracts_v3` (current) | Adds `validation_config_hash` to `validation_results`; adds `quality_extractor_version`, `quality_config_hash` to `quality_metrics`; adds `quality_extractor_version`, `quality_config_hash`, `fg_method_version` to `normalization_artifacts`; adds `xyz_relpath`, `xyz_sha256` directly to `training_ready_samples` & `evaluation_samples`; records full 14-field `provenance` block in `manifest.json` | All newly published snapshots | Full direct provenance & direct XYZ locator access with zero fallback reads. |

---

## 4. Optional Organized XYZ Geometry Contract (`xyz_v1`)

Future RGB+3D architectures (e.g., PointNet++, 3D-CNN, point-patch transformers, geometric cross-attention) can opt into organized XYZ access without duplicating raw `.tiff` files into Silver:

```python
dataset = VistaMultimodalDataset(
    snapshot_dir=snapshot_dir,
    local_bronze_root=local_bronze_root,
    local_silver_root=local_silver_root,
    partition="train",
    include_xyz=True,          # default False keeps lightweight RGB+depth+normals loader unchanged
    hydrate_mode="category",   # or "on_demand"
    storage_backend=storage,
)
sample = dataset[0]
# sample.xyz -> np.ndarray float32 (H, W, 3)
# sample.xyz_metadata -> OrganizedXYZMetadata (contract_version="xyz_v1", units="meters", ...)
```

**Contract Guarantees (`validate_organized_xyz_contract`, `validate_silver_geometry_consistency`):**
- **Shape & Precision:** Contiguous `float32 (H, W, 3)` matching `rgb.shape[:2]`, `depth.shape`, and `valid_mask.shape`; original source TIFF dtype recorded in `xyz_metadata.original_dtype`.
- **Coordinate System & Units:** `camera_sensor_frame_mvtec_3d_ad`, units in `meters` (`+Z` away from camera).
- **XYZ ↔ Silver Depth Correspondence:** On every pixel where `valid_mask == 1`, `(X, Y, Z)` is strictly finite and in-bounds (`<= max_abs_coordinate`) and `|xyz[:, :, 2] - depth| <= 1e-5 m`.
- **Deterministic Invalid Points:** Pixels with `valid_mask == 0` correspond strictly to non-finite XYZ, zero depth (`|Z| <= zero_depth_epsilon`), or out-of-bounds coordinates, and have `depth == NaN`.
- **Surface Normal Conventions:** Valid Silver normals are unit-length (`| ||n|| - 1 | <= 1e-3`) oriented toward the camera (`n_z <= 0`), and missing/unreliable normals are encoded strictly as `(NaN, NaN, NaN)` — never `(0, 0, 0)`.
- **Calibration Limitation (Explicit Disclosure):** `xyz_metadata.physical_calibration_verified` is explicitly `False`. Matching `(H, W)` dimensions confirms pixel-grid alignment distributed by MVTec 3D-AD, **not** an independently verified physical RGB-to-3D camera calibration proof (camera intrinsics/extrinsics are not published with the benchmark).
- **Label Isolation & Resource Bounds:** `include_xyz=True` on `train`/`validation` enforces strict zero-label isolation (`DataLeakageError` if `include_benchmark_labels=True`, `defect_type=None`, `gt_mask=None`), respects `LocalCacheBudgetManager` disk budgets (accounting for `.tar.xz` float32 TIFF expansion), and holds worker leases across file reads.
