# VISTA — Known Limitations, Scientific Caveats & Technical Debt

This document records verified boundaries and open limitations transparently so downstream CV researchers and operators never mistake proxy metrics or unverified integrations for guarantees.

---

## 1. Dataset Coverage, Geometry & Statistical Caveats

1. **Limited Category Coverage (3 of 10 Categories):** Only `cable_gland` (manufactured, 354 samples), `cookie` (organic, 363 samples), and `dowel` (manufactured, 452 samples) — 1,169 samples total — are currently ingested. The remaining 7 categories (`bagel`, `carrot`, `foam`, `peach`, `potato`, `rope`, `tire`) are **not** ingested. Do **not** generalize organic-vs-manufactured contrasts (`n=1` organic vs `n=2` manufactured) to untested categories.
2. **Pseudoreplication / Correlated Acquisitions:** `355 / 1,169` (`30.37%`) samples trigger perceptual near-duplicate `WARN` flags across repeated acquisitions of similar parts. Standard sample-level p-values and bootstrap confidence intervals treat samples as i.i.d. and therefore **overstate effective independent sample size**; treat statistical tests as descriptive summaries.
3. **Acquisition-Session Shortcut Risks (`cable_gland` & `cookie`):** Retrospective diagnostics show measurable divergence between `test/good` and `test/anomalous` brightness and background 3D dropout (`cable_gland` `bg_missing +3.21 SD` on anomalous vs `+0.48 SD` on `test/good`; `cookie` `bg_brightness +4.29 SD` and `fg_brightness +2.93 SD` on `test/good`). Downstream CV anomaly detectors MUST mask background pixels and test photometric robustness to avoid exploiting capture shortcuts.
4. **Physical RGB-to-3D Calibration Unverified (`OrganizedXYZMetadata.physical_calibration_verified=False`):** Matching `(H, W)` dimensions between RGB PNGs and organized XYZ TIFFs confirms pixel-grid correspondence as released by MVTec 3D-AD, **not** an independent physical camera calibration proof. Official benchmark archives do not publish camera intrinsics or extrinsics.
5. **No Causal Proofs:** Observational correlations and KS distribution shifts expose associations and hypotheses, never proven physical root causes.

---

## 2. Foreground Proxy Limitations (`fg_otsu_plane_v1` & `fg_otsu_holefill_lcc_v2`)

1. **Heuristic Proxies, Not Ground Truth:** `fg_rgb` (border-referenced Otsu + morphology) and `fg_3d` (border plane residual `> 4 mm`) are strictly unsupervised proxies. `fg_rgb_3d_iou` quantifies **cross-proxy consistency**, NEVER ground-truth segmentation accuracy.
2. **Observed Failure Modes:**
   - **Dark internal textures / shadows:** Dark chocolate chips (`cookie`), shadowed threaded flanges (`cable_gland/train/good/081`, IoU `0.7153`), and recessed ribs/dark contamination (`dowel/test/contamination/008`, IoU `0.7615`) can be under-segmented by `fg_rgb`.
   - **3D background false positives:** Isolated crumbs or table-edge sensor noise (`cookie/test/crack/001`, `plane_inlier=0.9745`) trigger spurious `fg_3d` blobs outside the object.
   - **Hollow interiors & steep bevels:** Hollow openings (`cable_gland/train/good/199`, `fg_missing=4.23%`) and deep cracks (`cookie/test/crack/015`, `fg_missing=0.65%`) cause genuine on-object 3D occlusion.
3. **Explicitly Versioned Alternative:** `fg_otsu_holefill_lcc_v2` (`src/vista/quality/foreground.py`) applies interior hole-filling and largest-connected-component filtering while remaining non-circular with 3D validity. Baseline `fg_otsu_plane_v1` remains untouched for all committed `silver_v1` snapshots; switching strategies requires selecting `fg_method_version="fg_otsu_holefill_lcc_v2"`, which produces isolated quality metrics, normalization artifacts, and Gold snapshot IDs.

---

## 3. Consistency, Recovery & Portability Boundaries

1. **Non-Atomic Cross-System Commits:** PostgreSQL, the local filesystem, and Google Drive/S3 do **not** participate in a distributed atomic transaction. Safety relies on uploading remote `manifest.json` **last** after full artifact checksum verification plus idempotent reconciliation (`vista reconcile-snapshots`).
2. **SQLite vs PostgreSQL Transaction Isolation:** `DatabaseSessionManager.read_only_snapshot_session()` uses true `REPEATABLE READ READ ONLY` MVCC isolation on PostgreSQL; SQLite test fixtures use `PRAGMA query_only = ON` and do **not** claim identical MVCC semantics to PostgreSQL.
3. **Backup Encryption Boundary:** `vista backup-db` produces unencrypted `pg_dump --format=custom` archives (`encryption_status="unencrypted_pg_custom_archive"`) with credential-free manifests. **HTTPS upload to Google Drive protects bytes in transit only and is NOT confidential client-side at-rest encryption.** Operators storing backups in shared cloud folders should encrypt dumps client-side (e.g., `age` or `gpg`).
4. **Local MLflow Store Outside PG Backup:** When `VISTA_MLFLOW_MODE=local` or Docker `server` uses `./mlruns/mlflow.db`, experiment tracking records reside outside PostgreSQL and must be backed up separately if local history retention is required.
5. **Google Drive OAuth Scope Boundary:** Application path validation and `--drive-root-folder-id` are **operational safeguards**, NOT Google OAuth permission boundaries. The underlying rclone OAuth token retains its configured Drive scope and must remain private in `~/.config/rclone/rclone.conf`.
6. **Live AWS S3 Cloud Unverified:** S3 REST API portability is verified end-to-end against an ephemeral S3-compatible HTTP server (`tests/integration/test_s3_portability.py`). Live AWS S3 cloud buckets, IAM roles, KMS encryption, and cross-region endpoints remain **CONFIGURATION-LEVEL / NOT VERIFIED END-TO-END**.
7. **Analytical Chart Bitwise Determinism:** Domain A numerical query results and `dataset_metrics_sha256` are strictly deterministic across historical snapshot rebuilds. Rendered matplotlib PNG figures are **not** guaranteed to be bitwise-identical across differing matplotlib, FreeType, or OS environments.
8. **Solid `.tar.xz` Bronze Archive Extraction:** Restoring missing RGB/GT/XYZ files on a completely cold cache requires streaming the category's `.tar.xz` archive once (`~338 MB` for `cable_gland`). Default `include_xyz=False` extracts zero `.tiff` files; enabling `include_xyz=True` increases local cache footprint (~3–4× over compressed `.tar.xz` size) and is strictly governed by `LocalCacheBudgetManager`.
9. **Minor Non-Blocking Upstream Warnings:** SQLAlchemy 2.x + Python 3.13 emits SQLite datetime adapter deprecation warnings in unit tests, and Prefect 3's ephemeral Windows server occasionally logs `WinError 10054` socket-close noise on clean shutdown.
