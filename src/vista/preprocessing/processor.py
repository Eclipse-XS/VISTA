"""Bounded-memory Bronze-to-Silver category processor with checkpointing and lineage."""

from __future__ import annotations

import json
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select

from vista.config import VistaConfig
from vista.contracts.schemas import validate_silver_geometry_consistency
from vista.ingestion.archive import SPLITS, samples_with_xyz
from vista.logging import get_logger
from vista.metadata.database import DatabaseSessionManager
from vista.metadata.models import (
    BronzeArchive,
    FileManifest,
    Sample,
    SilverArtifact,
    ValidationResult,
)
from vista.metadata.repository import MetadataRepository
from vista.preprocessing.transforms import (
    save_depth_preview_png,
    save_deterministic_npz,
    save_normal_preview_png,
    xyz_to_depth_and_normals,
)
from vista.storage.base import StorageBackend, md5_file, sha256_file
from vista.storage.budget import LocalCacheBudgetManager
from vista.storage.paths import silver_category_prefix, validate_workspace_path
from vista.validation.rules import load_xyz_tiff

log = get_logger(__name__)


@dataclass(frozen=True)
class TransformSummary:
    category: str
    preprocessing_version: str
    config_hash: str
    samples_transformed: int
    samples_resumed_skipped: int
    samples_excluded_quarantine: int
    reliable_normals_count: int
    silver_remote_prefix_uri: str


def _add_bundle(tar: tarfile.TarFile, path: Path, name: str) -> None:
    entry = tarfile.TarInfo(name)
    entry.size = path.stat().st_size
    entry.mode = 0o644
    with path.open("rb") as stream:
        tar.addfile(entry, stream)


def _build_deterministic_split_shard(split_dir: Path, shard_path: Path) -> int:
    """Pack all `.npz` files under `split_dir` into a byte-deterministic `.tar` shard.

    Packing Silver sample bundles into per-split tar shards avoids Google Drive's
    per-file creation rate limit (~2 files/sec) while remaining directly S3-portable
    (WebDataset-style sharding) and preserving exact per-sample SHA-256 lineage.
    """
    npz_files = sorted(p for p in split_dir.rglob("*.npz") if p.is_file())
    if not npz_files:
        return 0
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = shard_path.with_suffix(".tar.part")
    with tarfile.open(tmp, mode="w") as tf:
        for fpath in npz_files:
            _add_bundle(tf, fpath, fpath.relative_to(split_dir).as_posix())
    tmp.replace(shard_path)
    return len(npz_files)


def transform_category_to_silver(
    *,
    cfg: VistaConfig,
    storage: StorageBackend,
    db: DatabaseSessionManager,
    category: str,
    category_root: Path,
    run_id: str,
    upload_to_remote: bool = True,
    stream_archive: Path | None = None,
    budget: LocalCacheBudgetManager | None = None,
) -> TransformSummary:
    """Transform validated Bronze samples into reproducible Silver artifacts with lineage.

    Resumability & idempotency:
    - Samples already transformed for `(preprocessing_version, config_hash)` whose local
      deterministic bundle exists with matching SHA-256 are skipped (checkpointed).
    - Samples with validation status `FAIL` or `QUARANTINE` are NOT promoted to Silver.
    - Bounded memory: processes samples in small batches and drops arrays after each write.
    """
    prep = cfg.preprocessing
    cfg_hash = prep.config_hash
    cfg_json = json.dumps(prep.canonical_dict(), sort_keys=True)

    silver_rel_prefix = silver_category_prefix(
        prep.version, cfg_hash, category, dataset_version=cfg.dataset_version
    )
    silver_local_root = cfg.local_silver_dir / silver_rel_prefix.removeprefix("silver/")
    silver_local_root.mkdir(parents=True, exist_ok=True)

    with db.session() as sess:
        repo = MetadataRepository(sess)
        samples = repo.list_samples_for_category(category, cfg.dataset_version)
        sample_pks = [s.sample_pk for s in samples]
        val_map = (
            {
                r.sample_pk: r
                for r in sess.execute(
                    select(ValidationResult).where(
                        ValidationResult.sample_pk.in_(sample_pks),
                        ValidationResult.validation_version == cfg.validation.rules_version,
                        ValidationResult.validation_config_hash == cfg.validation.config_hash,
                    )
                ).scalars()
            }
            if sample_pks
            else {}
        )
        existing_silver = (
            {
                r.sample_pk: r
                for r in sess.execute(
                    select(SilverArtifact).where(
                        SilverArtifact.sample_pk.in_(sample_pks),
                        SilverArtifact.preprocessing_version == prep.version,
                        SilverArtifact.config_hash == cfg_hash,
                    )
                ).scalars()
            }
            if sample_pks
            else {}
        )
        archive_map = {
            a.archive_id: a
            for a in sess.execute(
                select(BronzeArchive).where(
                    BronzeArchive.category_name == category,
                    BronzeArchive.dataset_version == cfg.dataset_version,
                )
            ).scalars()
        }
        existing_shards = (
            {
                row.relative_path: row
                for row in sess.scalars(select(FileManifest).where(
                    FileManifest.layer == "silver",
                    FileManifest.category_name == category,
                    FileManifest.status == "COMMITTED",
                    FileManifest.modality.like("silver_shard_%"),
                    FileManifest.relative_path.startswith(f"{silver_rel_prefix}/shards/"),
                ))
            }
            if stream_archive is not None else {}
        )

    transformed = 0
    resumed_skipped = 0
    excluded = 0
    reliable_normals = 0
    batch_records: list[dict[str, object]] = []
    shard_manifest: dict[str, dict[str, object]] = {}
    active_tar: tarfile.TarFile | None = None

    def _flush_batch() -> None:
        if not batch_records:
            return
        with db.session() as sess:
            repo = MetadataRepository(sess)
            for rec in batch_records:
                repo.upsert_silver_artifact(**rec["silver"])
                repo.upsert_file_manifest(**rec["manifest"])
                repo.record_lineage(**rec["lineage"])
        batch_records.clear()

    def publish_shard(split: str, path: Path, members: int) -> None:
        rel = validate_workspace_path(f"{silver_rel_prefix}/shards/{split}.tar")
        sha, md5, size = sha256_file(path), md5_file(path), path.stat().st_size
        if upload_to_remote:
            storage.upload_file(path, rel, overwrite=False)
        uri = storage.full_uri(rel)
        shard_manifest[split] = {
            "members": members, "size_bytes": size, "sha256": sha, "md5": md5,
            "relative_path": rel, "remote_uri": uri,
        }
        with db.session() as sess:
            MetadataRepository(sess).upsert_file_manifest(
                sample_pk=None, category_name=category, layer="silver",
                modality=f"silver_shard_{split}", relative_path=rel, remote_uri=uri,
                size_bytes=size, sha256=sha, md5=md5, status="COMMITTED", run_id=run_id,
            )

    def streamed_samples() -> Iterator[Sample]:
        nonlocal active_tar, resumed_skipped, reliable_normals, excluded
        if budget is None or not upload_to_remote:
            raise ValueError("Streamed Silver requires a disk budget and durable publication")
        for split in SPLITS:
            candidates = [sample for sample in samples if sample.split == split]
            shard_rel = f"{silver_rel_prefix}/shards/{split}.tar"
            checkpoint = existing_shards.get(shard_rel)
            if checkpoint is not None and checkpoint.md5 and all(s.sample_pk in val_map for s in candidates):
                eligible = [
                    s for s in candidates
                    if s.xyz_relpath and val_map[s.sample_pk].status in ("PASS", "WARN")
                ]
                previous = [existing_silver.get(s.sample_pk) for s in eligible]
                if (
                    eligible and len(eligible) == sum(s.sample_pk in existing_silver for s in candidates)
                    and all(
                        row and row.status == "SUCCEEDED" and row.shard_relpath == shard_rel
                        and row.shard_member_path == f"{sample.defect_type}/{sample.sample_id}.npz"
                        for sample, row in zip(eligible, previous, strict=True)
                    )
                ):
                    remote = storage.stat(shard_rel)
                    if remote and remote.size_bytes == checkpoint.size_bytes and remote.md5 == checkpoint.md5:
                        shard_manifest[split] = {
                            "members": len(eligible), "size_bytes": checkpoint.size_bytes,
                            "sha256": checkpoint.sha256, "md5": checkpoint.md5,
                            "relative_path": shard_rel, "remote_uri": checkpoint.remote_uri,
                        }
                        resumed_skipped += len(eligible)
                        excluded += len(candidates) - len(eligible)
                        reliable_normals += sum(bool(row.normal_reliable) for row in previous)
                        continue
            shard_path = category_root / "_silver" / f"{split}.tar"
            shard_path.parent.mkdir(parents=True, exist_ok=True)
            # tarfile pads the terminator to a complete 10240-byte record on close.
            with budget.reserve_space(2 * tarfile.RECORDSIZE, label=f"shard_footer:{category}:{split}"):
                with tarfile.open(shard_path, mode="w") as tar:
                    active_tar = tar
                    yield from samples_with_xyz(candidates, category_root, stream_archive, budget)
                active_tar = None
            if batch_records:
                publish_shard(split, shard_path, len(batch_records))
                _flush_batch()
            shard_path.unlink()

    source = streamed_samples() if stream_archive is not None else samples
    for s in source:
        vr = val_map.get(s.sample_pk)
        if stream_archive is not None and vr is None:
            raise ValueError(f"Missing scoped validation for {s.sample_key}")
        if vr is not None and vr.status in ("FAIL", "QUARANTINE"):
            excluded += 1
            continue
        if not s.xyz_relpath:
            excluded += 1
            continue

        sample_rel = f"{s.split}/{s.defect_type}/{s.sample_id}.npz"
        local_npz = silver_local_root / sample_rel
        local_bundle_rel = validate_workspace_path(f"{silver_rel_prefix}/{sample_rel}")
        shard_rel = validate_workspace_path(f"{silver_rel_prefix}/shards/{s.split}.tar")
        member_rel = f"{s.defect_type}/{s.sample_id}.npz"
        addressable_remote_uri = f"{storage.full_uri(shard_rel)}#{member_rel}"

        # Checkpoint check: skip if already generated with matching checksum and addressable shard URI
        prev = existing_silver.get(s.sample_pk)
        if (
            stream_archive is None
            and prev is not None
            and prev.status == "SUCCEEDED"
            and prev.shard_relpath == shard_rel
            and prev.shard_member_path == member_rel
            and prev.depth_remote_uri == addressable_remote_uri
            and local_npz.is_file()
            and sha256_file(local_npz) == prev.depth_sha256
        ):
            resumed_skipped += 1
            if prev.normal_reliable:
                reliable_normals += 1
            continue

        xyz_path = category_root / s.xyz_relpath
        xyz_arr = load_xyz_tiff(xyz_path)
        if xyz_arr is None:
            excluded += 1
            continue

        out = xyz_to_depth_and_normals(
            xyz_arr,
            prep,
            max_abs_coordinate=cfg.validation.max_abs_coordinate,
        )
        if stream_archive is not None:
            validate_silver_geometry_consistency(
                depth=out.depth, valid_mask=out.valid_mask, normals=out.normals,
            )

        # Verify spatial alignment with validated RGB dimensions
        aligned = True
        if vr is not None and vr.rgb_height is not None and vr.rgb_width is not None:
            aligned = out.depth.shape == (vr.rgb_height, vr.rgb_width)

        arrays = {
            "depth": out.depth,
            "valid_mask": out.valid_mask,
        }
        if out.normals is not None:
            arrays["normals"] = out.normals

        if active_tar is not None and budget is not None:
            bundle = category_root / "_silver" / "sample.npz"
            # Reserve the ZIP worst-case size for both the temporary bundle and TAR append.
            bound = sum(a.nbytes for a in arrays.values())
            bound += bound // 100 + 65536
            with budget.reserve_space(2 * bound, label=f"silver_bundle:{category}:{s.sample_id}"):
                try:
                    save_deterministic_npz(bundle, arrays)
                    npz_sha, npz_size = sha256_file(bundle), bundle.stat().st_size
                    if npz_size + 1024 > bound:
                        raise RuntimeError("Silver bundle exceeded its reserved byte bound")
                    _add_bundle(active_tar, bundle, member_rel)
                finally:
                    bundle.unlink(missing_ok=True)
                    bundle.with_suffix(".npz.part").unlink(missing_ok=True)
        else:
            save_deterministic_npz(local_npz, arrays)
            npz_sha, npz_size = sha256_file(local_npz), local_npz.stat().st_size

        # Save lightweight visual previews for first 3 samples per split/defect (keeps disk lean)
        if stream_archive is None and prep.save_depth_preview_png and s.sample_id in ("000", "001", "002"):
            preview_dir = silver_local_root / "_previews" / s.split / s.defect_type
            save_depth_preview_png(
                out.depth, out.valid_mask, preview_dir / f"{s.sample_id}_depth.png"
            )
            if prep.save_normal_preview_png and out.normals is not None and out.normal_reliable:
                save_normal_preview_png(out.normals, preview_dir / f"{s.sample_id}_normals.png")

        if out.normal_reliable:
            reliable_normals += 1

        arch = archive_map.get(s.bronze_archive_id) if s.bronze_archive_id else None
        source_uri = (
            f"{arch.remote_uri}#{s.xyz_relpath}" if arch is not None else f"bronze://{s.xyz_relpath}"
        )

        batch_records.append(
            {
                "silver": {
                    "sample_pk": s.sample_pk,
                    "run_id": run_id,
                    "preprocessing_version": prep.version,
                    "config_hash": cfg_hash,
                    "config_json": cfg_json,
                    "depth_relpath": local_bundle_rel,
                    "depth_remote_uri": addressable_remote_uri,
                    "shard_relpath": shard_rel,
                    "shard_member_path": member_rel,
                    "depth_sha256": npz_sha,
                    "depth_size_bytes": npz_size,
                    "normal_relpath": local_bundle_rel if out.normals is not None else None,
                    "normal_remote_uri": addressable_remote_uri if out.normals is not None else None,
                    "normal_sha256": npz_sha if out.normals is not None else None,
                    "normal_size_bytes": npz_size if out.normals is not None else None,
                    "normal_valid_ratio": out.normal_valid_ratio,
                    "normal_reliable": out.normal_reliable,
                    "valid_mask_relpath": local_bundle_rel,
                    "valid_mask_sha256": npz_sha,
                    "spatial_alignment_verified": aligned,
                    "status": "SUCCEEDED",
                },
                "manifest": {
                    "sample_pk": s.sample_pk,
                    "category_name": category,
                    "layer": "silver",
                    "modality": "depth_normals_bundle",
                    "relative_path": local_bundle_rel,
                    "remote_uri": addressable_remote_uri,
                    "size_bytes": npz_size,
                    "sha256": npz_sha,
                    "md5": None,
                    "status": "COMMITTED",
                    "run_id": run_id,
                },
                "lineage": {
                    "sample_pk": s.sample_pk,
                    "source_layer": "bronze",
                    "source_uri": source_uri,
                    "source_sha256": s.xyz_sha256 or "",
                    "target_layer": "silver",
                    "target_uri": addressable_remote_uri,
                    "target_sha256": npz_sha,
                    "transformation_name": "xyz_to_depth_and_normals",
                    "transformation_version": prep.version,
                    "config_hash": cfg_hash,
                    "run_id": run_id,
                },
            }
        )
        transformed += 1
        if stream_archive is None and len(batch_records) >= prep.batch_size:
            _flush_batch()

    _flush_batch()

    # Pack deterministic per-split .tar shards for efficient Drive & S3 upload
    shards_dir = silver_local_root / "_shards"
    for split_name in SPLITS if stream_archive is None else ():
        split_dir = silver_local_root / split_name
        if not split_dir.is_dir():
            continue
        shard_local = shards_dir / f"{split_name}.tar"
        n_members = _build_deterministic_split_shard(split_dir, shard_local)
        if n_members > 0:
            publish_shard(split_name, shard_local, n_members)

    # Write deterministic transformation config & shard manifest alongside Silver artifacts
    cfg_manifest = silver_local_root / "transform_config.json"
    cfg_manifest.write_text(
        json.dumps(
            {
                "category": category,
                "dataset_version": cfg.dataset_version,
                "preprocessing_version": prep.version,
                "config_hash": cfg_hash,
                "config": prep.canonical_dict(),
                "shards": shard_manifest,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    if upload_to_remote:
        cfg_rel = validate_workspace_path(f"{silver_rel_prefix}/transform_config.json")
        storage.upload_file(cfg_manifest, cfg_rel, overwrite=False)

    log.info(
        "silver_transform_completed",
        category=category,
        transformed=transformed,
        resumed_skipped=resumed_skipped,
        excluded=excluded,
        reliable_normals=reliable_normals,
    )
    return TransformSummary(
        category=category,
        preprocessing_version=prep.version,
        config_hash=cfg_hash,
        samples_transformed=transformed,
        samples_resumed_skipped=resumed_skipped,
        samples_excluded_quarantine=excluded,
        reliable_normals_count=reliable_normals,
        silver_remote_prefix_uri=storage.full_uri(silver_rel_prefix),
    )
