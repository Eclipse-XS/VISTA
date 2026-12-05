"""Audit the official MVTec 3D-AD categories against VISTA's live state."""

from __future__ import annotations

import argparse
import hashlib
import json
import ssl
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urlsplit

import httpx
import pyarrow.parquet as pq
from sqlalchemy import select

from vista.analytics.gold_publisher import resolve_latest_snapshot_dir
from vista.config import VistaConfig
from vista.contracts.dataset import VistaMultimodalDataset
from vista.contracts.schemas import (
    CONTRACT_VERSION,
    validate_silver_geometry_consistency,
    verify_snapshot_directory,
)
from vista.ingestion.catalog import OFFICIAL_CATEGORIES, probe_category_source
from vista.metadata.database import (
    DatabaseSessionManager,
    create_db_engine,
    verify_schema_migrations,
)
from vista.metadata.models import (
    ArtifactLineage,
    BronzeArchive,
    FileManifest,
    GoldSnapshot,
    MLNormalizedFeature,
    NormalizationArtifact,
    QualityMetric,
    Sample,
    SilverArtifact,
    ValidationResult,
)
from vista.quality.audit import verify_normalization_values, verify_sample_numerics
from vista.quality.normalization import (
    ML_NORMALIZED_FEATURE_MAP,
    fit_train_only_normalizer,
)
from vista.storage import LocalCacheBudgetManager, build_storage_backend
from vista.storage.base import (
    DiskBudgetExceededError,
    RemoteObjectInfo,
    StorageBackend,
    StorageError,
    md5_file,
    sha256_file,
)
from vista.storage.paths import (
    bronze_archive_path,
    bronze_manifest_path,
    gold_snapshot_file_path,
    silver_category_prefix,
)
from vista.validation.rules import is_ml_eligible_validation, quality_supports_ml

GATES = (
    "Source",
    "Bronze",
    "Validate",
    "Silver",
    "Quality",
    "Norm",
    "Gold",
    "dbt",
    "ML Loader",
    "Recovery",
)


def _publisher_links() -> set[str]:
    class DownloadLinks(HTMLParser):
        links: set[str]

        def __init__(self) -> None:
            super().__init__()
            self.links = set()

        def handle_starttag(self, tag, attrs):
            if tag == "a":
                href = dict(attrs).get("href") or ""
                if href.startswith("https://") and href.endswith(".tar.xz"):
                    self.links.add(href)

    url = "https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad/downloads"
    with httpx.Client(verify=ssl.create_default_context(), timeout=15) as client:
        response = client.get(url)
        response.raise_for_status()
    parser = DownloadLinks()
    parser.feed(response.text)
    return parser.links


def _matches(obj: RemoteObjectInfo | None, size: int, md5: str | None) -> bool:
    return bool(obj and not obj.is_dir and obj.size_bytes == size and md5 and obj.md5 == md5)


def _metadata(cfg: VistaConfig) -> dict[str, Any]:
    prep, validation, quality = cfg.preprocessing, cfg.validation, cfg.quality
    engine = create_db_engine(cfg.database)
    try:
        schema = verify_schema_migrations(engine)
        if not schema["ok"]:
            raise RuntimeError(f"PostgreSQL schema verification failed: {schema}")
        with DatabaseSessionManager(engine).read_only_snapshot_session() as session:

            def rows(query):
                records = list(session.scalars(query))
                for record in records:
                    session.expunge(record)
                return records

            samples = rows(select(Sample).where(Sample.dataset_version == cfg.dataset_version))
            keys = [sample.sample_pk for sample in samples]
            return {
                "schema": schema,
                "samples": samples,
                "archives": rows(
                    select(BronzeArchive).where(
                        BronzeArchive.dataset_version == cfg.dataset_version
                    )
                ),
                "validation": rows(
                    select(ValidationResult).where(
                        ValidationResult.sample_pk.in_(keys),
                        ValidationResult.validation_version == validation.rules_version,
                        ValidationResult.validation_config_hash == validation.config_hash,
                    )
                ),
                "silver": rows(
                    select(SilverArtifact).where(
                        SilverArtifact.sample_pk.in_(keys),
                        SilverArtifact.preprocessing_version == prep.version,
                        SilverArtifact.config_hash == prep.config_hash,
                    )
                ),
                "shards": rows(
                    select(FileManifest).where(
                        FileManifest.layer == "silver",
                        FileManifest.modality.like("silver_shard_%"),
                        FileManifest.status == "COMMITTED",
                    )
                ),
                "lineage": rows(
                    select(ArtifactLineage).where(
                        ArtifactLineage.sample_pk.in_(keys),
                        ArtifactLineage.target_layer == "silver",
                        ArtifactLineage.transformation_version == prep.version,
                        ArtifactLineage.config_hash == prep.config_hash,
                    )
                ),
                "quality": rows(
                    select(QualityMetric).where(
                        QualityMetric.sample_pk.in_(keys),
                        QualityMetric.preprocessing_version == prep.version,
                        QualityMetric.config_hash == prep.config_hash,
                        QualityMetric.quality_extractor_version == quality.extractor_version,
                        QualityMetric.quality_config_hash == quality.config_hash,
                        QualityMetric.fg_method_version == quality.fg_method_version,
                    )
                ),
                "norm": rows(
                    select(NormalizationArtifact).where(
                        NormalizationArtifact.dataset_version == cfg.dataset_version,
                        NormalizationArtifact.preprocessing_version == prep.version,
                        NormalizationArtifact.config_hash == prep.config_hash,
                        NormalizationArtifact.quality_extractor_version
                        == quality.extractor_version,
                        NormalizationArtifact.quality_config_hash == quality.config_hash,
                        NormalizationArtifact.fg_method_version == quality.fg_method_version,
                        NormalizationArtifact.norm_version == quality.norm_version,
                    )
                ),
                "features": rows(
                    select(MLNormalizedFeature).where(
                        MLNormalizedFeature.sample_pk.in_(keys),
                        MLNormalizedFeature.preprocessing_version == prep.version,
                        MLNormalizedFeature.config_hash == prep.config_hash,
                        MLNormalizedFeature.quality_config_hash == quality.config_hash,
                    )
                ),
                "snapshots": rows(
                    select(GoldSnapshot).where(
                        GoldSnapshot.status == "COMMITTED",
                        GoldSnapshot.dataset_version == cfg.dataset_version,
                    )
                ),
            }
    finally:
        engine.dispose()


def _audit_bronze(cfg, storage, remote, category, samples, archives) -> tuple[str, str]:
    if not archives:
        return "NOT VERIFIED", "No PostgreSQL Bronze archive checkpoint"
    if len(archives) != 1:
        return "FAIL", "Multiple archives for one category and dataset version"
    archive = archives[0]
    spec = cfg.categories[category]
    path = bronze_archive_path(category, spec.archive_filename, dataset_version=cfg.dataset_version)
    if (
        archive.source_url != spec.url
        or archive.remote_uri != storage.full_uri(path)
        or archive.status != "VERIFIED"
    ):
        return "FAIL", "Archive source, status or remote URI disagrees with the catalog"
    if not _matches(remote.get(path), archive.size_bytes, archive.md5):
        return "FAIL", "Drive archive size or MD5 differs from PostgreSQL"
    manifest_path = bronze_manifest_path(
        category, f"manifest_{archive.sha256[:12]}.json", dataset_version=cfg.dataset_version
    )
    manifest = json.loads(storage.read_bytes(manifest_path, max_bytes=8 * 1024**2))
    fields = (
        "split",
        "defect_type",
        "sample_id",
        "rgb_relpath",
        "rgb_sha256",
        "xyz_relpath",
        "xyz_sha256",
        "gt_relpath",
        "gt_sha256",
    )
    expected = {s.sample_key: tuple(getattr(s, field) for field in fields) for s in samples}
    actual = {s["sample_key"]: tuple(s.get(field) for field in fields) for s in manifest["samples"]}
    if (
        manifest["archive_sha256"] != archive.sha256
        or manifest["archive_md5"] != archive.md5
        or manifest["archive_size_bytes"] != archive.size_bytes
        or manifest["category"] != category
        or manifest["dataset_version"] != cfg.dataset_version
        or manifest["source_url"] != spec.url
        or manifest["archive_remote_uri"] != archive.remote_uri
        or manifest["sample_count"] != len(expected)
        or len(manifest["samples"]) != len(expected)
        or not expected
        or set(s.split for s in samples) != {"train", "validation", "test"}
        or any(s.bronze_archive_id != archive.archive_id for s in samples)
        or actual != expected
    ):
        return "FAIL", "Immutable Bronze inventory and PostgreSQL disagree"
    return (
        "PASS",
        "Remote size and MD5 match registered archive. Immutable sample inventory reconciles.",
    )


def _audit_silver(
    cfg, storage, remote, category, samples, artifacts, shards, lineage
) -> tuple[str, str]:
    if not artifacts or not shards:
        return "NOT VERIFIED", "Silver artifact and shard metadata are required"
    prefix = silver_category_prefix(
        cfg.preprocessing.version,
        cfg.preprocessing.config_hash,
        category,
        dataset_version=cfg.dataset_version,
    )
    transform = json.loads(
        storage.read_bytes(f"{prefix}/transform_config.json", max_bytes=8 * 1024**2)
    )
    manifest_paths = {shard.relative_path: shard for shard in shards}
    sample_by_pk = {s.sample_pk: s for s in samples}
    lineage_keys = {(r.sample_pk, r.target_uri, r.target_sha256, r.source_sha256) for r in lineage}
    counts = Counter(a.shard_relpath for a in artifacts)
    if set(counts) != set(manifest_paths):
        return "FAIL", "Silver members and registered shard paths disagree"
    unverified_hashes = []
    checked_paths = set()
    for split, details in transform["shards"].items():
        path = details.get("relative_path") or f"{prefix}/shards/{split}.tar"
        checked_paths.add(path)
        shard = manifest_paths.get(path)
        obj = remote.get(path)
        if (
            shard is None
            or obj is None
            or obj.size_bytes != shard.size_bytes
            or shard.sha256 != details["sha256"]
            or shard.size_bytes != details["size_bytes"]
            or counts[path] != details["members"]
            or details["remote_uri"] != storage.full_uri(path)
        ):
            return "FAIL", f"Silver shard integrity or member count mismatch at {path}"
        checksum = shard.md5 or details.get("md5")
        if not checksum:
            unverified_hashes.append(path)
        elif not _matches(obj, shard.size_bytes, checksum):
            return "FAIL", f"Silver shard checksum mismatch at {path}"
    if set(manifest_paths) != checked_paths:
        return "FAIL", "Transform manifest does not cover each registered shard"
    for artifact in artifacts:
        sample = sample_by_pk[artifact.sample_pk]
        member = f"{sample.defect_type}/{sample.sample_id}.npz"
        if (
            artifact.status != "SUCCEEDED"
            or not artifact.spatial_alignment_verified
            or artifact.shard_member_path != member
            or artifact.depth_remote_uri != f"{storage.full_uri(artifact.shard_relpath)}#{member}"
            or (
                artifact.sample_pk,
                artifact.depth_remote_uri,
                artifact.depth_sha256,
                sample.xyz_sha256,
            )
            not in lineage_keys
        ):
            return "FAIL", f"Silver sample or lineage mismatch for {sample.sample_key}"
    if unverified_hashes:
        return "PARTIAL", "Legacy shard manifests require SHA-256 readback through recovery."
    return "PASS", "Committed shard checksums, sample references and XYZ lineage reconcile."


def _audit_norm(cfg, category, samples, validation, metrics, norms, features, *, deep=False) -> tuple[str, str]:
    if len(norms) != 1:
        return ("FAIL" if norms else "NOT VERIFIED"), f"Found {len(norms)} active normalizers"
    norm = norms[0]
    fields = [raw for raw, _ in ML_NORMALIZED_FEATURE_MAP]
    eligible = {
        pk for pk, row in metrics.items()
        if is_ml_eligible_validation(validation.get(pk))
        and quality_supports_ml(row.valid_point_ratio, row.rgb_brightness_mean)
    }
    train = [
        {
            **{key: getattr(metrics[s.sample_pk], key) for key in fields},
            "sample_pk": s.sample_pk,
            "sample_key": s.sample_key,
            "split": s.split,
            "rgb_sha256": s.rgb_sha256,
            "xyz_sha256": s.xyz_sha256,
            "is_cross_split_leak": False,
        }
        for s in sorted(samples, key=lambda sample: (sample.defect_type, sample.sample_id))
        if s.split == "train"
        and s.sample_pk in eligible
    ]
    if not train:
        return "FAIL", "No eligible training records for the active normalizer"
    bundle = fit_train_only_normalizer(
        dataset_version=cfg.dataset_version,
        category_name=category,
        preprocessing_version=cfg.preprocessing.version,
        config_hash=cfg.preprocessing.config_hash,
        train_samples=train,
        eligible_statuses=("PASS", "WARN"),
        norm_version=cfg.quality.norm_version,
        quality_extractor_version=cfg.quality.extractor_version,
        quality_config_hash=cfg.quality.config_hash,
        fg_method_version=cfg.quality.fg_method_version,
    )
    if (
        norm.train_manifest_hash != bundle.train_manifest_hash
        or norm.params_sha256 != bundle.params_sha256
        or norm.train_sample_count != bundle.train_sample_count
        or hashlib.sha256(
            json.dumps(json.loads(norm.params_json), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        != norm.params_sha256
        or Counter(x.sample_pk for x in features) != Counter(eligible)
        or any(
            x.norm_artifact_id != norm.norm_artifact_id
            or x.train_manifest_hash != bundle.train_manifest_hash
            for x in features
        )
    ):
        return "FAIL", "Stored normalization did not match an independent train-only fit"
    if deep:
        try:
            verify_normalization_values(train, metrics, features, json.loads(norm.params_json), cfg.quality.outlier_robust_z_threshold)
        except (KeyError, TypeError, ValueError) as exc:
            return "FAIL", str(exc)
    return "PASS", (
        f"Recomputed normalization from {len(train)} eligible training samples."
        + (f" Independently checked all {len(features)} frozen feature rows." if deep else "")
    )


def _audit_gold(cfg, metadata, remote, snapshot_dir, *, storage=None) -> dict[str, Any]:
    verification = verify_snapshot_directory(snapshot_dir)
    document = json.loads((snapshot_dir / "manifest.json").read_text(encoding="utf-8"))
    snapshot_id = verification.snapshot_id
    registered = next((s for s in metadata["snapshots"] if s.snapshot_id == snapshot_id), None)
    filenames = ["manifest.json", "schemas.json", *(f"{table}.parquet" for table in document["artifacts"])]
    verified_files = []
    for name in filenames:
        file = snapshot_dir / name
        path = gold_snapshot_file_path(snapshot_id, name)
        info = remote.get(path)
        if info is not None and (
            storage.matches_local_file(file, info, path) if storage is not None
            else _matches(info, file.stat().st_size, md5_file(file))
        ):
            verified_files.append(name)
    remote_ok = len(verified_files) == len(filenames)
    gold_rows = pq.read_table(
        snapshot_dir / "samples.parquet", columns=["sample_key", "category_name", "split"]
    ).to_pylist()
    expected = Counter((s.sample_key, s.category_name, s.split) for s in metadata["samples"])
    observed = Counter((s["sample_key"], s["category_name"], s["split"]) for s in gold_rows)
    complete = (
        registered is not None
        and registered.manifest_sha256 == verification.manifest_sha256
        and document["dataset_version"] == cfg.dataset_version
        and document["contract_version"] == CONTRACT_VERSION
        and sorted(document["categories"]) == list(OFFICIAL_CATEGORIES)
        and expected == observed
        and remote_ok
    )
    return {
        "snapshot_id": snapshot_id,
        "manifest_sha256": verification.manifest_sha256,
        "contract_version": document["contract_version"],
        "categories": document["categories"],
        "remote_matches": remote_ok,
        "verified_remote_objects": verified_files,
        "complete": complete,
        "indexed_samples": len(gold_rows),
        "tables": {name: artifact["row_count"] for name, artifact in document["artifacts"].items()},
    }


def _audit_dbt(cfg, snapshot, warehouse: Path, manifest: Path, categories) -> dict[str, Any]:
    import duckdb

    if not warehouse.is_file():
        raise FileNotFoundError(warehouse)
    document = json.loads(manifest.read_text(encoding="utf-8"))
    if (
        document["gold_snapshot_id"] != snapshot["snapshot_id"]
        or document["gold_manifest_sha256"] != snapshot["manifest_sha256"]
        or set(
            document["domain_a_immutable_dataset_analytics"]["sql_files"]
            + document["domain_b_mutable_operational_telemetry"]["sql_files"]
        )
        != {query.name for query in (cfg.project_root / "analytics" / "sql").glob("*.sql")}
    ):
        raise ValueError(
            "Analytical run manifest has a different snapshot or incomplete SQL execution"
        )
    with duckdb.connect(str(warehouse), read_only=True) as connection:
        rows = connection.execute(
            "select category_name, split, sample_count from main.mart_dataset_inventory"
        ).fetchall()
    expected = {
        (category["category_name"], split): category[f"{split}_count"]
        for category in categories
        if category["category_name"] in snapshot["categories"]
        for split in ("train", "validation", "test")
    }
    if (
        len(rows) != len(expected)
        or {(name, split): count for name, split, count in rows} != expected
    ):
        raise ValueError("dbt inventory counts disagree with PostgreSQL at category/split grain")
    return {
        "warehouse": str(warehouse),
        "report_manifest": str(manifest),
        "rows": len(rows),
        "queries": len(
            document["domain_a_immutable_dataset_analytics"]["sql_files"]
            + document["domain_b_mutable_operational_telemetry"]["sql_files"]
        ),
        "dbt_revision": document["dbt_project_revision"],
        "sql_revision": document["analytical_sql_revision"],
        "report_revision": document["report_generator_revision"],
        "telemetry_cutoff_utc": document["domain_b_mutable_operational_telemetry"][
            "telemetry_cutoff_utc"
        ],
        "generated_at": document["generated_at"],
    }


def _cold_load(
    cfg, storage, snapshot_dir: Path, name: str, budget: LocalCacheBudgetManager, *, deep_metrics=None,
) -> dict[str, Any]:
    import numpy as np

    evaluation = pq.read_table(
        snapshot_dir / "evaluation_samples.parquet",
        filters=[("category_name", "=", name)],
        columns=["sample_key", "is_anomalous_benchmark", "gt_sha256"],
    ).to_pylist()
    evaluation.sort(key=lambda row: row["sample_key"])
    if not evaluation:
        raise ValueError(f"No eligible test samples for {name}")
    remaining = (
        budget.max_cache_bytes - budget.current_cache_bytes() - budget.active_reserved_bytes()
    )
    if remaining <= 0:
        raise DiskBudgetExceededError("No shared cache capacity available for cold recovery")
    selected = next(
        (
            index
            for index, row in enumerate(evaluation)
            if row["is_anomalous_benchmark"] and row["gt_sha256"]
        ),
        0,
    )
    # A new directory makes the cache cold while preserving every existing local copy.
    with TemporaryDirectory(prefix=f"cold-{name}-", dir=cfg.storage.local_cache_dir) as temp:
        root = Path(temp)
        kwargs = dict(
            snapshot_dir=snapshot_dir,
            category=name,
            storage_backend=storage,
            local_bronze_root=root / "bronze",
            local_silver_root=root / "silver",
            local_cache_dir=root / "cache",
            max_cache_gb=remaining / 1024**3,
            min_free_disk_gb=cfg.min_free_disk_gb,
            keep_downloaded_archives=True,
            hydrate_mode="sample",
        )
        manifest = json.loads((snapshot_dir / "manifest.json").read_text(encoding="utf-8"))
        shards = {
            shard["split"]: shard
            for shard in manifest.get("silver_shards", [])
            if shard["category_name"] == name
        }
        verified_shards = {}

        def check_shard(split: str) -> None:
            shard = shards[split]
            path = shard["relative_path"]
            local = root / "cache" / "shards" / path.removeprefix("silver/")
            if local.stat().st_size != shard["size_bytes"] or sha256_file(local) != shard["sha256"]:
                raise ValueError(f"Restored shard failed independent SHA-256 verification: {path}")
            verified_shards[path] = shard["sha256"]

        train = VistaMultimodalDataset(partition="train", include_xyz=True, **kwargs)[0]
        check_shard("train")
        rgb_only = VistaMultimodalDataset(partition="train", include_xyz=False, **kwargs)[0]
        if (
            train.sample_key != rgb_only.sample_key
            or train.xyz is None
            or train.xyz_metadata is None
            or rgb_only.xyz is not None
            or train.gt_mask is not None
            or train.defect_type is not None
            or not train.train_manifest_hash
        ):
            raise ValueError(
                "Training sample violated XYZ, normalization or evaluation isolation contract"
            )
        for field in ("rgb", "depth", "valid_mask", "normals"):
            np.testing.assert_array_equal(getattr(train, field), getattr(rgb_only, field))
        test = VistaMultimodalDataset(partition="test", include_benchmark_labels=True, **kwargs)[
            selected
        ]
        check_shard("test")
        validation = VistaMultimodalDataset(partition="validation", **kwargs)[0]
        check_shard("validation")
        geometry = {
            sample.partition: validate_silver_geometry_consistency(
                depth=sample.depth,
                valid_mask=sample.valid_mask,
                normals=sample.normals,
            )
            for sample in (train, validation, test)
        }
        if test.sample_key != evaluation[selected]["sample_key"]:
            raise ValueError("Evaluation inventory and loader disagree on sample identity")
        if evaluation[selected]["gt_sha256"] and (
            test.gt_mask is None or test.gt_mask.shape != test.depth.shape
        ):
            raise ValueError("Evaluation mask failed cold-cache recovery")
        return {
            "training_sample": train.sample_key,
            "evaluation_sample": test.sample_key,
            "xyz_sha256": train.xyz_metadata.source_xyz_sha256,
            "train_manifest_hash": train.train_manifest_hash,
            "evaluation_gt_sha256": evaluation[selected]["gt_sha256"],
            "evaluation_gt_recovered": test.gt_mask is not None,
            "validation_sample": validation.sample_key,
            "verified_shards": verified_shards,
            "geometry": geometry,
            **({"raw_numeric_audit": verify_sample_numerics(cfg, train, deep_metrics[train.sample_key])}
               if deep_metrics is not None else {}),
        }


def _category(
    cfg: VistaConfig, storage: StorageBackend, metadata, remote, name, checked_at, *, deep=False
) -> dict[str, Any]:
    spec = cfg.categories.get(name)
    gates = dict.fromkeys(GATES, "NOT VERIFIED")
    record: dict[str, Any] = {
        "category_name": name,
        "dataset_version": cfg.dataset_version,
        "gates": gates,
        "evidence": {},
    }
    if spec is None:
        gates["Source"] = "FAIL"
        return record

    source = probe_category_source(spec)
    record.update(
        source_url=spec.url,
        source_archive_name=spec.archive_filename,
        source_archive_bytes=source.content_length,
    )
    gates["Source"] = "PARTIAL" if source.reachable and source.content_length else "BLOCKED"
    record["evidence"]["Source"] = source.error or f"HTTP {source.status_code}"
    if metadata is None:
        return record
    samples = [s for s in metadata["samples"] if s.category_name == name]
    ids = {s.sample_pk for s in samples}
    archives = [a for a in metadata["archives"] if a.category_name == name]
    validation = {v.sample_pk: v for v in metadata["validation"] if v.sample_pk in ids}
    silver = [a for a in metadata["silver"] if a.sample_pk in ids]
    metrics = {m.sample_pk: m for m in metadata["quality"] if m.sample_pk in ids}
    prefix = silver_category_prefix(
        cfg.preprocessing.version,
        cfg.preprocessing.config_hash,
        name,
        dataset_version=cfg.dataset_version,
    )
    shards = [s for s in metadata["shards"] if s.relative_path.startswith(f"{prefix}/")]
    counts = Counter(s.split for s in samples)
    record.update(
        sample_count=len(samples),
        train_count=counts["train"],
        validation_count=counts["validation"],
        test_count=counts["test"],
        normal_test_count=sum(s.split == "test" and s.defect_type == "good" for s in samples),
        anomalous_test_count=sum(s.split == "test" and s.defect_type != "good" for s in samples),
        validation_outcomes=dict(Counter(v.status for v in validation.values())),
        silver_shard_count=len(shards),
        silver_bytes=sum(s.size_bytes for s in shards),
        source_archive_sha256=archives[0].sha256 if len(archives) == 1 else None,
        bronze_remote_uri=archives[0].remote_uri if len(archives) == 1 else None,
        last_verified_at=checked_at,
    )
    if not samples and not archives:
        return record
    for gate, verifier in (
        ("Bronze", lambda: _audit_bronze(cfg, storage, remote, name, samples, archives)),
        (
            "Silver",
            lambda: _audit_silver(
                cfg, storage, remote, name, samples, silver, shards, metadata["lineage"]
            ),
        ),
        (
            "Norm",
            lambda: _audit_norm(
                cfg,
                name,
                samples,
                validation,
                metrics,
                [n for n in metadata["norm"] if n.category_name == name],
                [x for x in metadata["features"] if x.sample_pk in ids],
                deep=deep,
            ),
        ),
    ):
        try:
            gates[gate], record["evidence"][gate] = verifier()
        except StorageError as exc:
            gates[gate], record["evidence"][gate] = "BLOCKED", str(exc)
        except (ValueError, KeyError, OSError) as exc:
            gates[gate], record["evidence"][gate] = "FAIL", str(exc)
    if gates["Bronze"] == "PASS":
        if source.reachable and source.content_length == archives[0].size_bytes:
            gates["Source"] = "PASS"
        elif source.reachable:
            gates["Source"] = "FAIL"
    if ids == set(validation):
        gates["Validate"] = (
            "PASS"
            if all(
                v.status in ("PASS", "WARN", "QUARANTINE", "FAIL")
                and (v.status in ("PASS", "WARN") or v.quarantine_reason)
                for v in validation.values()
            )
            else "FAIL"
        )
        eligible = {
            pk
            for pk, v in validation.items()
            if is_ml_eligible_validation(v)
        }
        decoded = {
            pk
            for pk, v in validation.items()
            if v.rgb_decoded
            and v.xyz_decoded
            and v.spatial_aligned
            and v.xyz_channels == cfg.validation.expected_xyz_channels
        }
        gates["Quality"] = "PASS" if decoded and decoded == set(metrics) else "FAIL"
        if Counter(a.sample_pk for a in silver) != Counter(eligible) and gates["Silver"] == "PASS":
            gates["Silver"] = "FAIL"
            record["evidence"]["Silver"] = (
                "Silver sample keys do not equal the validation-eligible inventory"
            )
    else:
        gates["Validate"] = "PARTIAL"
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--snapshot-dir", type=Path)
    parser.add_argument("--analytical-manifest", type=Path)
    parser.add_argument("--duckdb-path", type=Path)
    parser.add_argument("--cold-recovery", action="store_true")
    parser.add_argument("--deep", action="store_true", help="Independently recompute numerical outputs and test cold recovery.")
    parser.add_argument("--deep-category", action="append", choices=OFFICIAL_CATEGORIES,
                        help="Limit deep raw-sample and cold-cache readback to these categories.")
    parser.add_argument(
        "--prepublish",
        action="store_true",
        help="Require all ten categories through normalization.",
    )
    args = parser.parse_args()
    if bool(args.analytical_manifest) != bool(args.duckdb_path):
        parser.error("--duckdb-path and --analytical-manifest must be supplied together")
    if args.deep_category and not args.deep:
        parser.error("--deep-category requires --deep")
    if args.deep and args.prepublish:
        parser.error("--deep requires a published snapshot")
    cfg = VistaConfig.load()
    storage = build_storage_backend(cfg.storage)
    checked_at = datetime.now(timezone.utc).isoformat()
    budget = LocalCacheBudgetManager(
        state_dir=cfg.storage.local_cache_dir,
        managed_roots=(cfg.storage.local_cache_dir, cfg.local_bronze_dir, cfg.local_silver_dir),
        max_cache_bytes=int(cfg.max_local_cache_gb * 1024**3),
        min_free_disk_bytes=int(cfg.min_free_disk_gb * 1024**3),
    )
    report: dict[str, Any] = {
        "checked_at": checked_at,
        "audit_level": "deep" if args.deep else "fast",
        "dataset_version": cfg.dataset_version,
        "workspace": storage.workspace_uri,
        "resources": {
            "cache_bytes": budget.current_cache_bytes(),
            "reserved_bytes": budget.active_reserved_bytes(),
            "free_disk_bytes": budget.free_disk_bytes(),
            "max_cache_bytes": budget.max_cache_bytes,
        },
        "errors": {},
    }
    metadata = None
    remote = {}
    try:
        metadata = _metadata(cfg)
        report["postgres"] = metadata["schema"]
    except Exception as exc:  # report remains useful when an infrastructure dependency is down
        report["errors"]["postgres"] = f"{type(exc).__name__}: {exc}"
    try:
        remote = {x.path: x for x in storage.list_entries(max_depth=8) if not x.is_dir}
    except StorageError as exc:
        report["errors"]["storage"] = str(exc)
    categories = [
        _category(cfg, storage, metadata, remote, name, checked_at, deep=args.deep)
        for name in OFFICIAL_CATEGORIES
    ]
    deep_metrics = None
    if metadata is not None:
        if args.deep:
            by_pk = {row.sample_pk: row for row in metadata["quality"]}
            deep_metrics = {row.sample_key: by_pk[row.sample_pk] for row in metadata["samples"] if row.sample_pk in by_pk}
        by_name = {category["category_name"]: category for category in categories}
        unexpected = sorted(
            {sample.category_name for sample in metadata["samples"]} - by_name.keys()
        )
        if unexpected:
            report["errors"]["category_scope"] = f"Unexpected PostgreSQL categories: {unexpected}"
        validated = {record.sample_pk: record for record in metadata["validation"]}
        groups = defaultdict(list)
        for sample in metadata["samples"]:
            for modality in ("rgb", "xyz"):
                digest = getattr(sample, f"{modality}_sha256")
                if digest:
                    groups[(modality, digest)].append(sample)
        overlaps = []
        for (modality, digest), group in groups.items():
            if len({s.category_name for s in group}) < 2:
                continue
            splits = {s.split for s in group}
            isolated = all(
                s.sample_pk in validated and validated[s.sample_pk].status in ("QUARANTINE", "FAIL")
                for s in group
            )
            leaks = "test" in splits and bool(splits & {"train", "validation"}) and not isolated
            overlaps.append(
                {
                    "modality": modality,
                    "sha256": digest,
                    "sample_keys": sorted(s.sample_key for s in group),
                    "unisolated_test_overlap": leaks,
                }
            )
            if leaks:
                for sample in group:
                    if sample.category_name not in by_name:
                        continue
                    by_name[sample.category_name]["gates"]["Validate"] = "FAIL"
                    by_name[sample.category_name]["evidence"]["Validate"] = (
                        "Unisolated exact cross-category test overlap"
                    )
        report["cross_category_exact_duplicates"] = overlaps
    try:
        published_links = _publisher_links()
        for category in categories:
            if category.get("source_url") in published_links:
                continue
            current = sorted(url for url in published_links
                             if Path(urlsplit(url).path).name == category.get("source_archive_name"))
            if len(current) != 1:
                category["gates"]["Source"] = "BLOCKED"
                category["evidence"]["Source"] = {
                    "reason": "No unique category archive in current publisher listing",
                    "legacy_probe": category["evidence"].get("Source"),
                }
                continue
            current_url = current[0]
            spec = cfg.categories[category["category_name"]]
            probe = probe_category_source(replace(spec, url=current_url))
            archive = next((
                row for row in metadata["archives"] if row.category_name == spec.name
            ), None) if metadata else None
            category["published_source_url"] = current_url
            if archive and probe.reachable and probe.content_length == archive.size_bytes and category["gates"]["Bronze"] == "PASS":
                category["gates"]["Source"] = "PASS"
                category["source_archive_bytes"] = probe.content_length
                category["evidence"]["Source"] = {
                    "authenticated_publisher_bytes": probe.content_length,
                    "registered_archive_sha256": archive.sha256,
                    "publisher_reference_sha256": None,
                }
            else:
                category["gates"]["Source"] = "BLOCKED" if not probe.reachable else "FAIL"
                category["evidence"]["Source"] = probe.error or "Current publisher archive size or durable identity differs"
    except httpx.HTTPError as exc:
        report["errors"]["source_catalog"] = f"{type(exc).__name__}: {exc}"
        for category in categories:
            category["gates"]["Source"] = "BLOCKED"
    report["categories"] = categories
    if metadata is not None:
        try:
            snapshot_dir = args.snapshot_dir or resolve_latest_snapshot_dir(cfg)
            report["gold"] = _audit_gold(cfg, metadata, remote, snapshot_dir, storage=storage)
            for category in categories:
                if category["category_name"] in report["gold"]["categories"]:
                    category["gates"]["Gold"] = "PASS" if report["gold"]["complete"] else "PARTIAL"
        except Exception as exc:  # invalid snapshots must not stop inventory reporting
            report["errors"]["gold"] = f"{type(exc).__name__}: {exc}"
        if "gold" in report:
            if args.analytical_manifest:
                try:
                    report["analytics"] = _audit_dbt(
                        cfg, report["gold"], args.duckdb_path, args.analytical_manifest, categories
                    )
                except Exception as exc:
                    report["errors"]["dbt"] = f"{type(exc).__name__}: {exc}"
            for category in categories:
                name = category["category_name"]
                if name not in report["gold"]["categories"]:
                    continue
                if "analytics" in report:
                    category["gates"]["dbt"] = "PASS"
                elif "dbt" in report["errors"]:
                    category["gates"]["dbt"] = "FAIL"
                if args.cold_recovery or (args.deep and (not args.deep_category or name in args.deep_category)):
                    try:
                        cold = _cold_load(cfg, storage, snapshot_dir, name, budget, deep_metrics=deep_metrics)
                        category["evidence"]["Recovery"] = cold
                        category["gates"]["Recovery"] = category["gates"]["ML Loader"] = "PASS"
                        prefix = silver_category_prefix(
                            cfg.preprocessing.version,
                            cfg.preprocessing.config_hash,
                            name,
                            dataset_version=cfg.dataset_version,
                        )
                        shard_digests = {
                            s.relative_path: s.sha256
                            for s in metadata["shards"]
                            if s.relative_path.startswith(f"{prefix}/")
                        }
                        if (
                            category["gates"]["Silver"] == "PARTIAL"
                            and shard_digests
                            and cold["verified_shards"] == shard_digests
                        ):
                            category["gates"]["Silver"] = "PASS"
                            category["evidence"]["Silver"] = (
                                "All legacy shards matched PostgreSQL SHA-256 on cold readback."
                            )
                    except StorageError as exc:
                        category["gates"]["Recovery"] = category["gates"]["ML Loader"] = "BLOCKED"
                        category["evidence"]["Recovery"] = str(exc)
                    except Exception as exc:
                        category["gates"]["Recovery"] = category["gates"]["ML Loader"] = "FAIL"
                        category["evidence"]["Recovery"] = f"{type(exc).__name__}: {exc}"
                        if args.deep and isinstance(exc, (AssertionError, ValueError)):
                            category["gates"]["Quality"] = "FAIL"
    for category in categories:
        if "postgres" in report["errors"]:
            for gate in ("Bronze", "Validate", "Silver", "Quality", "Norm", "Gold"):
                category["gates"][gate] = "BLOCKED"
        elif "storage" in report["errors"]:
            for gate in ("Bronze", "Silver", "Gold"):
                category["gates"][gate] = "BLOCKED"
    report["fully_verified"] = sum(
        all(value == "PASS" for value in c["gates"].values()) for c in categories
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "coverage.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    headings = ("Category", *GATES)
    markdown = [
        "# MVTec 3D-AD coverage",
        "",
        f"Checked at {checked_at}. Fully verified {report['fully_verified']}/10.",
        "",
        "| " + " | ".join(headings) + " |",
        "| " + " | ".join("---" for _ in headings) + " |",
    ]
    markdown.extend(
        "| " + " | ".join((c["category_name"], *(c["gates"][g] for g in GATES))) + " |"
        for c in categories
    )
    markdown.extend(
        [
            "",
            "The JSON contains category counts, checksums, verification evidence and infrastructure errors.",
        ]
    )
    (args.output_dir / "coverage.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    required = GATES[:6] if args.prepublish else GATES
    complete = "category_scope" not in report["errors"] and all(
        all(c["gates"][g] == "PASS" for g in required) for c in categories
    )
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
