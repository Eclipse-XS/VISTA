"""Database engine, session management, and idempotent schema initialization/migration."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from sqlalchemy import Connection, Engine, create_engine, inspect, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.schema import CheckConstraint, ForeignKeyConstraint, UniqueConstraint

from vista.config import (
    DEFAULT_QUALITY_CONFIG_HASH,
    DEFAULT_VALIDATION_CONFIG_HASH,
    DatabaseConfig,
)
from vista.metadata.models import Base

SCHEMA_VERSION = "002_transformation_versioning_and_constraints"

# Additive column migrations to keep existing local PostgreSQL metadata databases backward-compatible
_ADDITIVE_MIGRATIONS: dict[str, list[tuple[str, str]]] = {
    "stage_runs": [
        ("attempt_number", "INTEGER NOT NULL DEFAULT 1"),
        ("is_retry", "BOOLEAN NOT NULL DEFAULT FALSE"),
    ],
    "gold_exports": [
        ("snapshot_id", "VARCHAR(128)"),
    ],
    "silver_artifacts": [
        ("shard_relpath", "TEXT"),
        ("shard_member_path", "TEXT"),
    ],
    "validation_results": [
        ("validation_config_hash", f"VARCHAR(64) NOT NULL DEFAULT '{DEFAULT_VALIDATION_CONFIG_HASH}'"),
        ("validation_config_json", "TEXT"),
    ],
    "quality_metrics": [
        ("quality_extractor_version", "VARCHAR(32) NOT NULL DEFAULT 'qual_v1'"),
        ("quality_config_hash", f"VARCHAR(64) NOT NULL DEFAULT '{DEFAULT_QUALITY_CONFIG_HASH}'"),
        ("quality_config_json", "TEXT"),
        ("fg_method_version", "VARCHAR(32)"),
        ("fg_area_ratio", "DOUBLE PRECISION"),
        ("fg_3d_area_ratio", "DOUBLE PRECISION"),
        ("fg_rgb_3d_iou", "DOUBLE PRECISION"),
        ("fg_bbox_fill_ratio", "DOUBLE PRECISION"),
        ("fg_center_offset_norm", "DOUBLE PRECISION"),
        ("fg_rgb_brightness_mean", "DOUBLE PRECISION"),
        ("fg_rgb_contrast_rms", "DOUBLE PRECISION"),
        ("fg_rgb_laplacian_var", "DOUBLE PRECISION"),
        ("fg_rgb_saturation_mean", "DOUBLE PRECISION"),
        ("fg_rgb_underexposed_ratio", "DOUBLE PRECISION"),
        ("fg_rgb_overexposed_ratio", "DOUBLE PRECISION"),
        ("fg_valid_3d_ratio", "DOUBLE PRECISION"),
        ("fg_missing_3d_ratio", "DOUBLE PRECISION"),
        ("bg_missing_3d_ratio", "DOUBLE PRECISION"),
        ("bg_rgb_brightness_mean", "DOUBLE PRECISION"),
        ("fg_z_mean", "DOUBLE PRECISION"),
        ("fg_z_std", "DOUBLE PRECISION"),
        ("fg_height_above_plane_max", "DOUBLE PRECISION"),
        ("fg_plane_inlier_ratio", "DOUBLE PRECISION"),
    ],
    "normalization_artifacts": [
        ("quality_extractor_version", "VARCHAR(32) NOT NULL DEFAULT 'qual_v1'"),
        ("quality_config_hash", f"VARCHAR(64) NOT NULL DEFAULT '{DEFAULT_QUALITY_CONFIG_HASH}'"),
        ("fg_method_version", "VARCHAR(32) NOT NULL DEFAULT 'fg_otsu_plane_v1'"),
    ],
    "ml_normalized_features": [
        ("quality_extractor_version", "VARCHAR(32) NOT NULL DEFAULT 'qual_v1'"),
        ("quality_config_hash", f"VARCHAR(64) NOT NULL DEFAULT '{DEFAULT_QUALITY_CONFIG_HASH}'"),
        ("fg_method_version", "VARCHAR(32) NOT NULL DEFAULT 'fg_otsu_plane_v1'"),
    ],
    "gold_snapshots": [
        ("contract_version", "VARCHAR(32)"),
        ("source_dataset_fingerprint", "VARCHAR(64)"),
        ("validation_rules_version", "VARCHAR(32)"),
        ("validation_config_hash", "VARCHAR(64)"),
        ("quality_extractor_version", "VARCHAR(32)"),
        ("quality_config_hash", "VARCHAR(64)"),
        ("fg_method_version", "VARCHAR(32)"),
        ("normalization_version", "VARCHAR(32)"),
        ("dependency_env_fingerprint", "VARCHAR(64)"),
        ("provenance_json", "TEXT"),
    ],
}

_MIGRATION_SPECS: tuple[tuple[str, str], ...] = (
    (
        "001_legacy_additive_columns_and_shard_backfill",
        "Additive stage_runs/silver_artifacts/quality_metrics/gold_exports columns and addressable Silver shard URI backfill.",
    ),
    (
        SCHEMA_VERSION,
        "Complete transformation versioning columns (validation/quality/fg/snapshot provenance) and version-scoped unique constraints.",
    ),
)


def create_db_engine(config: DatabaseConfig | None = None) -> Engine:
    cfg = config or DatabaseConfig.load()
    return create_engine(cfg.sqlalchemy_url, future=True, pool_pre_ping=True)


def acquire_postgres_transaction_lock(session: Session, scope: str) -> None:
    """Serialize writers sharing this PostgreSQL database for the lifetime of a transaction."""
    if session.get_bind().dialect.name == "postgresql":
        key = int.from_bytes(hashlib.sha256(scope.encode("utf-8")).digest()[:8], "big", signed=True)
        session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": key})


def _migration_checksum(migration_id: str, description: str) -> str:
    """Preserve the definition checksum format used by the two shipped migrations."""
    definition = {"id": migration_id, "desc": description}
    return hashlib.sha256(json.dumps(definition, sort_keys=True).encode("utf-8")).hexdigest()


def _apply_additive_migrations(conn: Connection) -> None:
    insp = inspect(conn)
    existing_tables = set(insp.get_table_names())
    is_sqlite = conn.dialect.name == "sqlite"

    with conn.begin_nested():
        for table_name, columns in _ADDITIVE_MIGRATIONS.items():
            if table_name not in existing_tables:
                continue
            existing_cols = {c["name"] for c in insp.get_columns(table_name)}
            for col_name, col_ddl in columns:
                if col_name in existing_cols:
                    continue
                ddl = col_ddl.replace("DOUBLE PRECISION", "REAL") if is_sqlite else col_ddl
                conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {ddl}"))

        # Backfill attempt_number and is_retry for historical stage_runs rows
        if "stage_runs" in existing_tables:
            rows = conn.execute(
                text(
                    "SELECT stage_run_id, run_id, stage_name "
                    "FROM stage_runs ORDER BY run_id, stage_name, started_at, stage_run_id"
                )
            ).fetchall()
            counts: dict[tuple[str, str], int] = {}
            for stage_run_id, run_id, stage_name in rows:
                key = (run_id, stage_name)
                attempt = counts.get(key, 0) + 1
                counts[key] = attempt
                conn.execute(
                    text(
                        "UPDATE stage_runs SET attempt_number = :att, is_retry = :ret "
                        "WHERE stage_run_id = :sid"
                    ),
                    {"att": attempt, "ret": attempt > 1, "sid": stage_run_id},
                )

        # Backfill genuinely addressable Silver shard+member references for legacy rows
        if {"silver_artifacts", "samples", "file_manifests"}.issubset(existing_tables):
            legacy_rows = conn.execute(
                text(
                    """
                    SELECT
                        sa.artifact_id,
                        sa.sample_pk,
                        sa.preprocessing_version,
                        sa.config_hash,
                        sa.depth_relpath,
                        sa.depth_remote_uri,
                        sa.normal_relpath,
                        s.category_name,
                        s.split,
                        s.defect_type,
                        s.sample_id
                    FROM silver_artifacts sa
                    JOIN samples s ON sa.sample_pk = s.sample_pk
                    WHERE sa.shard_relpath IS NULL
                       OR sa.shard_member_path IS NULL
                       OR sa.depth_remote_uri NOT LIKE '%#%'
                    """
                )
            ).fetchall()
            if legacy_rows:
                shard_rows = conn.execute(
                    text(
                        """
                        SELECT relative_path, remote_uri
                        FROM file_manifests
                        WHERE layer = 'silver'
                          AND modality LIKE 'silver_shard_%'
                        """
                    )
                ).fetchall()
                shard_uri_by_rel = {r[0]: r[1] for r in shard_rows}
                for (
                    artifact_id,
                    sample_pk,
                    prep_ver,
                    cfg_hash,
                    depth_relpath,
                    old_depth_uri,
                    normal_relpath,
                    cat_name,
                    split_name,
                    defect_type,
                    sample_id,
                ) in legacy_rows:
                    shard_rel = f"silver/mvtec_3d_ad/{prep_ver}_{cfg_hash}/{cat_name}/shards/{split_name}.tar"
                    member_rel = f"{defect_type}/{sample_id}.npz"
                    shard_uri = shard_uri_by_rel.get(shard_rel)
                    if shard_uri is None:
                        # Preserve workspace prefix from existing depth_remote_uri
                        suffix = f"/{depth_relpath}"
                        if old_depth_uri and old_depth_uri.endswith(suffix):
                            ws_prefix = old_depth_uri[: -len(suffix)]
                            shard_uri = f"{ws_prefix}/{shard_rel}"
                        else:
                            continue
                    addr_uri = f"{shard_uri}#{member_rel}"
                    conn.execute(
                        text(
                            """
                            UPDATE silver_artifacts
                            SET shard_relpath = :srel,
                                shard_member_path = :mrel,
                                depth_remote_uri = :auri,
                                normal_remote_uri = CASE WHEN normal_relpath IS NOT NULL THEN :auri ELSE NULL END
                            WHERE artifact_id = :aid
                            """
                        ),
                        {"srel": shard_rel, "mrel": member_rel, "auri": addr_uri, "aid": artifact_id},
                    )
                    conn.execute(
                        text(
                            """
                            UPDATE file_manifests
                            SET remote_uri = :auri
                            WHERE layer = 'silver'
                              AND modality = 'depth_normals_bundle'
                              AND relative_path = :drel
                            """
                        ),
                        {"auri": addr_uri, "drel": depth_relpath},
                    )
                    if "artifact_lineage" in existing_tables and old_depth_uri != addr_uri:
                        conn.execute(
                            text(
                                """
                                UPDATE artifact_lineage
                                SET target_uri = :auri
                                WHERE sample_pk = :spk
                                  AND target_layer = 'silver'
                                  AND transformation_version = :pver
                                  AND config_hash = :chash
                                  AND target_uri = :old_uri
                                """
                            ),
                            {
                                "auri": addr_uri,
                                "spk": sample_pk,
                                "pver": prep_ver,
                                "chash": cfg_hash,
                                "old_uri": old_depth_uri,
                            },
                        )


        # Backfill NULL transformation versioning columns on historical rows to exact v1 defaults
        if "validation_results" in existing_tables:
            conn.execute(
                text(
                    "UPDATE validation_results SET validation_config_hash = :vh "
                    "WHERE validation_config_hash IS NULL OR validation_config_hash = ''"
                ),
                {"vh": DEFAULT_VALIDATION_CONFIG_HASH},
            )
        if "quality_metrics" in existing_tables:
            conn.execute(
                text(
                    "UPDATE quality_metrics SET quality_extractor_version = 'qual_v1' "
                    "WHERE quality_extractor_version IS NULL OR quality_extractor_version = ''"
                )
            )
            conn.execute(
                text(
                    "UPDATE quality_metrics SET quality_config_hash = :qh "
                    "WHERE quality_config_hash IS NULL OR quality_config_hash = ''"
                ),
                {"qh": DEFAULT_QUALITY_CONFIG_HASH},
            )
            conn.execute(
                text(
                    "UPDATE quality_metrics SET fg_method_version = 'fg_otsu_plane_v1' "
                    "WHERE fg_method_version IS NULL OR fg_method_version = ''"
                )
            )
        if "normalization_artifacts" in existing_tables:
            conn.execute(
                text(
                    "UPDATE normalization_artifacts SET quality_extractor_version = 'qual_v1' "
                    "WHERE quality_extractor_version IS NULL OR quality_extractor_version = ''"
                )
            )
            conn.execute(
                text(
                    "UPDATE normalization_artifacts SET quality_config_hash = :qh "
                    "WHERE quality_config_hash IS NULL OR quality_config_hash = ''"
                ),
                {"qh": DEFAULT_QUALITY_CONFIG_HASH},
            )
            conn.execute(
                text(
                    "UPDATE normalization_artifacts SET fg_method_version = 'fg_otsu_plane_v1' "
                    "WHERE fg_method_version IS NULL OR fg_method_version = ''"
                )
            )
        if "ml_normalized_features" in existing_tables:
            conn.execute(
                text(
                    "UPDATE ml_normalized_features SET quality_extractor_version = 'qual_v1' "
                    "WHERE quality_extractor_version IS NULL OR quality_extractor_version = ''"
                )
            )
            conn.execute(
                text(
                    "UPDATE ml_normalized_features SET quality_config_hash = :qh "
                    "WHERE quality_config_hash IS NULL OR quality_config_hash = ''"
                ),
                {"qh": DEFAULT_QUALITY_CONFIG_HASH},
            )
            conn.execute(
                text(
                    "UPDATE ml_normalized_features SET fg_method_version = 'fg_otsu_plane_v1' "
                    "WHERE fg_method_version IS NULL OR fg_method_version = ''"
                )
            )

        # PostgreSQL-specific idempotent unique constraint evolution (preserves all historical rows)
        if conn.dialect.name == "postgresql":
            existing_constraints = {
                (r[0], r[1])
                for r in conn.execute(
                    text(
                        "SELECT t.relname, c.conname FROM pg_constraint c "
                        "JOIN pg_class t ON t.oid = c.conrelid "
                        "JOIN pg_namespace n ON n.oid = t.relnamespace "
                        "WHERE c.contype = 'u' AND n.nspname = current_schema()"
                    )
                ).fetchall()
            }
            if "validation_results" in existing_tables:
                if ("validation_results", "uq_validation_sample_version") in existing_constraints:
                    conn.execute(
                        text("ALTER TABLE validation_results DROP CONSTRAINT uq_validation_sample_version")
                    )
                if ("validation_results", "uq_validation_sample_ver_cfg") not in existing_constraints:
                    conn.execute(
                        text(
                            "ALTER TABLE validation_results ADD CONSTRAINT uq_validation_sample_ver_cfg "
                            "UNIQUE (sample_pk, validation_version, validation_config_hash)"
                        )
                    )
            if "quality_metrics" in existing_tables:
                fg = next(col for col in insp.get_columns("quality_metrics") if col["name"] == "fg_method_version")
                if fg["nullable"]:
                    conn.execute(text("ALTER TABLE quality_metrics ALTER COLUMN fg_method_version SET NOT NULL"))
                if ("quality_metrics", "uq_quality_sample_ver") in existing_constraints:
                    conn.execute(
                        text("ALTER TABLE quality_metrics DROP CONSTRAINT uq_quality_sample_ver")
                    )
                if ("quality_metrics", "uq_quality_sample_ver_cfg") not in existing_constraints:
                    conn.execute(
                        text(
                            "ALTER TABLE quality_metrics ADD CONSTRAINT uq_quality_sample_ver_cfg "
                            "UNIQUE (sample_pk, preprocessing_version, config_hash, "
                            "quality_extractor_version, quality_config_hash, fg_method_version)"
                        )
                    )
            if "gold_exports" in existing_tables:
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_gold_exports_snapshot_id ON gold_exports (snapshot_id)"))
                if ("gold_exports", "uq_gold_export_snapshot_table") not in existing_constraints:
                    dup_exports = conn.execute(
                        text(
                            "SELECT 1 FROM gold_exports WHERE snapshot_id IS NOT NULL "
                            "GROUP BY snapshot_id, table_name HAVING COUNT(*) > 1 LIMIT 1"
                        )
                    ).fetchone()
                    if dup_exports is not None:
                        raise RuntimeError(
                            "Cannot migrate gold_exports: duplicate non-null (snapshot_id, table_name) "
                            "keys. Back up and reconcile the conflicting registrations before retrying."
                        )
                    conn.execute(
                        text(
                            "ALTER TABLE gold_exports ADD CONSTRAINT uq_gold_export_snapshot_table "
                            "UNIQUE (snapshot_id, table_name)"
                        )
                    )

        # Record applied migrations idempotently in schema_migrations
        if "schema_migrations" in existing_tables:
            applied = {
                r[0]
                for r in conn.execute(text("SELECT migration_id FROM schema_migrations")).fetchall()
            }
            now_utc = datetime.now(timezone.utc)
            for mig_id, desc in _MIGRATION_SPECS:
                if mig_id in applied:
                    continue
                chk = _migration_checksum(mig_id, desc)
                conn.execute(
                    text(
                        "INSERT INTO schema_migrations (migration_id, description, checksum, applied_at) "
                        "VALUES (:mid, :desc, :chk, :ts)"
                    ),
                    {"mid": mig_id, "desc": desc, "chk": chk, "ts": now_utc},
                )


def check_pre_migration(engine: Engine) -> dict[str, Any]:
    """Run read-only pre-migration checks reporting existing tables, row counts, and pending migrations."""
    insp = inspect(engine)
    existing_tables = sorted(insp.get_table_names())
    row_counts: dict[str, int] = {}
    applied_migrations: list[str] = []
    with engine.connect() as conn:
        for t in existing_tables:
            row_counts[t] = int(conn.execute(text(f'SELECT COUNT(*) FROM "{t}"')).scalar() or 0)
        if "schema_migrations" in existing_tables:
            applied_migrations = [
                str(r[0])
                for r in conn.execute(
                    text("SELECT migration_id FROM schema_migrations ORDER BY migration_id")
                ).fetchall()
            ]
    pending = [mid for mid, _ in _MIGRATION_SPECS if mid not in set(applied_migrations)]
    return {
        "dialect": engine.dialect.name,
        "existing_tables": existing_tables,
        "row_counts": row_counts,
        "applied_migrations": applied_migrations,
        "pending_migrations": pending,
        "target_schema_version": SCHEMA_VERSION,
    }


def _postgres_contract_issues(conn: Connection, insp, tables: set[str]) -> list[str]:
    issues: list[str] = []
    aliases = {"FLOAT": "DOUBLE PRECISION"}
    for name, table in Base.metadata.tables.items():
        if name not in tables:
            continue
        columns = {column["name"]: column for column in insp.get_columns(name)}
        for column in table.columns:
            actual = columns.get(column.name)
            if actual is None:
                continue
            expected_type = column.type.compile(dialect=conn.dialect)
            actual_type = actual["type"].compile(dialect=conn.dialect)
            if aliases.get(expected_type, expected_type) != aliases.get(actual_type, actual_type):
                issues.append(f"{name}.{column.name} type {actual_type}, expected {expected_type}")
            if actual["nullable"] != column.nullable:
                issues.append(f"{name}.{column.name} nullable={actual['nullable']}, expected {column.nullable}")
        if tuple(insp.get_pk_constraint(name).get("constrained_columns") or ()) != tuple(table.primary_key.columns.keys()):
            issues.append(f"{name} wrong primary key")
        uniques = {tuple(item["column_names"]) for item in insp.get_unique_constraints(name)}
        foreign = {
            (tuple(item["constrained_columns"]), item["referred_table"], tuple(item["referred_columns"]))
            for item in insp.get_foreign_keys(name)
        }
        checks = {item["name"]: item["sqltext"] for item in insp.get_check_constraints(name)}
        for constraint in table.constraints:
            if isinstance(constraint, UniqueConstraint) and tuple(constraint.columns.keys()) not in uniques:
                issues.append(f"{name} missing UNIQUE {tuple(constraint.columns.keys())}")
            elif isinstance(constraint, ForeignKeyConstraint):
                key = (
                    tuple(constraint.columns.keys()), constraint.referred_table.name,
                    tuple(element.column.name for element in constraint.elements),
                )
                if key not in foreign:
                    issues.append(f"{name} missing FOREIGN KEY {key}")
            elif isinstance(constraint, CheckConstraint):
                actual_check = checks.get(constraint.name, "")
                if actual_check.strip("() ") != str(constraint.sqltext).strip("() "):
                    issues.append(f"{name} missing or changed CHECK {constraint.name}")
        indexes = {
            (tuple(item["column_names"]), item["unique"])
            for item in insp.get_indexes(name)
            if not item.get("dialect_options", {}).get("postgresql_where")
        }
        for index in table.indexes:
            if (tuple(index.columns.keys()), bool(index.unique)) not in indexes:
                issues.append(f"{name} missing index {index.name}")
    invalid_constraints = conn.execute(text(
        "SELECT c.conname FROM pg_constraint c JOIN pg_class t ON t.oid = c.conrelid "
        "JOIN pg_namespace n ON n.oid = t.relnamespace "
        "WHERE n.nspname = current_schema() AND NOT c.convalidated"
    )).scalars()
    issues.extend(f"unvalidated constraint {name}" for name in invalid_constraints)
    invalid_indexes = conn.execute(text(
        "SELECT idx.relname FROM pg_index i JOIN pg_class idx ON idx.oid = i.indexrelid "
        "JOIN pg_namespace n ON n.oid = idx.relnamespace "
        "WHERE n.nspname = current_schema() AND NOT i.indisvalid"
    )).scalars()
    issues.extend(f"invalid index {name}" for name in invalid_indexes)
    return issues


def _verify_schema_migrations(conn: Connection) -> dict[str, Any]:
    insp = inspect(conn)
    tables = set(insp.get_table_names())
    expected_tables = set(Base.metadata.tables.keys())
    missing_tables = sorted(expected_tables - tables)
    missing_columns: dict[str, list[str]] = {}
    for tname, tbl in Base.metadata.tables.items():
        if tname not in tables:
            continue
        actual_cols = {c["name"] for c in insp.get_columns(tname)}
        expected_cols = {c.name for c in tbl.columns}
        diff = sorted(expected_cols - actual_cols)
        if diff:
            missing_columns[tname] = diff

    applied = {}
    if "schema_migrations" in tables:
        applied = {
            row.migration_id: (row.description, row.checksum)
            for row in conn.execute(text(
                "SELECT migration_id, description, checksum FROM schema_migrations ORDER BY migration_id"
            ))
        }
    migration_issues = [
        mid for mid, desc in _MIGRATION_SPECS
        if applied.get(mid) != (desc, _migration_checksum(mid, desc))
    ]
    physical_issues = _postgres_contract_issues(conn, insp, tables) if conn.dialect.name == "postgresql" else []
    if missing_tables or missing_columns or migration_issues or physical_issues:
        raise RuntimeError(
            f"Schema verification failed: missing_tables={missing_tables}, "
            f"missing_columns={missing_columns}, missing_or_changed_migrations={migration_issues}, "
            f"physical_contract={physical_issues}"
        )
    return {
        "ok": True,
        "dialect": conn.dialect.name,
        "schema_version": SCHEMA_VERSION,
        "applied_migrations": list(applied),
        "table_count": len(tables),
    }


def verify_schema_migrations(engine: Engine) -> dict[str, Any]:
    """Verify recorded definitions and the physical PostgreSQL schema."""
    with engine.connect() as conn:
        return _verify_schema_migrations(conn)


def init_db(engine: Engine) -> None:
    """Idempotently create all VISTA operational metadata tables and versioned additive upgrades."""
    with engine.begin() as conn:
        if conn.dialect.name == "postgresql":
            conn.execute(text("SELECT pg_advisory_xact_lock(216702004)"))
        Base.metadata.create_all(conn)
        _apply_additive_migrations(conn)
        _verify_schema_migrations(conn)


class DatabaseSessionManager:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self._factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)

    @contextmanager
    def session(self) -> Iterator[Session]:
        sess = self._factory()
        try:
            yield sess
            sess.commit()
        except Exception:
            sess.rollback()
            raise
        finally:
            sess.close()

    @contextmanager
    def read_only_snapshot_session(self) -> Iterator[Session]:
        """Open a single transactionally consistent read-only session for Gold extraction.

        Consistency guarantees by backend:
        - PostgreSQL: explicitly starts a `REPEATABLE READ` + `READ ONLY` transaction
          (`BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY`) and pins the MVCC
          snapshot immediately so all source queries observe one coherent database revision
          even while concurrent writers commit unrelated updates.
        - SQLite: opens a read-only connection transaction (`PRAGMA query_only = ON`) with
          deferred read lock semantics. Note: SQLite does NOT provide identical multi-writer
          MVCC concurrency semantics to PostgreSQL `REPEATABLE READ`.
        """
        if self.engine.dialect.name == "postgresql":
            conn = self.engine.connect().execution_options(
                isolation_level="REPEATABLE READ",
                postgresql_readonly=True,
            )
            sess = Session(bind=conn, expire_on_commit=False, autoflush=False)
            try:
                # Establish the MVCC snapshot boundary immediately upon entering the context.
                sess.execute(text("SELECT 1"))
                yield sess
            finally:
                sess.rollback()
                sess.close()
                conn.close()
        else:
            conn = self.engine.connect()
            sess = Session(bind=conn, expire_on_commit=False, autoflush=False)
            try:
                if self.engine.dialect.name == "sqlite":
                    conn.exec_driver_sql("PRAGMA query_only = ON")
                sess.execute(text("SELECT 1"))
                yield sess
            finally:
                sess.rollback()
                sess.close()
                if self.engine.dialect.name == "sqlite":
                    try:
                        conn.exec_driver_sql("PRAGMA query_only = OFF")
                    except Exception:
                        pass
                conn.close()
