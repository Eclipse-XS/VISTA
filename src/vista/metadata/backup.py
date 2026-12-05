"""Operational PostgreSQL backup, verification, restore, and disaster-recovery orchestration.

Design principles:
- Uses standard PostgreSQL `pg_dump --format=custom` (single `REPEATABLE READ` `READ ONLY`
  transaction by default) + versioned JSON manifest (`pg_backup_v1`).
- Passes credentials strictly via subprocess environment (`PGPASSWORD`), NEVER via CLI args,
  logs, or manifest files, and explicitly scans manifests for secret leakage.
- Does NOT assume HTTPS upload to Google Drive equals confidential at-rest encryption;
  documents encryption status and operator access controls explicitly in every manifest.
- Pairs database restoration with `reconcile_all_gold_snapshots()` so a fresh host with an
  empty local disk and fresh PostgreSQL instance can recover operational metadata, committed
  Gold snapshots, and lazy/hydrated RGB+3D samples from durable remote storage.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from sqlalchemy import select, text
from sqlalchemy.engine.url import make_url
from sqlalchemy.orm import Session

from vista.analytics.gold_publisher import (
    reconcile_all_gold_snapshots,
    repair_latest_snapshot_pointer,
)
from vista.config import (
    DatabaseConfig,
    VistaConfig,
    dependency_environment_fingerprint,
)
from vista.contracts.schemas import verify_snapshot_directory
from vista.metadata.database import (
    DatabaseSessionManager,
    create_db_engine,
    verify_schema_migrations,
)
from vista.metadata.models import Base, GoldSnapshot
from vista.storage.base import (
    StorageBackend,
    atomic_temp_path,
    interprocess_file_lock,
    md5_file,
    sha256_file,
)
from vista.storage.paths import postgres_backup_file_path, postgres_backup_prefix

BACKUP_FORMAT_VERSION = "pg_backup_v1"
DUMP_FILENAME = "vista_metadata.dump"
MANIFEST_FILENAME = "backup_manifest.json"
RESTORE_RECEIPT_FILENAME = "restore_verified.json"
_BACKUP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,127}$")

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("google_oauth_access_token", re.compile(r"ya29\.[0-9A-Za-z\-_]+")),
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z\-_]{35}")),
    ("github_pat", re.compile(r"gh[pousr]_[0-9A-Za-z]{20,}")),
    ("private_key_block", re.compile(r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY")),
    ("aws_access_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    (
        "credential_assignment",
        re.compile(
            r'(?:PGPASSWORD|client_secret|refresh_token|password)["\']?\s*[:=]\s*["\']?[A-Za-z0-9\-_/.+@!#$%^&*]{6,}',
            re.IGNORECASE,
        ),
    ),
]


class DatabaseBackupError(RuntimeError):
    """Base error for PostgreSQL backup, verification, and restore operations."""


class BackupIntegrityError(DatabaseBackupError):
    """Raised when backup checksums, archive TOC, schema checks, or restored counts fail."""


class BackupSecurityError(DatabaseBackupError):
    """Raised when a backup manifest or configuration violates credential-hygiene rules."""


@dataclass(frozen=True)
class DatabaseBackupResult:
    backup_id: str
    backup_dir: str
    dump_path: str
    manifest_path: str
    backup_format_version: str
    schema_version: str
    pg_server_version: str
    pg_dump_version: str
    created_at_utc: str
    dump_size_bytes: int
    dump_sha256: str
    dump_md5: str
    table_row_counts: dict[str, int]
    committed_snapshot_ids: list[str]
    encryption_status: str
    remote_prefix: str | None
    pruned_backup_ids: list[str]


@dataclass(frozen=True)
class BackupVerificationResult:
    backup_id: str
    backup_dir: str
    ok: bool
    dump_size_bytes: int
    dump_sha256: str
    pg_restore_toc_entries: int
    schema_version: str
    committed_snapshot_ids: list[str]
    table_row_counts: dict[str, int]
    issues: list[str]


@dataclass(frozen=True)
class DatabaseRestoreResult:
    backup_id: str
    target_database: str
    target_host: str
    target_port: int
    schema_version: str
    restored_table_row_counts: dict[str, int]
    schema_migrations_verified: bool
    committed_snapshot_ids: list[str]
    duration_seconds: float


def _resolve_pg_params(db_cfg: DatabaseConfig) -> tuple[str, int, str, str, str]:
    """Extract `(host, port, database, user, password)` and reject non-PostgreSQL configs."""
    url = make_url(db_cfg.sqlalchemy_url)
    if not url.drivername.startswith("postgresql"):
        raise DatabaseBackupError(
            f"PostgreSQL backup/restore requires a PostgreSQL DatabaseConfig (got driver {url.drivername!r})."
        )
    host = url.host or db_cfg.host
    port = int(url.port or db_cfg.port)
    database = url.database or db_cfg.database
    user = url.username or db_cfg.user
    password = url.password if url.password is not None else db_cfg.password
    if not database:
        raise DatabaseBackupError("PostgreSQL DatabaseConfig must specify a database name.")
    return host, port, database, user, password


def _validate_backup_id(backup_id: str) -> str:
    if not _BACKUP_ID_RE.match(backup_id):
        raise DatabaseBackupError(
            f"Invalid backup_id {backup_id!r}: must match {_BACKUP_ID_RE.pattern}"
        )
    return backup_id


def find_pg_binary(tool_name: str) -> str:
    """Locate `pg_dump` or `pg_restore` on PATH or standard Windows PostgreSQL install dirs."""
    found = shutil.which(tool_name)
    if found:
        return found
    if os.name == "nt":
        pg_root = Path(r"C:\Program Files\PostgreSQL")
        if pg_root.is_dir():
            candidates = sorted(
                pg_root.glob(f"*/bin/{tool_name}.exe"),
                key=lambda p: p.parent.parent.name,
                reverse=True,
            )
            if candidates:
                return str(candidates[0])
    raise DatabaseBackupError(
        f"PostgreSQL client tool {tool_name!r} was not found on PATH or standard install paths. "
        "Install `postgresql-client` (Linux/WSL) or PostgreSQL client tools (Windows)."
    )


def _pg_subprocess_env(password: str) -> dict[str, str]:
    env = os.environ.copy()
    if password:
        env["PGPASSWORD"] = password
    else:
        env.pop("PGPASSWORD", None)
    return env


def _assert_no_secrets_in_text(
    text_blob: str,
    *,
    context: str,
    forbidden_literals: list[str] | None = None,
) -> None:
    for pat_name, regex in _SECRET_PATTERNS:
        if regex.search(text_blob):
            raise BackupSecurityError(
                f"Refusing backup artifact ({context}): matched forbidden secret pattern {pat_name!r}."
            )
    for literal in forbidden_literals or []:
        if literal and len(literal) >= 4 and literal in text_blob:
            raise BackupSecurityError(
                f"Refusing backup artifact ({context}): raw credential value detected in serialized output."
            )


def _run_pg_version(binary: str) -> str:
    res = subprocess.run(
        [binary, "--version"],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    return (res.stdout or res.stderr).strip()


@contextmanager
def _metadata_snapshot(db_cfg: DatabaseConfig) -> Iterator[Session]:
    engine = create_db_engine(db_cfg)
    try:
        with DatabaseSessionManager(engine).read_only_snapshot_session() as sess:
            yield sess
    finally:
        engine.dispose()


def _metadata_summary(sess: Session) -> tuple[dict[str, int], dict[str, str], str, list[str], str]:
    """Read the declared VISTA metadata tables in the caller's pinned snapshot."""
    pg_server_version = str(sess.execute(text("SHOW server_version")).scalar_one())
    existing_tables = set(sess.execute(text(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
    )).scalars())
    row_counts = {
        name: int(sess.execute(text(f'SELECT COUNT(*) FROM "{name}"')).scalar_one())
        for name in sorted(Base.metadata.tables.keys() & existing_tables)
    }
    committed = {}
    if "gold_snapshots" in existing_tables:
        committed = dict(sess.execute(
            select(GoldSnapshot.snapshot_id, GoldSnapshot.manifest_sha256)
            .where(GoldSnapshot.status == "COMMITTED")
            .order_by(GoldSnapshot.snapshot_id)
        ).tuples().all())
    applied = []
    if "schema_migrations" in existing_tables:
        applied = list(sess.execute(text(
            "SELECT migration_id FROM schema_migrations ORDER BY applied_at ASC, migration_id ASC"
        )).scalars())
    return row_counts, committed, applied[-1] if applied else "unversioned", applied, pg_server_version


def _is_link_or_reparse_point(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def _restore_receipt_digest(backup_dir: Path) -> str:
    return sha256_file(backup_dir / MANIFEST_FILENAME)


def _has_restore_receipt(backup_dir: Path, verification: BackupVerificationResult) -> bool:
    receipt = backup_dir / RESTORE_RECEIPT_FILENAME
    try:
        if _is_link_or_reparse_point(receipt):
            return False
        value = json.loads(receipt.read_text(encoding="utf-8"))
        return value == {
            "backup_id": verification.backup_id,
            "manifest_sha256": _restore_receipt_digest(backup_dir),
            "dump_sha256": verification.dump_sha256,
        }
    except (OSError, ValueError):
        return False


def prune_local_backups(
    output_root: Path,
    *,
    keep_last: int = 5,
    protect_backup_ids: set[str] | None = None,
) -> list[str]:
    """Retain the newest valid archives and the newest verified restore, when available."""
    if keep_last <= 0 or not output_root.is_dir() or _is_link_or_reparse_point(output_root):
        return []
    root = output_root.resolve()
    with interprocess_file_lock(root / ".retention.lock"):
        discovered: list[tuple[datetime, str, Path, bool]] = []
        for entry in root.iterdir():
            if entry.name.startswith(".") or not entry.is_dir():
                continue
            try:
                if _is_link_or_reparse_point(entry) or entry.resolve().parent != root:
                    continue
                verification = verify_database_backup(entry)
                data = json.loads((entry / MANIFEST_FILENAME).read_text(encoding="utf-8"))
                created = datetime.fromisoformat(data["created_at_utc"])
                if verification.backup_id == entry.name and created.utcoffset() is not None:
                    discovered.append((
                        created, entry.name, entry, _has_restore_receipt(entry, verification),
                    ))
            except (DatabaseBackupError, OSError, ValueError, TypeError, KeyError, subprocess.TimeoutExpired):
                continue

        discovered.sort(key=lambda item: (item[0], item[1]), reverse=True)
        last_good = next((bid for _, bid, _, restored in discovered if restored), None)
        if last_good is None:
            return []
        protected = {last_good, *(protect_backup_ids or ())}
        pruned = []
        for _, bid, path, _ in discovered[keep_last:]:
            if bid not in protected and path.resolve().parent == root and not _is_link_or_reparse_point(path):
                shutil.rmtree(path)
                pruned.append(bid)
        return pruned


def create_database_backup(
    db_cfg: DatabaseConfig,
    output_root: Path,
    *,
    backup_id: str | None = None,
    storage: StorageBackend | None = None,
    upload_to_remote: bool = False,
    keep_last_local: int = 5,
    timeout_seconds: int = 300,
) -> DatabaseBackupResult:
    """Create a transactionally consistent PostgreSQL custom-format backup with verified manifest."""
    host, port, database, user, password = _resolve_pg_params(db_cfg)
    pg_dump_bin = find_pg_binary("pg_dump")
    pg_dump_version = _run_pg_version(pg_dump_bin)

    now = datetime.now(timezone.utc)
    bid = _validate_backup_id(
        backup_id or f"pg_backup_{now.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    )

    output_root.mkdir(parents=True, exist_ok=True)
    final_dir = output_root / bid
    if final_dir.exists():
        raise DatabaseBackupError(f"Backup directory already exists (refusing overwrite): {final_dir}")

    stage_dir = output_root / f".staging_{bid}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    stage_dir.mkdir(parents=True, exist_ok=False)
    try:
        dump_path = stage_dir / DUMP_FILENAME
        cmd = [
            pg_dump_bin,
            "--format=custom",
            "--compress=6",
            "--no-owner",
            "--no-privileges",
            "--host",
            host,
            "--port",
            str(port),
            "--username",
            user,
            "--dbname",
            database,
            "--file",
            str(dump_path),
        ]
        with _metadata_snapshot(db_cfg) as sess:
            snapshot_id = sess.execute(text("SELECT pg_export_snapshot()")).scalar_one()
            res = subprocess.run(
                [*cmd, "--snapshot", snapshot_id],
                env=_pg_subprocess_env(password),
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
            if res.returncode != 0:
                raise DatabaseBackupError(
                    f"pg_dump failed (exit={res.returncode}): {(res.stderr or res.stdout).strip()}"
                )
            if not dump_path.is_file() or dump_path.stat().st_size == 0:
                raise BackupIntegrityError(f"pg_dump produced missing or empty dump file: {dump_path}")
            (
                table_row_counts,
                committed_snapshots,
                schema_version,
                applied_migrations,
                pg_server_version,
            ) = _metadata_summary(sess)

        dump_size_bytes = dump_path.stat().st_size
        dump_sha256 = sha256_file(dump_path)
        dump_md5 = md5_file(dump_path)
        created_at_utc = now.isoformat()

        manifest: dict[str, Any] = {
            "backup_format_version": BACKUP_FORMAT_VERSION,
            "backup_id": bid,
            "created_at_utc": created_at_utc,
            "database_engine": "postgresql",
            "pg_server_version": pg_server_version,
            "pg_dump_version": pg_dump_version,
            "schema_version": schema_version,
            "applied_migrations": applied_migrations,
            "dump_filename": DUMP_FILENAME,
            "dump_format": "postgresql_custom",
            "dump_size_bytes": dump_size_bytes,
            "dump_sha256": dump_sha256,
            "dump_md5": dump_md5,
            "table_row_counts": table_row_counts,
            "committed_snapshot_ids": list(committed_snapshots),
            "committed_snapshot_manifest_sha256": committed_snapshots,
            "metadata_snapshot_method": "postgresql_exported_snapshot",
            "source_environment": {
                "database_name": database,
                "host": host,
                "port": port,
                "python_version": sys.version.split()[0],
                "platform": platform.platform(),
                "dependency_environment_fingerprint": dependency_environment_fingerprint(),
            },
            "security_and_protection": {
                "contains_credentials": False,
                "encryption_status": "unencrypted_pg_custom_archive",
                "transport_security_note": (
                    "HTTPS transport to Google Drive or S3 protects bytes in transit only "
                    "and does NOT provide confidential client-side at-rest encryption."
                ),
                "operator_guidance": (
                    "Restrict local backup directory permissions to the owner (0700/0600). "
                    "Encrypt dumps client-side (e.g., age or GPG) before storing copies on "
                    "shared or third-party cloud storage whenever operational metadata is sensitive."
                ),
            },
            "recovery_ownership": {
                "preserved_in_pg_backup": [
                    "categories, samples, bronze_archives, silver_artifacts, silver_shards",
                    "validation_results, quality_metrics, normalization_artifacts, ml_normalized_features",
                    "artifact_lineage, gold_snapshots, gold_exports, schema_migrations",
                    "pipeline_runs, stage_runs, storage_transfers (operational run history)",
                ],
                "reconstructible_from_durable_remote_storage": [
                    "local Gold snapshot directories and LATEST_SNAPSHOT.json (via reconcile-snapshots)",
                    "local Bronze raw RGB/XYZ/GT files (from immutable remote Bronze .tar.xz archives)",
                    "local Silver .npz/.png cache files (from immutable remote Silver .tar shards)",
                    "local DuckDB analytical warehouse and reports (via dbt build on reconciled Gold snapshot)",
                ],
                "external_state_outside_pg_backup": [
                    "local MLflow tracking store (mlruns/) if using local file/SQLite tracking URI; back up separately if retained locally",
                    "rclone OAuth token / cloud credentials (managed strictly outside VISTA backups)",
                ],
            },
        }
        manifest_text = json.dumps(manifest, indent=2, sort_keys=True)
        _assert_no_secrets_in_text(
            manifest_text,
            context=f"backup_manifest:{bid}",
            forbidden_literals=[password] if password else [],
        )
        manifest_path = stage_dir / MANIFEST_FILENAME
        manifest_path.write_text(manifest_text, encoding="utf-8")

        # Verify archive integrity before atomic promotion
        verify_database_backup(
            stage_dir,
            forbidden_literals=[password] if password else [],
        )

        os.replace(stage_dir, final_dir)
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    remote_prefix: str | None = None
    if upload_to_remote:
        if storage is None:
            raise DatabaseBackupError("upload_to_remote=True requires a StorageBackend instance.")
        remote_prefix = postgres_backup_prefix(bid)
        storage.ensure_dir(remote_prefix)
        storage.upload_file(
            final_dir / DUMP_FILENAME,
            postgres_backup_file_path(bid, DUMP_FILENAME),
            overwrite=False,
        )
        storage.upload_file(
            final_dir / MANIFEST_FILENAME,
            postgres_backup_file_path(bid, MANIFEST_FILENAME),
            overwrite=False,
        )

    pruned = prune_local_backups(
        output_root,
        keep_last=keep_last_local,
        protect_backup_ids={bid},
    )

    return DatabaseBackupResult(
        backup_id=bid,
        backup_dir=str(final_dir),
        dump_path=str(final_dir / DUMP_FILENAME),
        manifest_path=str(final_dir / MANIFEST_FILENAME),
        backup_format_version=BACKUP_FORMAT_VERSION,
        schema_version=schema_version,
        pg_server_version=pg_server_version,
        pg_dump_version=pg_dump_version,
        created_at_utc=created_at_utc,
        dump_size_bytes=dump_size_bytes,
        dump_sha256=dump_sha256,
        dump_md5=dump_md5,
        table_row_counts=table_row_counts,
        committed_snapshot_ids=list(committed_snapshots),
        encryption_status="unencrypted_pg_custom_archive",
        remote_prefix=remote_prefix,
        pruned_backup_ids=pruned,
    )


def verify_database_backup(
    backup_dir: Path,
    *,
    forbidden_literals: list[str] | None = None,
    timeout_seconds: int = 120,
) -> BackupVerificationResult:
    """Verify backup manifest hygiene, dump checksums/size, and `pg_restore --list` readability."""
    manifest_path = backup_dir / MANIFEST_FILENAME
    if not manifest_path.is_file() or _is_link_or_reparse_point(manifest_path):
        raise BackupIntegrityError(f"Backup manifest missing: {manifest_path}")

    manifest_text = manifest_path.read_text(encoding="utf-8")
    _assert_no_secrets_in_text(
        manifest_text,
        context=str(manifest_path),
        forbidden_literals=forbidden_literals,
    )
    try:
        manifest = json.loads(manifest_text)
    except json.JSONDecodeError as exc:
        raise BackupIntegrityError(f"Backup manifest is invalid JSON: {manifest_path}") from exc

    if manifest.get("backup_format_version") != BACKUP_FORMAT_VERSION:
        raise BackupIntegrityError(
            f"Unsupported backup_format_version={manifest.get('backup_format_version')!r} "
            f"(expected {BACKUP_FORMAT_VERSION!r})"
        )

    backup_id = _validate_backup_id(str(manifest.get("backup_id", "")))
    dump_filename = str(manifest.get("dump_filename", DUMP_FILENAME))
    if "/" in dump_filename or "\\" in dump_filename or dump_filename in (".", ".."):
        raise BackupIntegrityError(f"Unsafe dump_filename in manifest: {dump_filename!r}")
    dump_path = backup_dir / dump_filename
    if not dump_path.is_file() or _is_link_or_reparse_point(dump_path):
        raise BackupIntegrityError(f"Backup dump file missing: {dump_path}")

    issues: list[str] = []
    actual_size = dump_path.stat().st_size
    expected_size = int(manifest.get("dump_size_bytes", -1))
    if actual_size != expected_size:
        issues.append(f"dump_size_bytes mismatch: actual={actual_size} != expected={expected_size}")

    actual_sha256 = sha256_file(dump_path)
    expected_sha256 = str(manifest.get("dump_sha256", ""))
    if actual_sha256 != expected_sha256:
        issues.append(f"dump_sha256 mismatch: actual={actual_sha256} != expected={expected_sha256}")

    actual_md5 = md5_file(dump_path)
    expected_md5 = str(manifest.get("dump_md5", ""))
    if expected_md5 and actual_md5 != expected_md5:
        issues.append(f"dump_md5 mismatch: actual={actual_md5} != expected={expected_md5}")

    if issues:
        raise BackupIntegrityError(
            f"Backup verification failed for {backup_id!r}: " + "; ".join(issues)
        )

    pg_restore_bin = find_pg_binary("pg_restore")
    toc = subprocess.run(
        [pg_restore_bin, "--list", str(dump_path)],
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    if toc.returncode != 0:
        raise BackupIntegrityError(
            f"pg_restore --list failed for {backup_id!r} (exit={toc.returncode}): "
            f"{(toc.stderr or toc.stdout).strip()}"
        )
    toc_entries = [
        line for line in toc.stdout.splitlines() if line.strip() and not line.lstrip().startswith(";")
    ]
    if not toc_entries:
        raise BackupIntegrityError(f"Backup dump {dump_path} contains zero restorable TOC entries.")

    return BackupVerificationResult(
        backup_id=backup_id,
        backup_dir=str(backup_dir),
        ok=True,
        dump_size_bytes=actual_size,
        dump_sha256=actual_sha256,
        pg_restore_toc_entries=len(toc_entries),
        schema_version=str(manifest.get("schema_version", "")),
        committed_snapshot_ids=list(manifest.get("committed_snapshot_ids", [])),
        table_row_counts={str(k): int(v) for k, v in dict(manifest.get("table_row_counts", {})).items()},
        issues=[],
    )


_PG_MAJOR_RE = re.compile(r"(\d+)(?:\.\d+)?")
_PG17_UNSUPPORTED_SET_RE = re.compile(r"(?m)^SET transaction_timeout\s*=[^;]*;\s*\r?\n?")


def _parse_pg_major(version_str: str) -> int | None:
    m = _PG_MAJOR_RE.search(version_str)
    return int(m.group(1)) if m else None


def _strip_pg17_session_gucs(sql_script: str) -> str:
    """Remove PostgreSQL 17+ `SET transaction_timeout` preamble when restoring into PG <=16."""
    return _PG17_UNSUPPORTED_SET_RE.sub("", sql_script)


def _query_target_server_major(target_db_cfg: DatabaseConfig) -> int | None:
    engine = create_db_engine(target_db_cfg)
    try:
        with engine.connect() as conn:
            ver_num = int(conn.execute(text("SHOW server_version_num")).scalar_one())
            return ver_num // 10000
    finally:
        engine.dispose()


def restore_database_backup(
    backup_dir: Path,
    target_db_cfg: DatabaseConfig,
    *,
    clean: bool = False,
    verify_row_counts: bool = True,
    timeout_seconds: int = 300,
) -> DatabaseRestoreResult:
    """Verify and restore a PostgreSQL backup into `target_db_cfg`, then verify schema and counts."""
    host, port, database, user, password = _resolve_pg_params(target_db_cfg)
    verification = verify_database_backup(backup_dir)
    manifest = json.loads((backup_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    dump_path = backup_dir / str(manifest.get("dump_filename", DUMP_FILENAME))

    pg_restore_bin = find_pg_binary("pg_restore")
    client_major = _parse_pg_major(_run_pg_version(pg_restore_bin))
    target_major = _query_target_server_major(target_db_cfg)

    t0 = time.monotonic()
    if client_major is not None and target_major is not None and client_major >= 17 and target_major < 17:
        # Cross-major compatibility: PG 17+ pg_dump/pg_restore emits `SET transaction_timeout = 0;`
        # which PG <=16 rejects. Render SQL from the verified custom archive, strip only that GUC,
        # and replay atomically through `psql --set ON_ERROR_STOP=1 --single-transaction`.
        render_cmd = [
            pg_restore_bin,
            "--no-owner",
            "--no-privileges",
            "--file=-",
        ]
        if clean:
            render_cmd.extend(["--clean", "--if-exists"])
        render_cmd.append(str(dump_path))
        rendered = subprocess.run(
            render_cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        if rendered.returncode != 0:
            raise DatabaseBackupError(
                f"pg_restore SQL rendering failed for {dump_path} "
                f"(exit={rendered.returncode}): {(rendered.stderr or rendered.stdout).strip()}"
            )
        sql_compat = _strip_pg17_session_gucs(rendered.stdout)
        psql_bin = find_pg_binary("psql")
        psql_cmd = [
            psql_bin,
            "--set",
            "ON_ERROR_STOP=1",
            "--single-transaction",
            "--no-psqlrc",
            "--quiet",
            "--host",
            host,
            "--port",
            str(port),
            "--username",
            user,
            "--dbname",
            database,
        ]
        res = subprocess.run(
            psql_cmd,
            input=sql_compat,
            env=_pg_subprocess_env(password),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        if res.returncode != 0:
            raise DatabaseBackupError(
                f"psql cross-version restore failed into {host}:{port}/{database} "
                f"(exit={res.returncode}): {(res.stderr or res.stdout).strip()}"
            )
    else:
        cmd = [
            pg_restore_bin,
            "--no-owner",
            "--no-privileges",
            "--exit-on-error",
            "--single-transaction",
            "--host",
            host,
            "--port",
            str(port),
            "--username",
            user,
            "--dbname",
            database,
        ]
        if clean:
            cmd.extend(["--clean", "--if-exists"])
        cmd.append(str(dump_path))

        res = subprocess.run(
            cmd,
            env=_pg_subprocess_env(password),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        if res.returncode != 0:
            raise DatabaseBackupError(
                f"pg_restore failed into {host}:{port}/{database} "
                f"(exit={res.returncode}): {(res.stderr or res.stdout).strip()}"
            )
    duration_seconds = round(time.monotonic() - t0, 3)

    engine = create_db_engine(target_db_cfg)
    try:
        verify_schema_migrations(engine)
        with DatabaseSessionManager(engine).read_only_snapshot_session() as sess:
            (
                restored_counts,
                restored_committed,
                restored_schema_version,
                restored_applied,
                _pg_ver,
            ) = _metadata_summary(sess)
    finally:
        engine.dispose()

    if verify_row_counts:
        mismatches: list[str] = []
        for tname in sorted(verification.table_row_counts.keys() | restored_counts.keys()):
            expected_cnt = verification.table_row_counts.get(tname)
            actual_cnt = restored_counts.get(tname)
            if actual_cnt != expected_cnt:
                mismatches.append(f"{tname}: expected={expected_cnt} != actual={actual_cnt}")
        if mismatches:
            raise BackupIntegrityError(
                "Restored PostgreSQL row counts do not match backup manifest: "
                + "; ".join(mismatches)
            )

    if set(verification.committed_snapshot_ids) != set(restored_committed):
        raise BackupIntegrityError("Restored committed snapshot identities differ from the manifest")
    if "committed_snapshot_manifest_sha256" in manifest and manifest["committed_snapshot_manifest_sha256"] != restored_committed:
        raise BackupIntegrityError("Restored committed snapshot manifest digests differ from the backup manifest")
    if restored_schema_version != verification.schema_version or (
        "applied_migrations" in manifest and manifest["applied_migrations"] != restored_applied
    ):
        raise BackupIntegrityError("Restored schema and migration identities differ from the backup manifest")

    if verify_row_counts:
        receipt = backup_dir / RESTORE_RECEIPT_FILENAME
        pending = atomic_temp_path(receipt)
        try:
            pending.write_text(json.dumps({
                "backup_id": verification.backup_id,
                "manifest_sha256": _restore_receipt_digest(backup_dir),
                "dump_sha256": verification.dump_sha256,
            }, sort_keys=True), encoding="utf-8")
            pending.replace(receipt)
        finally:
            pending.unlink(missing_ok=True)

    return DatabaseRestoreResult(
        backup_id=verification.backup_id,
        target_database=database,
        target_host=host,
        target_port=port,
        schema_version=restored_schema_version,
        restored_table_row_counts=restored_counts,
        schema_migrations_verified=True,
        committed_snapshot_ids=list(restored_committed),
        duration_seconds=duration_seconds,
    )


def reconcile_recovered_platform(
    *,
    cfg: VistaConfig,
    storage: StorageBackend,
    db: DatabaseSessionManager,
    repair_latest_pointer: bool = True,
    upload_to_remote: bool = True,
) -> dict[str, Any]:
    """Reconcile all Gold snapshots and reconstruct local committed snapshots after DB restore."""
    recs = reconcile_all_gold_snapshots(
        cfg=cfg,
        storage=storage,
        db=db,
        repair_latest_pointer=repair_latest_pointer,
        upload_to_remote=upload_to_remote,
    )
    verified_snapshots: dict[str, dict[str, Any]] = {}
    for rec in recs:
        if rec.status == "COMMITTED" and rec.local_snapshot_dir:
            ver = verify_snapshot_directory(Path(rec.local_snapshot_dir))
            verified_snapshots[rec.snapshot_id] = {
                "action": rec.action,
                "local_reconstructed": rec.local_reconstructed,
                "manifest_sha256": ver.manifest_sha256,
                "verified_tables": ver.verified_tables,
                "total_rows": ver.total_rows,
            }

    latest_info: dict[str, Any] | None = None
    if repair_latest_pointer and verified_snapshots:
        latest_info = repair_latest_snapshot_pointer(
            cfg=cfg,
            storage=storage,
            db=db,
            upload_to_remote=upload_to_remote,
        )

    return {
        "reconciled_count": len(recs),
        "committed_verified_count": len(verified_snapshots),
        "verified_snapshots": verified_snapshots,
        "latest_pointer": latest_info,
    }
