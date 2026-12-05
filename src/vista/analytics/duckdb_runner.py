"""DuckDB + dbt analytical runner over explicit immutable Gold snapshots and operational telemetry.

Separates two distinct analytical domains:
- Domain A (Immutable Dataset Analytics): Derived strictly from a verified committed Gold
  snapshot (`gold/mvtec_3d_ad/snapshots/<snapshot_id>/`). Numerically reproducible on rebuild.
- Domain B (Mutable Operational Telemetry): Derived from `pipeline_runs.parquet` and
  `stage_runs.parquet` at a recorded `telemetry_cutoff_utc`. Reflects operational execution
  history up to that cutoff rather than immutable dataset content.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

from vista.analytics.gold_publisher import resolve_snapshot_dir
from vista.config import VistaConfig
from vista.contracts.schemas import verify_snapshot_directory
from vista.logging import get_logger

log = get_logger(__name__)

# Domain B (mutable operational telemetry) SQL files vs Domain A (immutable dataset analytics)
OPERATIONAL_TELEMETRY_SQL_FILES: frozenset[str] = frozenset({"07_pipeline_performance.sql"})

_IGNORED_REVISION_DIRS: frozenset[str] = frozenset(
    {"target", "logs", "dbt_packages", "__pycache__", ".pytest_cache"}
)


def classify_sql_domain(sql_filename: str) -> str:
    """Classify an analytical SQL file into Domain A (immutable dataset) or Domain B (operational telemetry)."""
    if sql_filename in OPERATIONAL_TELEMETRY_SQL_FILES:
        return "domain_b_mutable_operational_telemetry"
    return "domain_a_immutable_dataset_analytics"


def _hash_files_deterministically(base_dir: Path, files: list[Path]) -> str:
    h = hashlib.sha256()
    sorted_files = sorted(
        (f for f in files if f.is_file()),
        key=lambda p: p.relative_to(base_dir).as_posix(),
    )
    for fpath in sorted_files:
        rel = fpath.relative_to(base_dir).as_posix()
        raw = fpath.read_bytes().replace(b"\r\n", b"\n")
        h.update(f"FILE:{rel}:{len(raw)}\n".encode("utf-8"))
        h.update(raw)
        h.update(b"\n")
    return h.hexdigest()


def compute_dbt_project_revision(project_root: Path) -> str:
    """Compute a deterministic SHA-256 revision fingerprint over the dbt project definitions."""
    dbt_root = project_root / "dbt"
    if not dbt_root.is_dir():
        return "missing"
    files: list[Path] = []
    for p in dbt_root.rglob("*"):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(dbt_root).parts
        if any(part in _IGNORED_REVISION_DIRS for part in rel_parts):
            continue
        if p.suffix.lower() in {".sql", ".yml", ".yaml"}:
            files.append(p)
    return _hash_files_deterministically(dbt_root, files)


def compute_analytical_sql_revision(project_root: Path) -> str:
    """Compute a deterministic SHA-256 revision fingerprint over `analytics/sql/*.sql`."""
    sql_dir = project_root / "analytics" / "sql"
    if not sql_dir.is_dir():
        return "missing"
    return _hash_files_deterministically(sql_dir, list(sql_dir.glob("*.sql")))


def compute_report_generator_revision(project_root: Path) -> str:
    """Compute a deterministic SHA-256 revision fingerprint over the report/runner Python sources."""
    src_analytics = project_root / "src" / "vista" / "analytics"
    if not src_analytics.is_dir():
        return "missing"
    targets = [
        src_analytics / "reports.py",
        src_analytics / "duckdb_runner.py",
    ]
    return _hash_files_deterministically(src_analytics, targets)


@dataclass(frozen=True)
class QueryExecutionResult:
    sql_file: str
    columns: list[str]
    rows: list[tuple[Any, ...]]


def warehouse_db_path(cfg: VistaConfig, *, snapshot_id: str | None = None) -> Path:
    """Return the DuckDB warehouse file path (default latest path or snapshot-isolated path)."""
    if snapshot_id is not None:
        sid = snapshot_id.strip()
        if not sid or "/" in sid or "\\" in sid or sid in (".", ".."):
            raise ValueError(f"Invalid snapshot_id for warehouse path: {snapshot_id!r}")
        snap_wh = cfg.local_warehouse_dir / "snapshots" / sid
        snap_wh.mkdir(parents=True, exist_ok=True)
        return snap_wh / "vista_analytics.duckdb"
    cfg.local_warehouse_dir.mkdir(parents=True, exist_ok=True)
    return cfg.local_warehouse_dir / "vista_analytics.duckdb"


def _read_telemetry_cutoff(telemetry_dir: Path, snapshot_dir: Path) -> str:
    tmeta = telemetry_dir / "telemetry_meta.json"
    if tmeta.is_file():
        try:
            payload = json.loads(tmeta.read_text(encoding="utf-8"))
            if payload.get("telemetry_cutoff_utc"):
                return str(payload["telemetry_cutoff_utc"])
        except Exception:  # noqa: BLE001
            pass
    mf_path = snapshot_dir / "manifest.json"
    if mf_path.is_file():
        try:
            mf = json.loads(mf_path.read_text(encoding="utf-8"))
            if mf.get("telemetry_cutoff_utc"):
                return str(mf["telemetry_cutoff_utc"])
        except Exception:  # noqa: BLE001
            pass
    return "UNSPECIFIED"


def run_dbt_build(
    cfg: VistaConfig,
    *,
    snapshot_dir: Path | None = None,
    snapshot_id: str | None = None,
    telemetry_dir: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Execute `dbt build` (models + data tests) against a verified committed Gold snapshot.

    When `snapshot_id` is explicitly specified:
    - Resolves that exact snapshot strictly (fails closed if missing; never falls back to latest).
    - Builds into a snapshot-isolated DuckDB file (`data/warehouse/snapshots/<snapshot_id>/vista_analytics.duckdb`)
      unless `db_path` is explicitly provided, preventing historical rebuilds from clobbering
      the latest warehouse or mutating source Gold snapshots.
    """
    dbt_dir = cfg.project_root / "dbt"
    if snapshot_dir is not None:
        resolved_snap = snapshot_dir.resolve()
        ver = verify_snapshot_directory(resolved_snap)
        if snapshot_id is not None and ver.snapshot_id != snapshot_id:
            raise ValueError(
                f"Conflicting snapshot_dir ({ver.snapshot_id!r}) and snapshot_id ({snapshot_id!r})"
            )
    else:
        resolved_snap = resolve_snapshot_dir(cfg, snapshot_id=snapshot_id).resolve()
        ver = verify_snapshot_directory(resolved_snap)

    resolved_telemetry = (telemetry_dir or resolved_snap).resolve()
    if db_path is not None:
        resolved_db_path = db_path.resolve()
        resolved_db_path.parent.mkdir(parents=True, exist_ok=True)
    elif snapshot_id is not None:
        resolved_db_path = warehouse_db_path(cfg, snapshot_id=ver.snapshot_id).resolve()
    else:
        resolved_db_path = warehouse_db_path(cfg).resolve()

    telemetry_cutoff_utc = _read_telemetry_cutoff(resolved_telemetry, resolved_snap)
    dbt_rev = compute_dbt_project_revision(cfg.project_root)
    sql_rev = compute_analytical_sql_revision(cfg.project_root)
    rep_rev = compute_report_generator_revision(cfg.project_root)

    env = os.environ.copy()
    env["VISTA_GOLD_DIR"] = resolved_snap.as_posix()
    env["VISTA_TELEMETRY_DIR"] = resolved_telemetry.as_posix()
    env["VISTA_DUCKDB_PATH"] = resolved_db_path.as_posix()

    dbt_exe = Path(sys.executable).parent / ("dbt.exe" if os.name == "nt" else "dbt")
    cmd = [
        str(dbt_exe) if dbt_exe.exists() else "dbt",
        "build",
        "--project-dir",
        str(dbt_dir),
        "--profiles-dir",
        str(dbt_dir),
    ]
    log.info(
        "running_dbt_build",
        snapshot_id=ver.snapshot_id,
        gold_dir=resolved_snap.as_posix(),
        telemetry_dir=resolved_telemetry.as_posix(),
        telemetry_cutoff_utc=telemetry_cutoff_utc,
        duckdb_path=resolved_db_path.as_posix(),
    )
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        log.error(
            "dbt_build_failed",
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
        raise RuntimeError(
            f"dbt build failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    log.info("dbt_build_succeeded", snapshot_id=ver.snapshot_id)
    return {
        "returncode": proc.returncode,
        "snapshot_id": ver.snapshot_id,
        "snapshot_dir": str(resolved_snap),
        "manifest_sha256": ver.manifest_sha256,
        "telemetry_dir": str(resolved_telemetry),
        "telemetry_cutoff_utc": telemetry_cutoff_utc,
        "duckdb_path": str(resolved_db_path),
        "dbt_project_revision": dbt_rev,
        "analytical_sql_revision": sql_rev,
        "report_generator_revision": rep_rev,
        "stdout_tail": "\n".join(proc.stdout.splitlines()[-25:]),
    }


def execute_analytical_sql_suite(
    cfg: VistaConfig,
    *,
    db_path: Path | None = None,
    snapshot_id: str | None = None,
) -> dict[str, QueryExecutionResult]:
    """Execute all numbered SQL files in `analytics/sql/` against the DuckDB dbt warehouse."""
    resolved_db_path = (
        db_path.resolve()
        if db_path is not None
        else warehouse_db_path(cfg, snapshot_id=snapshot_id).resolve()
    )
    if not resolved_db_path.is_file():
        raise FileNotFoundError(
            f"DuckDB warehouse not found at {resolved_db_path}. Run dbt build first."
        )
    sql_dir = cfg.project_root / "analytics" / "sql"
    results: dict[str, QueryExecutionResult] = {}

    con = duckdb.connect(str(resolved_db_path), read_only=True)
    try:
        for sql_file in sorted(sql_dir.glob("*.sql")):
            query = sql_file.read_text(encoding="utf-8")
            rel = con.execute(query)
            cols = [desc[0] for desc in rel.description] if rel.description else []
            rows = rel.fetchall()
            results[sql_file.name] = QueryExecutionResult(
                sql_file=sql_file.name,
                columns=cols,
                rows=rows,
            )
            log.info("executed_analytical_sql", file=sql_file.name, rows=len(rows))
    finally:
        con.close()

    return results
