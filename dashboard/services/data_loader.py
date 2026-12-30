"""Read-only data-access layer for SQLite, JSON, and CSV analytical artifacts.

Guarantees:
- Pure Python stdlib (no Streamlit, Pandas, or Plotly imports).
- SQLite opened strictly via URI read-only mode (``?mode=ro``), safely encoded
  for spaces and special characters. Never creates a missing database file.
- Parameterized SQL for all filter values; connections closed deterministically.
- Missing CSV/JSON/SQLite values stay ``None`` (never coerced to zero).
- Cache-key helper includes resolved path, ``mtime_ns``, and file size.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import csv
import json
from pathlib import Path
import sqlite3
from typing import Any
from urllib.parse import quote

from dashboard.config import ArtifactSpec, get_artifact_spec


class ArtifactError(Exception):
    """Base error for dashboard artifact access failures."""


class ArtifactNotFoundError(ArtifactError):
    """Raised when a requested artifact file does not exist."""


class ArtifactValidationError(ArtifactError):
    """Raised when an artifact is malformed or missing required fields/tables."""


CacheKey = tuple[str, int, int]


def compute_file_cache_key(path: Path) -> CacheKey:
    """Return ``(resolved_path, mtime_ns, size_bytes)`` for safe cache invalidation."""
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ArtifactNotFoundError(f"Artifact not found: {resolved}")
    stat = resolved.stat()
    return (str(resolved), stat.st_mtime_ns, stat.st_size)


def build_sqlite_readonly_uri(db_path: Path) -> str:
    """Build a safely percent-encoded SQLite read-only URI for ``db_path``.

    Handles spaces and special characters in absolute paths on POSIX and Windows.
    Raises ``ArtifactNotFoundError`` if the database file does not exist so
    SQLite can never accidentally create an empty database.
    """
    resolved = db_path.expanduser().resolve()
    if not resolved.is_file():
        raise ArtifactNotFoundError(f"SQLite database not found: {resolved}")
    posix_path = resolved.as_posix()
    if not posix_path.startswith("/"):
        posix_path = "/" + posix_path
    encoded = quote(posix_path, safe="/:")
    return f"file:{encoded}?mode=ro"


@contextmanager
def connect_sqlite_readonly(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a read-only SQLite connection and guarantee deterministic closure."""
    target = db_path if db_path is not None else get_artifact_spec("sqlite_db").path
    uri = build_sqlite_readonly_uri(target)
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        # Defensive read-only guard on top of URI mode=ro
        conn.execute("PRAGMA query_only = ON;")
        yield conn
    except sqlite3.Error as exc:
        raise ArtifactValidationError(f"SQLite read-only access failed for {target}: {exc}") from exc
    finally:
        if conn is not None:
            conn.close()


def get_sqlite_table_names(db_path: Path | None = None) -> list[str]:
    """Return sorted user table names in the SQLite database."""
    with connect_sqlite_readonly(db_path) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    return [str(r["name"]) for r in rows]


def get_sqlite_table_row_counts(db_path: Path | None = None) -> dict[str, int]:
    """Return ``{table_name: row_count}`` for all user tables (read-only)."""
    with connect_sqlite_readonly(db_path) as conn:
        tables = [
            str(r["name"])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        counts: dict[str, int] = {}
        for tbl in tables:
            # Table names come strictly from sqlite_master above and are double-quoted
            safe_tbl = tbl.replace('"', '""')
            counts[tbl] = int(conn.execute(f'SELECT COUNT(*) FROM "{safe_tbl}"').fetchone()[0])
    return counts


def query_sqlite_rows(
    sql: str,
    params: Sequence[Any] = (),
    db_path: Path | None = None,
    required_tables: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Execute a parameterized read-only SELECT query and return dict rows."""
    stripped = sql.lstrip().upper()
    if not (stripped.startswith("SELECT") or stripped.startswith("WITH") or stripped.startswith("PRAGMA")):
        raise ArtifactValidationError("Only read-only SELECT/WITH/PRAGMA queries are allowed.")

    with connect_sqlite_readonly(db_path) as conn:
        if required_tables:
            existing = {
                str(r["name"])
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
            missing = [t for t in required_tables if t not in existing]
            if missing:
                raise ArtifactValidationError(f"Missing required SQLite tables: {missing}")
        try:
            rows = conn.execute(sql, tuple(params)).fetchall()
        except sqlite3.Error as exc:
            raise ArtifactValidationError(f"SQLite query failed: {exc}") from exc
    return [dict(r) for r in rows]


def load_json_file(
    path: Path,
    required_keys: Sequence[str] = (),
) -> dict[str, Any]:
    """Load and validate a JSON object artifact without mutating source values."""
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ArtifactNotFoundError(f"JSON artifact not found: {resolved}")
    try:
        with resolved.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ArtifactValidationError(f"Malformed JSON in {resolved}: {exc}") from exc
    except OSError as exc:
        raise ArtifactError(f"Could not read JSON artifact {resolved}: {exc}") from exc

    if not isinstance(data, dict):
        raise ArtifactValidationError(
            f"Expected JSON object in {resolved}, got {type(data).__name__}."
        )
    missing = [k for k in required_keys if k not in data]
    if missing:
        raise ArtifactValidationError(f"JSON artifact {resolved} missing required keys: {missing}")
    return data


def load_json_artifact(
    artifact_key: str,
    required_keys: Sequence[str] = (),
) -> dict[str, Any]:
    """Load a registered JSON artifact by key from ``dashboard.config``."""
    spec: ArtifactSpec = get_artifact_spec(artifact_key)
    if spec.kind != "json":
        raise ArtifactValidationError(f"Artifact {artifact_key!r} is kind={spec.kind!r}, expected 'json'.")
    return load_json_file(spec.path, required_keys=required_keys)


def load_csv_file(
    path: Path,
    required_columns: Sequence[str] = (),
    numeric_columns: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Load a CSV file preserving missing values as ``None`` (never coerced to 0)."""
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ArtifactNotFoundError(f"CSV artifact not found: {resolved}")

    try:
        with resolved.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise ArtifactValidationError(f"CSV artifact {resolved} has no header row.")
            missing_cols = [c for c in required_columns if c not in reader.fieldnames]
            if missing_cols:
                raise ArtifactValidationError(
                    f"CSV artifact {resolved} missing required columns: {missing_cols}"
                )
            numeric_set = set(numeric_columns)
            records: list[dict[str, Any]] = []
            for row_idx, raw_row in enumerate(reader, start=2):
                parsed: dict[str, Any] = {}
                for col, val in raw_row.items():
                    if col is None:
                        continue
                    if val is None or val.strip() == "":
                        parsed[col] = None
                    elif col in numeric_set:
                        try:
                            parsed[col] = float(val)
                        except ValueError as exc:
                            raise ArtifactValidationError(
                                f"Invalid numeric value {val!r} in {resolved} row {row_idx}, col {col!r}."
                            ) from exc
                    else:
                        parsed[col] = val.strip()
                records.append(parsed)
    except OSError as exc:
        raise ArtifactError(f"Could not read CSV artifact {resolved}: {exc}") from exc

    return records


def load_csv_artifact(
    artifact_key: str,
    required_columns: Sequence[str] = (),
    numeric_columns: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Load a registered CSV artifact by key from ``dashboard.config``."""
    spec = get_artifact_spec(artifact_key)
    if spec.kind != "csv":
        raise ArtifactValidationError(f"Artifact {artifact_key!r} is kind={spec.kind!r}, expected 'csv'.")
    return load_csv_file(
        spec.path,
        required_columns=required_columns,
        numeric_columns=numeric_columns,
    )


def load_consumption_rows(
    dataset_name: str,
    zone_ids: Sequence[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Load consumption rows joined with ``dim_date`` and ``dim_zone`` (read-only)."""
    clauses = ["fc.dataset_name = ?"]
    params: list[Any] = [dataset_name]
    if zone_ids:
        placeholders = ",".join("?" for _ in zone_ids)
        clauses.append(f"fc.zone_id IN ({placeholders})")
        params.extend(zone_ids)
    if start_date:
        clauses.append("dd.full_date >= ?")
        params.append(start_date)
    if end_date:
        clauses.append("dd.full_date <= ?")
        params.append(end_date)

    where_sql = " AND ".join(clauses)
    sql = f"""
        SELECT
            fc.dataset_name,
            dd.full_date AS date,
            fc.zone_id,
            dz.zone_name,
            dz.zone_type,
            fc.demand_liters,
            fc.temperature_c,
            fc.humidity_pct,
            fc.rainfall_mm,
            fc.occupancy_factor,
            fc.occupancy_count,
            fc.is_injected_anomaly,
            fc.anomaly_type,
            fc.data_origin,
            dd.dayofweek,
            dd.is_weekend,
            dd.is_holiday,
            dd.academic_period
        FROM fact_consumption fc
        JOIN dim_date dd ON fc.date_key = dd.date_key
        JOIN dim_zone dz ON fc.zone_id = dz.zone_id
        WHERE {where_sql}
        ORDER BY dd.full_date, fc.zone_id
    """
    return query_sqlite_rows(
        sql,
        params=params,
        db_path=db_path,
        required_tables=("fact_consumption", "dim_date", "dim_zone"),
    )


def load_model_runs(
    dataset_name: str | None = None,
    split_label: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Load archived and upgraded benchmark rows from ``fact_model_runs``."""
    clauses: list[str] = []
    params: list[Any] = []
    if dataset_name:
        clauses.append("dataset_name = ?")
        params.append(dataset_name)
    if split_label:
        clauses.append("split_label = ?")
        params.append(split_label)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT
            dataset_name, model_name, model_family, zone_scope,
            horizon_days, split_label, n_samples, mae_liters, rmse_liters,
            mape_percent, smape_percent, r2, notes, recorded_at
        FROM fact_model_runs
        {where_sql}
        ORDER BY dataset_name, split_label, zone_scope, horizon_days, model_name
    """
    return query_sqlite_rows(
        sql,
        params=params,
        db_path=db_path,
        required_tables=("fact_model_runs",),
    )


def load_forecasts(
    dataset_name: str,
    model_name: str | None = None,
    zone_ids: Sequence[str] | None = None,
    horizon_days: int | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Load forecast rows joined with ``dim_date`` preserving null uncertainty bounds."""
    clauses = ["ff.dataset_name = ?"]
    params: list[Any] = [dataset_name]
    if model_name:
        clauses.append("ff.model_name = ?")
        params.append(model_name)
    if zone_ids:
        placeholders = ",".join("?" for _ in zone_ids)
        clauses.append(f"ff.zone_id IN ({placeholders})")
        params.extend(zone_ids)
    if horizon_days is not None:
        clauses.append("ff.horizon_days = ?")
        params.append(int(horizon_days))
    where_sql = " AND ".join(clauses)
    sql = f"""
        SELECT
            ff.dataset_name,
            dd.full_date AS date,
            ff.zone_id,
            ff.model_name,
            ff.horizon_days,
            ff.actual_liters,
            ff.predicted_liters,
            ff.lower_80_liters,
            ff.upper_80_liters,
            ff.residual_liters
        FROM fact_forecast ff
        JOIN dim_date dd ON ff.date_key = dd.date_key
        WHERE {where_sql}
        ORDER BY dd.full_date, ff.zone_id, ff.model_name, ff.horizon_days
    """
    return query_sqlite_rows(
        sql,
        params=params,
        db_path=db_path,
        required_tables=("fact_forecast", "dim_date"),
    )


def load_anomalies(
    dataset_name: str,
    detector_name: str | None = None,
    zone_ids: Sequence[str] | None = None,
    flagged_only: bool = False,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Load anomaly rows joined with ``dim_date`` preserving ground-truth nullability."""
    clauses = ["fa.dataset_name = ?"]
    params: list[Any] = [dataset_name]
    if detector_name:
        clauses.append("fa.detector_name = ?")
        params.append(detector_name)
    if zone_ids:
        placeholders = ",".join("?" for _ in zone_ids)
        clauses.append(f"fa.zone_id IN ({placeholders})")
        params.extend(zone_ids)
    if flagged_only:
        clauses.append("fa.is_flagged = 1")
    where_sql = " AND ".join(clauses)
    sql = f"""
        SELECT
            fa.dataset_name,
            dd.full_date AS date,
            fa.zone_id,
            fa.detector_name,
            fa.demand_liters,
            fa.expected_liters,
            fa.score,
            fa.severity,
            fa.is_flagged,
            fa.is_injected_truth,
            fa.reason
        FROM fact_anomaly fa
        JOIN dim_date dd ON fa.date_key = dd.date_key
        WHERE {where_sql}
        ORDER BY dd.full_date, fa.zone_id, fa.detector_name
    """
    return query_sqlite_rows(
        sql,
        params=params,
        db_path=db_path,
        required_tables=("fact_anomaly", "dim_date"),
    )


__all__ = [
    "ArtifactError",
    "ArtifactNotFoundError",
    "ArtifactValidationError",
    "CacheKey",
    "build_sqlite_readonly_uri",
    "compute_file_cache_key",
    "connect_sqlite_readonly",
    "get_sqlite_table_names",
    "get_sqlite_table_row_counts",
    "load_anomalies",
    "load_consumption_rows",
    "load_csv_artifact",
    "load_csv_file",
    "load_forecasts",
    "load_json_artifact",
    "load_json_file",
    "load_model_runs",
    "query_sqlite_rows",
]
