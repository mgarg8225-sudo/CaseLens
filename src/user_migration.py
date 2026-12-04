"""
src/user_migration.py - Explicit, Conflict-Safe DuckDB-to-PostgreSQL User Account Importer.

Architectural & Security Guarantees:
1. Never runs automatically during application startup. Must be invoked explicitly via CLI or helper.
2. Dry-run by default (dry_run=True) with zero database writes.
3. Non-dry-run imports require explicit opt-in (confirm_import=True / --confirm-import).
4. Preserves existing user IDs and Argon2id password hashes verbatim without re-hashing.
5. Runs AuthUserRepository.check_import_conflicts() inside a single PostgreSQL transaction protected
   by a concurrency-safe advisory lock before attempting any insert.
6. Refuses to import if any unresolved conflicts exist; never overwrites or silently merges accounts.
7. Never logs, prints, or serializes password hashes or plaintext secrets.
"""

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional

import duckdb

from src.database import get_db_cursor, is_postgres_enabled
from src.repository import AuthUserRepository

logger = logging.getLogger("caselens.user_migration")

# Advisory lock key dedicated to DuckDB -> public.app_users migration
APP_USERS_IMPORT_ADVISORY_LOCK = (1129074259, 1005)


class ConcurrentUserImportError(RuntimeError):
    """Raised when another DuckDB-to-PostgreSQL user import already holds the advisory lock."""


class UserImportConflictError(RuntimeError):
    """Raised when unresolved conflicts prevent safe DuckDB-to-PostgreSQL import."""

    def __init__(self, report: Dict[str, Any]):
        self.report = report
        super().__init__(
            f"Refusing user import: {report.get('conflict_count', 0)} unresolved conflict(s) detected."
        )


def _strip_secret_fields(obj: Any) -> Any:
    """Recursively strips secret-bearing keys from any diagnostic structure."""
    if isinstance(obj, dict):
        return {
            k: _strip_secret_fields(v)
            for k, v in obj.items()
            if str(k).lower() not in {"password", "password_hash", "secret", "token"}
        }
    if isinstance(obj, list):
        return [_strip_secret_fields(item) for item in obj]
    return obj


def read_legacy_duckdb_users(duckdb_path: str) -> List[Dict[str, Any]]:
    """
    Explicitly reads legacy user records from a DuckDB database file in read-only mode.
    Does not auto-create tables or fallback paths.
    """
    if not isinstance(duckdb_path, str) or not duckdb_path.strip():
        raise ValueError("duckdb_path must be a non-empty file path.")

    clean_path = duckdb_path.strip()
    if clean_path != ":memory:" and not os.path.exists(clean_path):
        raise FileNotFoundError(f"DuckDB database file not found: {clean_path}")

    conn = duckdb.connect(database=clean_path, read_only=(clean_path != ":memory:"))
    try:
        table_exists = conn.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'users';"
        ).fetchone()
        if not table_exists or int(table_exists[0]) == 0:
            raise RuntimeError("Source DuckDB database does not contain a 'users' table.")

        rows = conn.execute(
            """
            SELECT id, username, password_hash, role, agency, district, is_active,
                   failed_attempts, locked_until
            FROM users
            ORDER BY id ASC;
            """
        ).fetchall()
    finally:
        conn.close()

    records: List[Dict[str, Any]] = []
    for row in rows:
        records.append({
            "id": row[0],
            "username": row[1],
            "password_hash": row[2],
            "role": row[3],
            "agency": row[4],
            "district": row[5],
            "is_active": bool(row[6]) if row[6] is not None else True,
            "failed_attempts": AuthUserRepository._validate_failed_attempts(row[7]),
            "locked_until": AuthUserRepository._validate_locked_until(row[8]),
        })
    return records


def _normalize_source_lockout_states(source_users: List[Dict[str, Any]]) -> None:
    """Validates and normalizes failed_attempts and locked_until across all source records before writes."""
    for src in source_users:
        raw_failed = src["failed_attempts"] if "failed_attempts" in src else 0
        src["failed_attempts"] = AuthUserRepository._validate_failed_attempts(raw_failed)
        src["locked_until"] = AuthUserRepository._validate_locked_until(src.get("locked_until"))


def _extract_advisory_lock_acquired(row: Any) -> bool:
    """Extracts boolean result from SELECT pg_try_advisory_xact_lock(...) row across drivers/mocks."""
    if row is None:
        return False
    if isinstance(row, dict):
        if "acquired" in row:
            return bool(row["acquired"])
        if "pg_try_advisory_xact_lock" in row:
            return bool(row["pg_try_advisory_xact_lock"])
        if len(row) == 1:
            return bool(next(iter(row.values())))
        return False
    if isinstance(row, (list, tuple)):
        return bool(row[0]) if row else False
    return bool(row)


def _build_safe_report(
    *,
    mode: str,
    status: str,
    analysis: Dict[str, Any],
    imported_ids: List[str],
) -> Dict[str, Any]:
    """Constructs a strictly non-secret migration summary report."""
    summary = analysis.get("summary", {})
    ready_items = analysis.get("ready_to_insert", [])
    already_items = analysis.get("already_imported", [])
    conflicts = _strip_secret_fields(analysis.get("conflicts", []))

    return {
        "mode": mode,
        "status": status,
        "total_source": int(summary.get("total_source", 0)),
        "ready_count": int(summary.get("ready_count", len(ready_items))),
        "already_imported_count": int(summary.get("already_imported_count", len(already_items))),
        "conflict_count": int(summary.get("conflict_count", len(conflicts))),
        "imported_count": len(imported_ids),
        "skipped_already_imported_count": int(summary.get("already_imported_count", len(already_items))),
        "has_conflicts": bool(analysis.get("has_conflicts", False)),
        "ready_user_ids": [str(item["id"]) for item in ready_items],
        "imported_user_ids": list(imported_ids),
        "already_imported_user_ids": [str(item["id"]) for item in already_items],
        "conflicts": conflicts,
    }


def migrate_duckdb_users_to_postgres(
    duckdb_path: str,
    *,
    dry_run: bool = True,
    confirm_import: bool = False,
) -> Dict[str, Any]:
    """
    Explicitly migrates user accounts from a legacy DuckDB file into PostgreSQL public.app_users.

    Safety rules:
    - dry_run=True performs conflict analysis inside a read-only transaction with zero writes.
    - dry_run=False requires confirm_import=True; otherwise raises ValueError immediately.
    - Fails closed if PostgreSQL is not enabled (never writes to fallback RAM).
    - Acquires pg_try_advisory_xact_lock inside a single commit=True transaction on import.
    - Refuses all inserts if check_import_conflicts() reports any unresolved conflicts.
    """
    if not dry_run and not confirm_import:
        raise ValueError(
            "Explicit opt-in is required for import: pass confirm_import=True (--confirm-import) "
            "or run with dry_run=True."
        )

    if not is_postgres_enabled():
        raise RuntimeError(
            "PostgreSQL is not enabled (DATABASE_URL and psycopg driver required) for user migration."
        )

    source_users = read_legacy_duckdb_users(duckdb_path)
    _normalize_source_lockout_states(source_users)

    if dry_run:
        with get_db_cursor(commit=False) as cur:
            analysis = AuthUserRepository.check_import_conflicts(source_users, cur=cur)

        report = _build_safe_report(
            mode="dry_run",
            status="conflicts_detected" if analysis["has_conflicts"] else "dry_run_ok",
            analysis=analysis,
            imported_ids=[],
        )
        logger.info(
            "User migration dry-run completed: total=%d ready=%d already_imported=%d conflicts=%d",
            report["total_source"],
            report["ready_count"],
            report["already_imported_count"],
            report["conflict_count"],
        )
        return report

    # Build source lookup by stripped ID for exact verbatim Argon2id hash preservation
    source_by_id: Dict[str, Dict[str, Any]] = {}
    for src in source_users:
        raw_id = src.get("id")
        if isinstance(raw_id, str) and raw_id.strip():
            sid = raw_id.strip()
            if sid not in source_by_id:
                source_by_id[sid] = src

    with get_db_cursor(commit=True) as cur:
        cur.execute(
            "SELECT pg_try_advisory_xact_lock(%s, %s) AS acquired;",
            APP_USERS_IMPORT_ADVISORY_LOCK,
        )
        lock_row = cur.fetchone()
        if not _extract_advisory_lock_acquired(lock_row):
            raise ConcurrentUserImportError(
                "Concurrent DuckDB-to-PostgreSQL user import already in progress."
            )

        analysis = AuthUserRepository.check_import_conflicts(source_users, cur=cur)
        if analysis["has_conflicts"]:
            conflict_report = _build_safe_report(
                mode="import",
                status="aborted_conflicts",
                analysis=analysis,
                imported_ids=[],
            )
            logger.warning(
                "User migration aborted before writes due to %d unresolved conflict(s).",
                conflict_report["conflict_count"],
            )
            raise UserImportConflictError(conflict_report)

        imported_ids: List[str] = []
        for ready_item in analysis["ready_to_insert"]:
            sid = str(ready_item["id"])
            src = source_by_id[sid]
            AuthUserRepository.create_user(
                user_id=sid,
                username=str(src["username"]).strip(),
                password_hash=str(src["password_hash"]),
                role=str(src["role"]).strip().lower(),
                agency=src.get("agency"),
                district=src.get("district"),
                is_active=bool(src.get("is_active", True)),
                failed_attempts=src["failed_attempts"],
                locked_until=src["locked_until"],
                cur=cur,
            )
            imported_ids.append(sid)

    report = _build_safe_report(
        mode="import",
        status="imported" if imported_ids else "up_to_date",
        analysis=analysis,
        imported_ids=imported_ids,
    )
    logger.info(
        "User migration finished: imported=%d skipped_existing=%d",
        report["imported_count"],
        report["skipped_already_imported_count"],
    )
    return report


def main(argv: Optional[List[str]] = None) -> int:
    """Explicit CLI entrypoint for operator-triggered DuckDB-to-PostgreSQL user migration."""
    parser = argparse.ArgumentParser(
        description="Conflict-safe DuckDB-to-PostgreSQL CaseLens user importer (dry-run by default)."
    )
    parser.add_argument(
        "--duckdb-path",
        required=True,
        help="Path to the legacy DuckDB file containing the users table.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Analyze conflicts only without writing to PostgreSQL (default if --confirm-import omitted).",
    )
    parser.add_argument(
        "--confirm-import",
        action="store_true",
        default=False,
        help="Explicit opt-in flag required to execute non-dry-run PostgreSQL inserts.",
    )
    args = parser.parse_args(argv)

    run_dry = args.dry_run or not args.confirm_import
    try:
        report = migrate_duckdb_users_to_postgres(
            args.duckdb_path,
            dry_run=run_dry,
            confirm_import=bool(args.confirm_import and not args.dry_run),
        )
        print(json.dumps(report, indent=2))
        return 2 if report.get("has_conflicts") else 0
    except UserImportConflictError as exc:
        print(json.dumps(exc.report, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
