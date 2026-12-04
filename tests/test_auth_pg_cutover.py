"""
tests/test_auth_pg_cutover.py - Tests for CaseLens Phase 2.2C.2:
Auth Service Cutover, Seeding & Lifespan PG Integration, Conflict-Safe DuckDB-to-PG Importer,
and Live JWT Account Deactivation Enforcement.

All PostgreSQL calls are mocked and use synthetic users only. No live DB or .env is read.
"""

import asyncio
import json
import logging
import os
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import duckdb
import pytest
from fastapi import HTTPException
from starlette.testclient import TestClient

# Guard environment before importing API modules
os.environ["APP_ENV"] = "test"
os.environ["ALLOW_IN_MEMORY_FALLBACK"] = "1"
os.environ.pop("DATABASE_URL", None)

from src import api as api_mod
from src import auth as auth_mod
from src import seed_users as seed_mod
from src import user_migration as mig_mod
from src.repository import APP_USER_VALID_ROLES, AuthUserRepository


# ==============================================================================
# In-memory fake PostgreSQL public.app_users backing store & cursor
# ==============================================================================


class _FakePgUniqueError(Exception):
    pgcode = "23505"


class _FakePgAppUsersDB:
    """Thread-local transactional fake for public.app_users used across auth, seed, JWT, and importer tests."""

    def __init__(self, initial_rows=None, *, lock_busy: bool = False):
        self.rows = {}  # id -> dict
        for r in (initial_rows or []):
            self.rows[str(r["id"])] = dict(r)
        self.lock_busy = lock_busy
        self.commits = 0
        self.rollbacks = 0
        self.advisory_locks_attempted = 0
        self.write_sql_count = 0

    @contextmanager
    def cursor_ctx(self, commit: bool = False, fail_on_insert_index: int = 0):
        tx_snapshot = {k: dict(v) for k, v in self.rows.items()}
        cur = _FakePgCursor(self, fail_on_insert_index=fail_on_insert_index)
        try:
            yield cur
            if commit:
                self.commits += 1
            else:
                # Read-only transactions preserve existing state
                self.rows = tx_snapshot
        except Exception:
            self.rows = tx_snapshot
            self.rollbacks += 1
            raise


class _FakePgCursor:
    def __init__(self, db: _FakePgAppUsersDB, fail_on_insert_index: int = 0):
        self.db = db
        self.fail_on_insert_index = fail_on_insert_index
        self._savepoints = {}
        self._insert_calls = 0
        self._last_row = None
        self._last_rows = []
        self.executed_sql = []

    def execute(self, sql, params=None):
        norm = " ".join(str(sql).split())
        self.executed_sql.append((norm, params))

        if norm.startswith("SELECT pg_try_advisory_xact_lock"):
            self.db.advisory_locks_attempted += 1
            self._last_row = {"acquired": not self.db.lock_busy}
            self._last_rows = [self._last_row]
            return

        if norm.startswith("SAVEPOINT "):
            sp = norm.split()[1].rstrip(";")
            self._savepoints[sp] = {k: dict(v) for k, v in self.db.rows.items()}
            return

        if norm.startswith("ROLLBACK TO SAVEPOINT "):
            sp = norm.split()[3].rstrip(";")
            if sp in self._savepoints:
                self.db.rows = self._savepoints[sp]
            return

        if norm.startswith("RELEASE SAVEPOINT "):
            sp = norm.split()[2].rstrip(";")
            self._savepoints.pop(sp, None)
            return

        if "SELECT id, username, password_hash, role, agency, district, is_active FROM public.app_users;" in norm:
            rows = [dict(v) for v in self.db.rows.values()]
            self._last_rows = rows
            self._last_row = rows[0] if rows else None
            return

        if "FROM public.app_users WHERE id = %s" in norm:
            uid = str(params[0])
            row = self.db.rows.get(uid)
            self._last_row = dict(row) if row else None
            self._last_rows = [self._last_row] if self._last_row else []
            return

        if "FROM public.app_users WHERE LOWER(username) = LOWER(%s)" in norm:
            target = str(params[0]).strip().lower()
            match = None
            for row in self.db.rows.values():
                if str(row["username"]).strip().lower() == target:
                    match = dict(row)
                    break
            self._last_row = match
            self._last_rows = [match] if match else []
            return

        if "FROM public.app_users ORDER BY LOWER(username)" in norm:
            limit, offset = int(params[0]), int(params[1])
            ordered = sorted(self.db.rows.values(), key=lambda r: str(r["username"]).lower())
            sliced = [dict(r) for r in ordered[offset:offset + limit]]
            self._last_rows = sliced
            self._last_row = sliced[0] if sliced else None
            return

        if norm.startswith("INSERT INTO public.app_users"):
            self.db.write_sql_count += 1
            self._insert_calls += 1
            if self.fail_on_insert_index and self._insert_calls == self.fail_on_insert_index:
                raise RuntimeError("Simulated mid-transaction INSERT failure")
            (
                uid,
                uname,
                pw_hash,
                role,
                agency,
                district,
                is_active,
                failed_attempts,
                locked_until,
                created_at,
                updated_at,
            ) = params
            if str(uid) in self.db.rows:
                raise _FakePgUniqueError("duplicate primary key")
            for existing in self.db.rows.values():
                if str(existing["username"]).strip().lower() == str(uname).strip().lower():
                    raise _FakePgUniqueError("duplicate key uq_app_users_username_lower")
            rec = {
                "id": str(uid),
                "username": str(uname),
                "password_hash": str(pw_hash),
                "role": str(role),
                "agency": agency,
                "district": district,
                "is_active": bool(is_active),
                "failed_attempts": int(failed_attempts),
                "locked_until": locked_until,
                "created_at": created_at,
                "updated_at": updated_at,
            }
            self.db.rows[str(uid)] = rec
            self._last_row = dict(rec)
            self._last_rows = [self._last_row]
            return

        if norm.startswith("UPDATE public.app_users SET is_active = %s"):
            self.db.write_sql_count += 1
            is_active, updated_at, uid = params
            rec = self.db.rows.get(str(uid))
            if rec:
                rec["is_active"] = bool(is_active)
                rec["updated_at"] = updated_at
                self._last_row = dict(rec)
                self._last_rows = [self._last_row]
            else:
                self._last_row = None
                self._last_rows = []
            return

        if norm.startswith("UPDATE public.app_users SET failed_attempts = CASE"):
            self.db.write_sql_count += 1
            ref_ts, _, _, max_attempts, lock_expiry, updated_at, uid = params
            rec = self.db.rows.get(str(uid))
            if not rec:
                self._last_row = None
                self._last_rows = []
                return
            locked_until = rec.get("locked_until")
            if locked_until is not None and locked_until <= ref_ts:
                next_attempts = 1
            else:
                next_attempts = int(rec.get("failed_attempts", 0)) + 1

            if locked_until is not None and locked_until > ref_ts:
                next_lock = locked_until
            elif next_attempts >= max_attempts:
                next_lock = lock_expiry
            else:
                next_lock = None

            rec["failed_attempts"] = next_attempts
            rec["locked_until"] = next_lock
            rec["updated_at"] = updated_at
            self._last_row = dict(rec)
            self._last_rows = [self._last_row]
            return

        if norm.startswith("UPDATE public.app_users SET failed_attempts = 0, locked_until = NULL"):
            self.db.write_sql_count += 1
            updated_at, uid = params
            rec = self.db.rows.get(str(uid))
            if rec:
                rec["failed_attempts"] = 0
                rec["locked_until"] = None
                rec["updated_at"] = updated_at
                self._last_row = dict(rec)
                self._last_rows = [self._last_row]
            else:
                self._last_row = None
                self._last_rows = []
            return

        if "UPDATE public.privacy_budget SET" in norm or "FROM public.privacy_budget WHERE id = %s" in norm:
            self._last_row = {
                "epsilon_total": 10.0,
                "epsilon_spent": 0.25,
                "delta_total": 1e-4,
                "delta_spent": 1e-4,
            }
            self._last_rows = [self._last_row]
            return

        if "FROM public.privacy_budget_ledger" in norm or "FROM public.audit_log" in norm or "FROM public.datasets" in norm:
            self._last_row = None
            self._last_rows = []
            return

        if "INTO public.audit_log" in norm or "INTO public.privacy_budget" in norm:
            self._last_row = None
            self._last_rows = []
            return

        raise AssertionError(f"Unhandled SQL in FakePgCursor: {norm}")

    def fetchone(self):
        return self._last_row

    def fetchall(self):
        return list(self._last_rows)


@pytest.fixture(autouse=True)
def isolate_env(monkeypatch):
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("ALLOW_IN_MEMORY_FALLBACK", "1")
    monkeypatch.setenv("JWT_SECRET_KEY", "phase-22c2-cutover-jwt-test-secret-32b!!")
    monkeypatch.delenv("CASELENS_ENV", raising=False)
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.delenv("RENDER_SERVICE_ID", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr("src.auth.load_env_file", lambda *a, **kw: None)
    monkeypatch.setattr("src.seed_users.load_env_file", lambda *a, **kw: None)


def _patch_pg(monkeypatch, pg_db: _FakePgAppUsersDB, *, fail_on_insert_index: int = 0):
    monkeypatch.setattr("src.database.is_postgres_enabled", lambda: True)
    monkeypatch.setattr("src.repository.is_postgres_enabled", lambda: True)
    monkeypatch.setattr("src.user_migration.is_postgres_enabled", lambda: True)
    monkeypatch.setattr(
        "src.repository.get_db_cursor",
        lambda commit=False: pg_db.cursor_ctx(commit=commit, fail_on_insert_index=fail_on_insert_index),
    )
    monkeypatch.setattr(
        "src.user_migration.get_db_cursor",
        lambda commit=False: pg_db.cursor_ctx(commit=commit, fail_on_insert_index=fail_on_insert_index),
    )


def _create_synthetic_duckdb(path: str, users: list):
    conn = duckdb.connect(database=path)
    auth_mod.init_auth_db(conn)
    for u in users:
        conn.execute(
            """
            INSERT INTO users (id, username, password_hash, role, agency, district, is_active, failed_attempts, locked_until)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                u["id"],
                u["username"],
                u["password_hash"],
                u["role"],
                u.get("agency"),
                u.get("district"),
                bool(u.get("is_active", True)),
                int(u.get("failed_attempts", 0)),
                u.get("locked_until"),
            ],
        )
    conn.close()


# ==============================================================================
# 1. Authentication integration with PostgreSQL (mocked)
# ==============================================================================


def test_pg_auth_create_login_lockout_reset_and_list_without_hashes(monkeypatch):
    """Covers PG user creation, duplicate rejection, login success, lockout, reset, and safe listing."""
    pg_db = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db)

    with patch("src.auth.get_db", side_effect=AssertionError("DuckDB must never be touched in PG mode")):
        created = auth_mod.create_user_record(
            username="pg_officer",
            password="OfficerSecret2026!",
            role="police",
            district="D3_Rudrapur",
        )
        assert created["username"] == "pg_officer"
        assert created["agency"] == "police"
        assert "password_hash" not in created

        # Duplicate creation rejected (case-insensitive)
        with pytest.raises(HTTPException) as dup_exc:
            auth_mod.create_user_record("PG_OFFICER", "AnotherPass2026!", "police")
        assert dup_exc.value.status_code == 400

        # Unknown user performs dummy Argon2 verify & returns generic 401
        with patch("src.auth.verify_password", wraps=auth_mod.verify_password) as spy_verify:
            with pytest.raises(HTTPException) as unk_exc:
                auth_mod.authenticate_user("unknown_ghost_user", "AnyPassword2026!")
            assert unk_exc.value.status_code == 401
            assert spy_verify.call_count == 1
            assert spy_verify.call_args[0][0] == auth_mod._DUMMY_ARGON2_HASH

        # 4 failed attempts -> 401; 5th -> 403 lockout
        for _ in range(4):
            with pytest.raises(HTTPException) as fail_exc:
                auth_mod.authenticate_user("pg_officer", "WrongPass2026!")
            assert fail_exc.value.status_code == 401

        with pytest.raises(HTTPException) as lock_exc:
            auth_mod.authenticate_user("pg_officer", "WrongPass2026!")
        assert lock_exc.value.status_code == 403
        assert "locked" in lock_exc.value.detail.lower()

        # Correct password while actively locked still returns 403
        with pytest.raises(HTTPException) as locked_good_exc:
            auth_mod.authenticate_user("pg_officer", "OfficerSecret2026!")
        assert locked_good_exc.value.status_code == 403

        # Simulate lockout expiry -> successful login resets failed_attempts & locked_until atomically
        pg_db.rows[created["id"]]["locked_until"] = datetime.now(timezone.utc) - timedelta(minutes=1)
        ok_user = auth_mod.authenticate_user("pg_officer", "OfficerSecret2026!")
        assert ok_user["username"] == "pg_officer"
        assert "password_hash" not in ok_user
        assert pg_db.rows[created["id"]]["failed_attempts"] == 0
        assert pg_db.rows[created["id"]]["locked_until"] is None

        # Inactive user rejected with 403 on login; active user accepted after reactivation
        deact = auth_mod.set_user_active_status(created["id"], False)
        assert deact["is_active"] is False and "password_hash" not in deact
        with pytest.raises(HTTPException) as inact_exc:
            auth_mod.authenticate_user("pg_officer", "OfficerSecret2026!")
        assert inact_exc.value.status_code == 403
        assert "deactivated" in inact_exc.value.detail.lower()

        react = auth_mod.set_user_active_status(created["id"], True)
        assert react["is_active"] is True
        ok_again = auth_mod.authenticate_user("pg_officer", "OfficerSecret2026!")
        assert ok_again["id"] == created["id"]

        # Listing omits all password_hash fields
        all_users = auth_mod.list_all_users()
        assert len(all_users) == 1
        assert "password_hash" not in all_users[0]


def test_pg_auth_errors_fail_closed_without_duckdb_fallback(monkeypatch):
    """PG errors propagate cleanly and never silently fall back to DuckDB."""
    monkeypatch.setattr("src.database.is_postgres_enabled", lambda: True)
    monkeypatch.setattr("src.repository.is_postgres_enabled", lambda: True)
    monkeypatch.setattr(
        "src.repository.get_db_cursor",
        MagicMock(side_effect=RuntimeError("PG cluster unreachable")),
    )

    with patch("src.auth.get_db", side_effect=AssertionError("Must not fall back to DuckDB")):
        with pytest.raises(RuntimeError, match="PG cluster unreachable"):
            auth_mod.authenticate_user("admin", "SomeSecret2026!")
        with pytest.raises(RuntimeError, match="PG cluster unreachable"):
            auth_mod.create_user_record("new_pg_user", "SomeSecret2026!", "viewer")
        with pytest.raises(RuntimeError, match="PG cluster unreachable"):
            auth_mod.list_all_users()


def test_admin_user_routes_reject_api_keys_even_in_pg_mode(monkeypatch):
    """Admin user routes strictly require JWT admin and reject shared API keys."""
    pg_db = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db)
    monkeypatch.setenv("API_KEY_ADMIN", "pg-test-admin-api-key")

    admin_hash = auth_mod.hash_password("AdminRouteSecret2026!")
    pg_db.rows["admin-pg-1"] = {
        "id": "admin-pg-1",
        "username": "admin_pg",
        "password_hash": admin_hash,
        "role": "admin",
        "agency": None,
        "district": None,
        "is_active": True,
        "failed_attempts": 0,
        "locked_until": None,
        "created_at": datetime.now(timezone.utc),
        "updated_at": datetime.now(timezone.utc),
    }

    # Avoid startup seeding mutation interfering
    monkeypatch.setattr("src.seed_users.init_demo_users", lambda **kw: {})
    monkeypatch.setattr("src.seed_users.seed_judge_users", lambda **kw: {})

    client = TestClient(api_mod.create_app())
    assert client.get("/api/v1/auth/users", headers={"X-API-Key": "pg-test-admin-api-key"}).status_code == 403
    assert client.post(
        "/api/v1/auth/users",
        json={"username": "u_test_key", "password": "ValidPassword2026!", "role": "viewer"},
        headers={"X-API-Key": "pg-test-admin-api-key"},
    ).status_code == 403

    jwt_tok = auth_mod.create_access_token("admin-pg-1", "admin_pg", "admin")
    resp = client.get("/api/v1/auth/users", headers={"Authorization": f"Bearer {jwt_tok}"})
    assert resp.status_code == 200
    assert "password_hash" not in json.dumps(resp.json())


# ==============================================================================
# 2. Seeding & startup initialization in PostgreSQL mode
# ==============================================================================


def test_pg_seeding_idempotent_preserves_existing_hashes_ids_and_custom_users(monkeypatch):
    """PG seeding never overwrites hashes, regenerates IDs, or deletes custom accounts."""
    custom_admin_hash = auth_mod.hash_password("ExistingProdAdmin2026!")
    custom_user_hash = auth_mod.hash_password("CustomInvestigator2026!")
    pg_db = _FakePgAppUsersDB([
        {
            "id": "fixed-admin-uuid-123",
            "username": "admin",
            "password_hash": custom_admin_hash,
            "role": "admin",
            "agency": None,
            "district": None,
            "is_active": False,  # intentionally inactive
            "failed_attempts": 3,
            "locked_until": None,
        },
        {
            "id": "custom-user-999",
            "username": "custom_prosecutor",
            "password_hash": custom_user_hash,
            "role": "prosecutor",
            "agency": "prosecutor",
            "district": "D2",
            "is_active": True,
            "failed_attempts": 0,
            "locked_until": None,
        },
    ])
    _patch_pg(monkeypatch, pg_db)
    monkeypatch.setenv("ADMIN_PASSWORD", "DifferentBootstrapPass2026!")
    monkeypatch.setenv("VIEWER_PASSWORD", "ViewerBootstrapPass2026!")
    monkeypatch.setenv("ANALYST_PASSWORD", "AnalystBootstrapPass2026!")

    with patch("src.auth.get_db", side_effect=AssertionError("DuckDB must not be opened in PG mode")):
        res1 = seed_mod.init_demo_users(only_if_missing=False, print_output=False)
        res2 = seed_mod.init_demo_users(only_if_missing=True, print_output=False)

    assert res1["admin"]["id"] == "fixed-admin-uuid-123"
    assert res2["admin"]["id"] == "fixed-admin-uuid-123"
    assert pg_db.rows["fixed-admin-uuid-123"]["password_hash"] == custom_admin_hash
    assert pg_db.rows["fixed-admin-uuid-123"]["is_active"] is False
    assert pg_db.rows["fixed-admin-uuid-123"]["failed_attempts"] == 3
    assert "custom-user-999" in pg_db.rows
    assert pg_db.rows["custom-user-999"]["password_hash"] == custom_user_hash
    assert "viewer" in res1 and "analyst" in res1
    assert res1["viewer"]["id"] == res2["viewer"]["id"]


def test_pg_seeding_reports_role_and_judge_identity_conflicts_safely(monkeypatch):
    """Conflicting roles or judge username hijack fails safely without overwriting any user."""
    existing_hash = auth_mod.hash_password("RealOfficerPass2026!")
    pg_db = _FakePgAppUsersDB([
        {
            "id": "real-admin-clash",
            "username": "admin",
            "password_hash": existing_hash,
            "role": "viewer",  # conflicts with admin role expected by seed!
            "agency": None,
            "district": None,
            "is_active": True,
            "failed_attempts": 0,
            "locked_until": None,
        },
        {
            "id": "real-user-007",
            "username": "occupied_username",
            "password_hash": existing_hash,
            "role": "police",
            "agency": "police",
            "district": "D1",
            "is_active": True,
            "failed_attempts": 0,
            "locked_until": None,
        },
    ])
    _patch_pg(monkeypatch, pg_db)

    with pytest.raises(RuntimeError, match="Seed conflict"):
        seed_mod.init_demo_users(only_if_missing=True, print_output=False)

    # Judge username colliding with custom user must abort safely without touching custom user
    monkeypatch.setenv("JUDGE_VIEWER_USERNAME", "occupied_username")
    monkeypatch.setenv("JUDGE_VIEWER_PASSWORD", "JudgePass2026!")
    with pytest.raises(RuntimeError, match="Judge seed conflict"):
        seed_mod.seed_judge_users()

    assert pg_db.rows["real-user-007"]["role"] == "police"
    assert pg_db.rows["real-user-007"]["password_hash"] == existing_hash


def test_pg_judge_cleanup_deactivates_only_judge_accounts_never_custom_users(monkeypatch):
    """Removing judge env vars disables only judge_viewer/judge_analyst without affecting other users."""
    custom_hash = auth_mod.hash_password("CustomKeepPass2026!")
    pg_db = _FakePgAppUsersDB([
        {
            "id": "custom-1",
            "username": "custom_analyst",
            "password_hash": custom_hash,
            "role": "analyst",
            "agency": None,
            "district": None,
            "is_active": True,
            "failed_attempts": 0,
            "locked_until": None,
        }
    ])
    _patch_pg(monkeypatch, pg_db)

    monkeypatch.setenv("JUDGE_VIEWER_USERNAME", "ephemeral_judge_v")
    monkeypatch.setenv("JUDGE_VIEWER_PASSWORD", "JudgeViewPass2026!")
    monkeypatch.setenv("JUDGE_ANALYST_USERNAME", "ephemeral_judge_a")
    monkeypatch.setenv("JUDGE_ANALYST_PASSWORD", "JudgeAnalPass2026!")
    seed_mod.seed_judge_users()
    assert pg_db.rows["judge_viewer"]["is_active"] is True
    assert pg_db.rows["judge_analyst"]["is_active"] is True

    monkeypatch.delenv("JUDGE_VIEWER_USERNAME", raising=False)
    monkeypatch.delenv("JUDGE_VIEWER_PASSWORD", raising=False)
    monkeypatch.delenv("JUDGE_ANALYST_USERNAME", raising=False)
    monkeypatch.delenv("JUDGE_ANALYST_PASSWORD", raising=False)
    seed_mod.seed_judge_users()

    assert pg_db.rows["judge_viewer"]["is_active"] is False
    assert pg_db.rows["judge_analyst"]["is_active"] is False
    assert pg_db.rows["custom-1"]["is_active"] is True
    assert "custom-1" in pg_db.rows


def test_lifespan_pg_failure_stops_startup_and_never_runs_duckdb_importer(monkeypatch):
    """Startup in PG mode fails closed on PG error and never invokes DuckDB or the importer."""
    app = api_mod.create_app()
    monkeypatch.setattr("src.api.is_postgres_enabled", lambda: True)
    monkeypatch.setattr("src.database.is_postgres_enabled", lambda: True)
    monkeypatch.setattr("src.repository.is_postgres_enabled", lambda: True)
    monkeypatch.setattr("src.api.DATA_STORE._reconcile_with_persistent_storage", lambda: None)
    monkeypatch.setattr("src.api.ensure_sample_benchmark_initialized", lambda: {})
    monkeypatch.setattr("src.api.DATA_STORE.budget_tracker.ensure_initialized", lambda **kw: None)

    import_spy = MagicMock(side_effect=AssertionError("Importer must never run on startup"))
    monkeypatch.setattr("src.user_migration.migrate_duckdb_users_to_postgres", import_spy)

    # First check happy PG startup -> zero DuckDB calls, zero importer calls
    pg_db = _FakePgAppUsersDB([
        {
            "id": "admin-ok",
            "username": "admin",
            "password_hash": auth_mod.hash_password("ProdAdminPass2026!"),
            "role": "admin",
            "agency": None,
            "district": None,
            "is_active": True,
            "failed_attempts": 0,
            "locked_until": None,
        }
    ])
    _patch_pg(monkeypatch, pg_db)

    async def _run_lifespan():
        async with api_mod.lifespan(app):
            return True

    with patch("src.auth.get_db", side_effect=AssertionError("DuckDB must not run on PG startup")):
        assert asyncio.run(_run_lifespan()) is True
    assert import_spy.call_count == 0

    # Now simulate PG outage on schema probe -> must abort startup cleanly
    monkeypatch.setattr(
        "src.repository.get_db_cursor",
        MagicMock(side_effect=RuntimeError("Simulated PG outage")),
    )
    with pytest.raises(RuntimeError, match="Database schema initialization failed on startup"):
        asyncio.run(_run_lifespan())


# ==============================================================================
# 3. Conflict-safe DuckDB-to-PostgreSQL importer tests
# ==============================================================================


def test_importer_dry_run_requires_no_writes_and_import_requires_explicit_opt_in(tmp_path, monkeypatch):
    """Verifies dry_run=True performs 0 writes and dry_run=False without confirm_import=True is rejected."""
    db_file = str(tmp_path / "legacy_users.duckdb")
    h1 = auth_mod.hash_password("LegacyOfficer1!2026")
    _create_synthetic_duckdb(db_file, [
        {"id": "duck-u1", "username": "legacy_one", "password_hash": h1, "role": "police", "agency": "police", "district": "D1", "is_active": True},
    ])
    pg_db = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db)

    # Explicit opt-in required
    with pytest.raises(ValueError, match="Explicit opt-in"):
        mig_mod.migrate_duckdb_users_to_postgres(db_file, dry_run=False)
    assert pg_db.write_sql_count == 0
    assert pg_db.rows == {}

    # Dry-run writes nothing
    dry = mig_mod.migrate_duckdb_users_to_postgres(db_file, dry_run=True)
    assert dry["mode"] == "dry_run"
    assert dry["status"] == "dry_run_ok"
    assert dry["ready_count"] == 1
    assert dry["imported_count"] == 0
    assert dry["has_conflicts"] is False
    assert pg_db.write_sql_count == 0
    assert pg_db.rows == {}
    assert h1 not in json.dumps(dry)
    assert "$argon2" not in json.dumps(dry)


def test_importer_preserves_ids_and_hashes_verbatim_is_idempotent_and_never_discloses_hashes(
    tmp_path, monkeypatch, capsys, caplog
):
    """Explicit import preserves exact IDs and Argon2id hashes, skips existing on re-run, and leaks 0 hashes."""
    db_file = str(tmp_path / "legacy_import.duckdb")
    h1 = auth_mod.hash_password("LegacyPassOne2026!")
    h2 = auth_mod.hash_password("LegacyPassTwo2026!")
    _create_synthetic_duckdb(db_file, [
        {"id": "exact-id-01", "username": "alpha_legacy", "password_hash": h1, "role": "police", "agency": "police", "district": "D1", "is_active": True},
        {"id": "exact-id-02", "username": "beta_legacy", "password_hash": h2, "role": "viewer", "agency": None, "district": None, "is_active": False},
    ])
    pg_db = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db)

    with caplog.at_level(logging.DEBUG):
        res1 = mig_mod.migrate_duckdb_users_to_postgres(db_file, dry_run=False, confirm_import=True)

    assert res1["mode"] == "import"
    assert res1["status"] == "imported"
    assert res1["imported_count"] == 2
    assert set(pg_db.rows.keys()) == {"exact-id-01", "exact-id-02"}
    assert pg_db.rows["exact-id-01"]["password_hash"] == h1
    assert pg_db.rows["exact-id-02"]["password_hash"] == h2
    assert pg_db.rows["exact-id-02"]["is_active"] is False

    # Re-run is completely idempotent (skips already_imported, 0 new inserts)
    writes_before = pg_db.write_sql_count
    res2 = mig_mod.migrate_duckdb_users_to_postgres(db_file, dry_run=False, confirm_import=True)
    assert res2["status"] == "up_to_date"
    assert res2["imported_count"] == 0
    assert res2["already_imported_count"] == 2
    assert pg_db.write_sql_count == writes_before

    # Verify CLI dry-run and non-disclosure of password hashes
    exit_code = mig_mod.main(["--duckdb-path", db_file])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert h1 not in out and h2 not in out and "$argon2" not in out and "password_hash" not in out
    assert h1 not in json.dumps(res1) and h2 not in json.dumps(res1) and "$argon2" not in json.dumps(res1)
    for rec in caplog.records:
        assert h1 not in rec.message and h2 not in rec.message and "$argon2" not in rec.message


@pytest.mark.parametrize(
    "conflict_kind",
    ["id_collision", "username_collision", "metadata_conflict"],
)
def test_importer_refuses_on_id_username_or_metadata_conflicts(tmp_path, monkeypatch, conflict_kind):
    """Any unresolved conflict aborts the import transaction before attempting any insert."""
    db_file = str(tmp_path / f"conflict_{conflict_kind}.duckdb")
    h1 = auth_mod.hash_password("ConflictPass1!2026")
    h2 = auth_mod.hash_password("CleanPass2!2026")

    if conflict_kind == "id_collision":
        src_first = {"id": "same-id", "username": "new_name", "password_hash": h1, "role": "viewer"}
        pg_seed = {"id": "same-id", "username": "existing_name", "password_hash": h1, "role": "viewer", "agency": None, "district": None, "is_active": True}
    elif conflict_kind == "username_collision":
        src_first = {"id": "new-id", "username": "SAME_NAME", "password_hash": h1, "role": "viewer"}
        pg_seed = {"id": "other-id", "username": "same_name", "password_hash": h1, "role": "viewer", "agency": None, "district": None, "is_active": True}
    else:
        src_first = {"id": "meta-id", "username": "meta_user", "password_hash": h1, "role": "viewer", "agency": "Agency B"}
        pg_seed = {"id": "meta-id", "username": "meta_user", "password_hash": h1, "role": "viewer", "agency": "Agency A", "district": None, "is_active": True}

    _create_synthetic_duckdb(db_file, [
        src_first,
        {"id": "clean-second", "username": "clean_second", "password_hash": h2, "role": "analyst"},
    ])
    pg_db = _FakePgAppUsersDB([pg_seed])
    _patch_pg(monkeypatch, pg_db)

    with pytest.raises(mig_mod.UserImportConflictError) as exc_info:
        mig_mod.migrate_duckdb_users_to_postgres(db_file, dry_run=False, confirm_import=True)

    assert exc_info.value.report["has_conflicts"] is True
    assert "clean-second" not in pg_db.rows  # No partial insert allowed!
    assert pg_db.write_sql_count == 0
    assert "$argon2" not in json.dumps(exc_info.value.report)


def test_importer_rolls_back_on_failure_and_blocks_concurrent_lock(tmp_path, monkeypatch):
    """Tests full transaction rollback on mid-batch INSERT error and concurrent advisory-lock protection."""
    db_file = str(tmp_path / "tx_test.duckdb")
    h1 = auth_mod.hash_password("TxPassOne2026!")
    h2 = auth_mod.hash_password("TxPassTwo2026!")
    _create_synthetic_duckdb(db_file, [
        {"id": "tx-1", "username": "tx_one", "password_hash": h1, "role": "viewer"},
        {"id": "tx-2", "username": "tx_two", "password_hash": h2, "role": "analyst"},
    ])

    # 1. Fail on 2nd INSERT -> tx-1 MUST be rolled back completely
    pg_db_fail = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db_fail, fail_on_insert_index=2)
    with pytest.raises(RuntimeError, match="Simulated mid-transaction INSERT failure"):
        mig_mod.migrate_duckdb_users_to_postgres(db_file, dry_run=False, confirm_import=True)
    assert pg_db_fail.rows == {}
    assert pg_db_fail.rollbacks == 1

    # 2. Busy advisory lock -> ConcurrentUserImportError before any insert
    pg_db_busy = _FakePgAppUsersDB(lock_busy=True)
    _patch_pg(monkeypatch, pg_db_busy)
    with pytest.raises(mig_mod.ConcurrentUserImportError, match="already in progress"):
        mig_mod.migrate_duckdb_users_to_postgres(db_file, dry_run=False, confirm_import=True)
    assert pg_db_busy.advisory_locks_attempted == 1
    assert pg_db_busy.write_sql_count == 0


# ==============================================================================
# 4. JWT deactivation enforcement across both auth & api dependencies
# ==============================================================================


def test_jwt_enforcement_active_deactivated_missing_pg_down_api_key_and_public_routes(monkeypatch):
    """
    Verifies live account checks across both get_current_authenticated_user (/api/v1/auth/me)
    and get_current_user (/api/v1/privacy/budget, /api/v1/datasets):
    - Active PG user -> 200
    - Deactivated PG user -> 403
    - Missing PG user -> 401
    - PG outage -> 503 fail-closed
    - API-key read-only & public health / login unaffected
    """
    pg_db = _FakePgAppUsersDB([
        {
            "id": "jwt-user-active",
            "username": "active_officer",
            "password_hash": auth_mod.hash_password("OfficerJwtSecret2026!"),
            "role": "analyst",
            "agency": "police",
            "district": "D3_Rudrapur",
            "is_active": True,
            "failed_attempts": 0,
            "locked_until": None,
        },
        {
            "id": "jwt-user-deactivated",
            "username": "inactive_officer",
            "password_hash": auth_mod.hash_password("InactiveJwtSecret2026!"),
            "role": "analyst",
            "agency": "police",
            "district": "D3_Rudrapur",
            "is_active": False,
            "failed_attempts": 0,
            "locked_until": None,
        },
    ])
    _patch_pg(monkeypatch, pg_db)
    monkeypatch.setenv("API_KEY_VIEWER", "pg-cutover-viewer-key")
    monkeypatch.setattr("src.api.DATA_STORE._reconcile_with_persistent_storage", lambda: None)
    monkeypatch.setattr("src.api.ensure_sample_benchmark_initialized", lambda: {})
    monkeypatch.setattr("src.api.DATA_STORE.budget_tracker.ensure_initialized", lambda **kw: None)

    client = TestClient(api_mod.create_app())

    active_tok = auth_mod.create_access_token("jwt-user-active", "active_officer", "analyst")
    inactive_tok = auth_mod.create_access_token("jwt-user-deactivated", "inactive_officer", "analyst")
    missing_tok = auth_mod.create_access_token("jwt-user-missing", "ghost", "admin")

    # Active JWT works on both get_current_authenticated_user (/auth/me) and get_current_user (/privacy/budget)
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {active_tok}"}).status_code == 200
    assert client.get("/api/v1/privacy/budget", headers={"Authorization": f"Bearer {active_tok}"}).status_code == 200

    # Deactivate account AFTER token issuance -> immediately rejected with 403 everywhere
    pg_db.rows["jwt-user-active"]["is_active"] = False
    me_deact = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {active_tok}"})
    api_deact = client.get("/api/v1/privacy/budget", headers={"Authorization": f"Bearer {active_tok}"})
    assert me_deact.status_code == 403
    assert api_deact.status_code == 403

    # Pre-deactivated account -> 403
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {inactive_tok}"}).status_code == 403
    assert client.get("/api/v1/privacy/budget", headers={"Authorization": f"Bearer {inactive_tok}"}).status_code == 403

    # Missing account in PG -> 401
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {missing_tok}"}).status_code == 401
    assert client.get("/api/v1/privacy/budget", headers={"Authorization": f"Bearer {missing_tok}"}).status_code == 401

    # API-key read-only compatibility unchanged cleanly
    assert client.get("/api/v1/districts", headers={"X-API-Key": "pg-cutover-viewer-key"}).status_code == 200
    assert client.get("/api/v1/funnel", headers={"X-API-Key": "pg-cutover-viewer-key"}).status_code == 200

    # Public health and login routes do not call JWT account validation
    assert client.get("/health").status_code == 200
    assert client.get("/api/v1/health").status_code == 200
    pg_db.rows["jwt-user-active"]["is_active"] = True
    login_res = client.post(
        "/api/v1/auth/login",
        json={"username": "active_officer", "password": "OfficerJwtSecret2026!"},
    )
    assert login_res.status_code == 200

    # PostgreSQL unavailable fails closed (503) for JWT lookups even with previously valid token
    monkeypatch.setattr(
        "src.repository.get_db_cursor",
        MagicMock(side_effect=RuntimeError("Database connection lost")),
    )
    me_down = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {active_tok}"})
    api_down = client.get("/api/v1/privacy/budget", headers={"Authorization": f"Bearer {active_tok}"})
    assert me_down.status_code == 503
    assert api_down.status_code == 503


def test_production_and_staging_never_allow_synthetic_jwt_fallback(monkeypatch):
    """Even with PG disabled in production/staging, unbacked synthetic JWTs fail closed (never accepted)."""
    monkeypatch.setattr("src.database.is_postgres_enabled", lambda: False)
    synthetic_tok = auth_mod.create_access_token("synthetic-id", "synthetic_user", "admin")

    for env_val in ("production", "staging"):
        monkeypatch.setenv("CASELENS_ENV", env_val)
        with pytest.raises(HTTPException) as exc_info:
            auth_mod.authenticate_jwt_token(synthetic_tok)
        assert exc_info.value.status_code in (401, 503)


# ==============================================================================
# 5. Importer Lockout State Preservation (Phase 2.2C.4B)
# ==============================================================================


def test_importer_preserves_active_expired_partial_normal_and_inactive_lockout_states(
    tmp_path, monkeypatch
):
    """
    Verifies end-to-end DuckDB -> PG lockout preservation without resetting active locks
    or extending expired locks, and verifies idempotent re-import after post-import PG logins:
    1. Active lockout (failed_attempts=5, locked_until=now+10m) stays blocked (403) even with valid password.
    2. Expired lockout (failed_attempts=5, locked_until=now-10m) stays expired (not extended): wrong password
       returns 401 and resets failed_attempts=1, locked_until=None; right password succeeds & resets.
    3. Partial failed attempts without lock (failed_attempts=4, locked_until=None) triggers lockout on 1st failure.
    4. Normal active and inactive accounts preserve is_active and (0, None), and re-import skips all idempotently.
    """
    db_file = str(tmp_path / "lockout_preserve.duckdb")
    now_utc = datetime.now(timezone.utc)
    active_lock_until = (now_utc + timedelta(minutes=10)).replace(microsecond=0)
    expired_lock_until = (now_utc - timedelta(minutes=10)).replace(microsecond=0)

    pw_active_locked = "ActiveLockPass2026!"
    pw_expired_locked = "ExpiredLockPass2026!"
    pw_partial = "PartialFailPass2026!"
    pw_normal = "NormalUserPass2026!"
    pw_inactive = "InactiveUserPass2026!"

    _create_synthetic_duckdb(db_file, [
        {
            "id": "lock-active-1",
            "username": "active_locked_u",
            "password_hash": auth_mod.hash_password(pw_active_locked),
            "role": "police",
            "agency": "police",
            "district": "D1",
            "is_active": True,
            "failed_attempts": 5,
            "locked_until": active_lock_until.replace(tzinfo=None),  # DuckDB TIMESTAMP is naive UTC
        },
        {
            "id": "lock-expired-1",
            "username": "expired_locked_u",
            "password_hash": auth_mod.hash_password(pw_expired_locked),
            "role": "police",
            "agency": "police",
            "district": "D2",
            "is_active": True,
            "failed_attempts": 5,
            "locked_until": expired_lock_until.replace(tzinfo=None),
        },
        {
            "id": "lock-partial-1",
            "username": "partial_fail_u",
            "password_hash": auth_mod.hash_password(pw_partial),
            "role": "analyst",
            "is_active": True,
            "failed_attempts": 4,
            "locked_until": None,
        },
        {
            "id": "lock-normal-1",
            "username": "normal_ok_u",
            "password_hash": auth_mod.hash_password(pw_normal),
            "role": "viewer",
            "is_active": True,
            "failed_attempts": 0,
            "locked_until": None,
        },
        {
            "id": "lock-inactive-1",
            "username": "inactive_lock_u",
            "password_hash": auth_mod.hash_password(pw_inactive),
            "role": "viewer",
            "is_active": False,
            "failed_attempts": 2,
            "locked_until": None,
        },
    ])

    pg_db = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db)

    dry = mig_mod.migrate_duckdb_users_to_postgres(db_file, dry_run=True)
    assert dry["ready_count"] == 5 and dry["has_conflicts"] is False

    imp = mig_mod.migrate_duckdb_users_to_postgres(db_file, dry_run=False, confirm_import=True)
    assert imp["imported_count"] == 5

    # Exact state preserved in PG
    assert pg_db.rows["lock-active-1"]["failed_attempts"] == 5
    assert pg_db.rows["lock-active-1"]["locked_until"] == active_lock_until
    assert pg_db.rows["lock-expired-1"]["failed_attempts"] == 5
    assert pg_db.rows["lock-expired-1"]["locked_until"] == expired_lock_until
    assert pg_db.rows["lock-partial-1"]["failed_attempts"] == 4
    assert pg_db.rows["lock-partial-1"]["locked_until"] is None
    assert pg_db.rows["lock-normal-1"]["failed_attempts"] == 0
    assert pg_db.rows["lock-normal-1"]["locked_until"] is None
    assert pg_db.rows["lock-inactive-1"]["is_active"] is False
    assert pg_db.rows["lock-inactive-1"]["failed_attempts"] == 2

    # 1. Active lockout MUST block even valid password with 403
    with pytest.raises(HTTPException) as exc_active:
        auth_mod.authenticate_user("active_locked_u", pw_active_locked)
    assert exc_active.value.status_code == 403
    assert "locked" in exc_active.value.detail.lower()

    # 2. Expired lockout must NOT extend lock: wrong password -> 401 & resets count to 1
    with pytest.raises(HTTPException) as exc_exp_bad:
        auth_mod.authenticate_user("expired_locked_u", "WrongGuess2026!")
    assert exc_exp_bad.value.status_code == 401
    assert pg_db.rows["lock-expired-1"]["failed_attempts"] == 1
    assert pg_db.rows["lock-expired-1"]["locked_until"] is None
    # Valid password succeeds & clears attempts
    ok_exp = auth_mod.authenticate_user("expired_locked_u", pw_expired_locked)
    assert ok_exp["id"] == "lock-expired-1"
    assert pg_db.rows["lock-expired-1"]["failed_attempts"] == 0

    # 3. Partial failed_attempts=4 -> 1 more bad attempt reaches 5 and locks (403)
    with pytest.raises(HTTPException) as exc_partial_5:
        auth_mod.authenticate_user("partial_fail_u", "WrongGuess2026!")
    assert exc_partial_5.value.status_code == 403
    assert pg_db.rows["lock-partial-1"]["failed_attempts"] == 5
    assert pg_db.rows["lock-partial-1"]["locked_until"] is not None

    # 4. Normal user succeeds, inactive user stays blocked (403)
    assert auth_mod.authenticate_user("normal_ok_u", pw_normal)["id"] == "lock-normal-1"
    with pytest.raises(HTTPException) as exc_inact:
        auth_mod.authenticate_user("inactive_lock_u", pw_inactive)
    assert exc_inact.value.status_code == 403
    assert "deactivated" in exc_inact.value.detail.lower()

    # 5. Re-running importer AFTER PG lockout states changed skips all 5 idempotently (no metadata conflict!)
    writes_before = pg_db.write_sql_count
    re_imp = mig_mod.migrate_duckdb_users_to_postgres(db_file, dry_run=False, confirm_import=True)
    assert re_imp["status"] == "up_to_date"
    assert re_imp["imported_count"] == 0
    assert re_imp["already_imported_count"] == 5
    assert re_imp["conflict_count"] == 0
    assert pg_db.write_sql_count == writes_before


@pytest.mark.parametrize(
    "bad_row",
    [
        {"failed_attempts": -2, "locked_until": None},
        {"failed_attempts": None, "locked_until": None},
        {"failed_attempts": 1, "locked_until": "invalid-timestamp"},
    ],
)
def test_importer_rejects_invalid_lockout_fields_before_any_pg_write(tmp_path, monkeypatch, bad_row):
    """Invalid failed_attempts or locked_until in ANY DuckDB row fails before opening PG inserts."""
    db_file = str(tmp_path / "invalid_lockout.duckdb")
    conn = duckdb.connect(database=db_file)
    conn.execute(
        """
        CREATE TABLE users (
            id VARCHAR PRIMARY KEY,
            username VARCHAR UNIQUE NOT NULL,
            password_hash VARCHAR NOT NULL,
            role VARCHAR NOT NULL,
            agency VARCHAR,
            district VARCHAR,
            is_active BOOLEAN NOT NULL DEFAULT TRUE,
            failed_attempts INTEGER,
            locked_until VARCHAR
        );
        """
    )
    h1 = auth_mod.hash_password("ValidRowPass2026!")
    conn.execute(
        "INSERT INTO users VALUES ('u-ok', 'ok_user', ?, 'viewer', NULL, NULL, TRUE, 0, NULL)",
        [h1],
    )
    conn.execute(
        "INSERT INTO users VALUES ('u-bad', 'bad_user', ?, 'viewer', NULL, NULL, TRUE, ?, ?)",
        [h1, bad_row["failed_attempts"], bad_row["locked_until"]],
    )
    conn.close()

    pg_db = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db)

    with pytest.raises(ValueError):
        mig_mod.migrate_duckdb_users_to_postgres(db_file, dry_run=False, confirm_import=True)

    assert pg_db.write_sql_count == 0
    assert pg_db.rows == {}




# ==============================================================================
# 6. PostgreSQL Startup Race Tests for init_demo_users() (Phase 2.2C.4E Part 1)
# ==============================================================================


def test_init_demo_users_concurrent_duplicate_accepted_preserves_state(monkeypatch):
    """
    Simulates Worker B losing the first-boot race inside init_demo_users():
    - Pre-check returns None; concurrent Worker A inserts matching account before create_user().
    - create_user() hits 23505 (ValueError); Worker B re-queries, accepts Worker A's ID with
      [REDACTED], and never overwrites password_hash, role, is_active, failed_attempts, or locked_until.
    """
    winner_hash = auth_mod.hash_password("WinnerProdAdmin2026!")
    winner_lock = datetime.now(timezone.utc) + timedelta(minutes=10)
    pg_db = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db)
    monkeypatch.setenv("ADMIN_PASSWORD", "BootstrapAdmin2026!")
    monkeypatch.setenv("VIEWER_PASSWORD", "BootstrapViewer2026!")
    monkeypatch.setenv("ANALYST_PASSWORD", "BootstrapAnalyst2026!")

    orig_create = AuthUserRepository.create_user

    def racing_create_user(user_id, username, password_hash, role, agency=None, district=None, is_active=True, **kw):
        # Worker A commits right before Worker B executes INSERT on "admin"
        if username == "admin" and "winner-admin-id" not in pg_db.rows:
            pg_db.rows["winner-admin-id"] = {
                "id": "winner-admin-id",
                "username": "admin",
                "password_hash": winner_hash,
                "role": "admin",
                "agency": None,
                "district": None,
                "is_active": False,
                "failed_attempts": 3,
                "locked_until": winner_lock,
                "created_at": datetime.now(timezone.utc),
                "updated_at": datetime.now(timezone.utc),
            }
        return orig_create(user_id, username, password_hash, role, agency=agency, district=district, is_active=is_active, **kw)

    with patch.object(AuthUserRepository, "create_user", side_effect=racing_create_user):
        creds = seed_mod.init_demo_users(only_if_missing=True, print_output=False)

    assert creds["admin"]["id"] == "winner-admin-id"
    assert creds["admin"]["password"] == "[REDACTED]"
    assert creds["admin"]["role"] == "admin"
    assert pg_db.rows["winner-admin-id"]["password_hash"] == winner_hash
    assert pg_db.rows["winner-admin-id"]["role"] == "admin"
    assert pg_db.rows["winner-admin-id"]["is_active"] is False
    assert pg_db.rows["winner-admin-id"]["failed_attempts"] == 3
    assert pg_db.rows["winner-admin-id"]["locked_until"] == winner_lock


def test_init_demo_users_concurrent_wrong_role_duplicate_rejected(monkeypatch):
    """init_demo_users() rejects a concurrent duplicate whose persisted role mismatches expected role."""
    pg_db = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db)
    monkeypatch.setenv("ADMIN_PASSWORD", "BootstrapAdmin2026!")
    monkeypatch.setenv("VIEWER_PASSWORD", "BootstrapViewer2026!")
    monkeypatch.setenv("ANALYST_PASSWORD", "BootstrapAnalyst2026!")

    orig_create = AuthUserRepository.create_user

    def racing_wrong_role(user_id, username, password_hash, role, agency=None, district=None, is_active=True, **kw):
        if username == "admin" and "wrong-role-admin" not in pg_db.rows:
            pg_db.rows["wrong-role-admin"] = {
                "id": "wrong-role-admin",
                "username": "admin",
                "password_hash": auth_mod.hash_password("OtherUserPass2026!"),
                "role": "viewer",  # Role mismatch!
                "agency": None,
                "district": None,
                "is_active": True,
                "failed_attempts": 0,
                "locked_until": None,
                "created_at": datetime.now(timezone.utc),
                "updated_at": datetime.now(timezone.utc),
            }
        return orig_create(user_id, username, password_hash, role, agency=agency, district=district, is_active=is_active, **kw)

    with patch.object(AuthUserRepository, "create_user", side_effect=racing_wrong_role):
        with pytest.raises(RuntimeError, match="Seed conflict while provisioning 'admin'"):
            seed_mod.init_demo_users(only_if_missing=True, print_output=False)


def test_init_demo_users_missing_account_after_duplicate_error_rejected(monkeypatch):
    """If duplicate error occurs (e.g. ID collision) and re-query returns None, raise seed conflict."""
    pg_db = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db)
    monkeypatch.setenv("ADMIN_PASSWORD", "BootstrapAdmin2026!")
    monkeypatch.setenv("VIEWER_PASSWORD", "BootstrapViewer2026!")
    monkeypatch.setenv("ANALYST_PASSWORD", "BootstrapAnalyst2026!")

    dup_err = ValueError("Duplicate user ID or username for 'viewer': simulated PK collision")
    with patch.object(AuthUserRepository, "create_user", side_effect=dup_err):
        with pytest.raises(RuntimeError, match="Seed conflict while provisioning 'viewer'"):
            seed_mod.init_demo_users(only_if_missing=True, print_output=False)


def test_init_demo_users_non_duplicate_value_error_not_suppressed(monkeypatch):
    """Validation ValueErrors (not duplicate-key errors) propagate without re-query recovery."""
    pg_db = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db)
    monkeypatch.setenv("ADMIN_PASSWORD", "BootstrapAdmin2026!")
    monkeypatch.setenv("VIEWER_PASSWORD", "BootstrapViewer2026!")
    monkeypatch.setenv("ANALYST_PASSWORD", "BootstrapAnalyst2026!")

    validation_err = ValueError("Invalid role 'corrupt'")
    with patch.object(AuthUserRepository, "create_user", side_effect=validation_err):
        with pytest.raises(ValueError, match="Invalid role"):
            seed_mod.init_demo_users(only_if_missing=True, print_output=False)



# ==============================================================================
# 7. PostgreSQL Startup Race Tests for seed_demo_users() (Phase 2.2C.4E Part 2)
# ==============================================================================


def test_seed_demo_users_concurrent_duplicate_accepted_preserves_state_and_redacts_password(monkeypatch):
    """
    Simulates concurrent seed_demo_users() race on police_demo:
    - Re-queries PostgreSQL, validates username/role/agency/district, accepts existing ID with [REDACTED],
      never returns losing worker's random password, and never overwrites persisted state.
    """
    winner_hash = auth_mod.hash_password("WinnerPoliceDemo2026!")
    winner_lock = datetime.now(timezone.utc) + timedelta(minutes=10)
    pg_db = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db)

    orig_create = AuthUserRepository.create_user

    def racing_demo(user_id, username, password_hash, role, agency=None, district=None, is_active=True, **kw):
        if username == "police_demo" and "winner-police-demo" not in pg_db.rows:
            pg_db.rows["winner-police-demo"] = {
                "id": "winner-police-demo",
                "username": "police_demo",
                "password_hash": winner_hash,
                "role": "police",
                "agency": "police",
                "district": "D3_Rudrapur",
                "is_active": False,
                "failed_attempts": 2,
                "locked_until": winner_lock,
                "created_at": datetime.now(timezone.utc),
                "updated_at": datetime.now(timezone.utc),
            }
        return orig_create(user_id, username, password_hash, role, agency=agency, district=district, is_active=is_active, **kw)

    with patch.object(AuthUserRepository, "create_user", side_effect=racing_demo):
        creds = seed_mod.seed_demo_users(print_output=False)

    assert creds["police_demo"]["id"] == "winner-police-demo"
    assert creds["police_demo"]["password"] == "[REDACTED]"
    assert creds["police_demo"]["role"] == "police"
    assert creds["police_demo"]["agency"] == "police"
    assert creds["police_demo"]["district"] == "D3_Rudrapur"
    assert pg_db.rows["winner-police-demo"]["password_hash"] == winner_hash
    assert pg_db.rows["winner-police-demo"]["is_active"] is False
    assert pg_db.rows["winner-police-demo"]["failed_attempts"] == 2
    assert pg_db.rows["winner-police-demo"]["locked_until"] == winner_lock


@pytest.mark.parametrize("mismatch_field", ["role", "agency", "district"])
def test_seed_demo_users_concurrent_mismatch_rejected(monkeypatch, mismatch_field):
    """seed_demo_users() rejects concurrent duplicates with mismatched role, agency, or district."""
    pg_db = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db)

    orig_create = AuthUserRepository.create_user

    def racing_mismatch(user_id, username, password_hash, role, agency=None, district=None, is_active=True, **kw):
        if username == "police_demo" and "mismatch-police" not in pg_db.rows:
            pg_db.rows["mismatch-police"] = {
                "id": "mismatch-police",
                "username": "police_demo",
                "password_hash": auth_mod.hash_password("OtherPass2026!"),
                "role": "viewer" if mismatch_field == "role" else "police",
                "agency": "wrong_agency" if mismatch_field == "agency" else "police",
                "district": "WrongDistrict" if mismatch_field == "district" else "D3_Rudrapur",
                "is_active": True,
                "failed_attempts": 0,
                "locked_until": None,
                "created_at": datetime.now(timezone.utc),
                "updated_at": datetime.now(timezone.utc),
            }
        return orig_create(user_id, username, password_hash, role, agency=agency, district=district, is_active=is_active, **kw)

    with patch.object(AuthUserRepository, "create_user", side_effect=racing_mismatch):
        with pytest.raises(RuntimeError, match="Seed conflict while provisioning 'police_demo'"):
            seed_mod.seed_demo_users(print_output=False)


def test_seed_demo_users_missing_account_after_duplicate_error_rejected(monkeypatch):
    """If duplicate error occurs in seed_demo_users() and re-query returns None, raise seed conflict."""
    pg_db = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db)

    dup_err = ValueError("Duplicate user ID or username for 'admin_demo': simulated PK collision")
    with patch.object(AuthUserRepository, "create_user", side_effect=dup_err):
        with pytest.raises(RuntimeError, match="Seed conflict while provisioning 'admin_demo'"):
            seed_mod.seed_demo_users(print_output=False)


def test_seed_demo_users_non_duplicate_value_error_propagated(monkeypatch):
    """Non-duplicate ValueError in seed_demo_users() is propagated without recovery."""
    pg_db = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db)

    validation_err = ValueError("Invalid role 'corrupt'")
    with patch.object(AuthUserRepository, "create_user", side_effect=validation_err):
        with pytest.raises(ValueError, match="Invalid role"):
            seed_mod.seed_demo_users(print_output=False)



# ---------------------------------------------------------------------------
# 8. PostgreSQL Startup Race Tests for seed_judge_users()
# ---------------------------------------------------------------------------


def test_seed_judge_users_concurrent_duplicate_accepted_preserves_state(monkeypatch):
    """seed_judge_users() accepts a verified concurrent duplicate and preserves existing state."""
    pg_db = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db)
    monkeypatch.setattr(_FakePgUniqueError, "sqlstate", "23505", raising=False)

    monkeypatch.setenv("JUDGE_VIEWER_USERNAME", "judge_v_race")
    monkeypatch.setenv("JUDGE_VIEWER_PASSWORD", "WinnerPass2026!")
    monkeypatch.delenv("JUDGE_ANALYST_USERNAME", raising=False)
    monkeypatch.delenv("JUDGE_ANALYST_PASSWORD", raising=False)

    winner_hash = auth_mod.hash_password("WinnerExisting2026!")
    lock_ts = datetime.now(timezone.utc) + timedelta(minutes=15)
    orig_create = AuthUserRepository.create_user
    orig_get_by_id = AuthUserRepository.get_by_id
    orig_get_by_username = AuthUserRepository.get_by_username

    id_lookup_results = []
    name_lookup_results = []

    def tracking_get_by_id(user_id, include_password_hash=False):
        res = orig_get_by_id(user_id, include_password_hash=include_password_hash)
        id_lookup_results.append((user_id, res["id"] if res else None))
        return res

    def tracking_get_by_username(username, include_password_hash=False):
        res = orig_get_by_username(username, include_password_hash=include_password_hash)
        name_lookup_results.append((username, res["id"] if res else None))
        return res

    def racing_create(user_id, username, password_hash, role, agency=None, district=None, is_active=True, **kw):
        if user_id == "judge_viewer" and "judge_viewer" not in pg_db.rows:
            pg_db.rows["judge_viewer"] = {
                "id": "judge_viewer",
                "username": "judge_v_race",
                "password_hash": winner_hash,
                "role": "viewer",
                "agency": "judge",
                "district": None,
                "is_active": False,
                "failed_attempts": 2,
                "locked_until": lock_ts,
                "created_at": datetime.now(timezone.utc),
                "updated_at": datetime.now(timezone.utc),
            }
        return orig_create(user_id, username, password_hash, role, agency=agency, district=district, is_active=is_active, **kw)

    with (
        patch.object(AuthUserRepository, "create_user", side_effect=racing_create),
        patch.object(AuthUserRepository, "get_by_id", side_effect=tracking_get_by_id),
        patch.object(AuthUserRepository, "get_by_username", side_effect=tracking_get_by_username),
        patch.object(AuthUserRepository, "set_active_status") as mock_set_active,
    ):
        creds = seed_mod.seed_judge_users()

    assert "judge_v_race" in creds
    assert creds["judge_v_race"]["id"] == "judge_viewer"
    assert creds["judge_v_race"]["username"] == "judge_v_race"
    assert creds["judge_v_race"]["role"] == "viewer"
    assert creds["judge_v_race"]["password"] == "[REDACTED]"

    # Both pre-insert check (None) and post-race recovery ("judge_viewer") were called
    viewer_id_lookups = [rid for uid, rid in id_lookup_results if uid == "judge_viewer"]
    viewer_name_lookups = [rid for uname, rid in name_lookup_results if uname == "judge_v_race"]
    assert viewer_id_lookups == [None, "judge_viewer"]
    assert viewer_name_lookups == [None, "judge_viewer"]
    assert viewer_id_lookups[-1] == viewer_name_lookups[-1] == "judge_viewer"

    # Existing winning row state must never be overwritten
    mock_set_active.assert_not_called()
    row = pg_db.rows["judge_viewer"]
    assert row["password_hash"] == winner_hash
    assert row["is_active"] is False
    assert row["failed_attempts"] == 2
    assert row["locked_until"] == lock_ts
    assert row["agency"] == "judge"
    assert row["role"] == "viewer"


def test_seed_judge_users_missing_id_lookup_rejected(monkeypatch):
    """If get_by_id returns None after duplicate create_user error, seed_judge_users() raises RuntimeError."""
    pg_db = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db)

    monkeypatch.setenv("JUDGE_VIEWER_USERNAME", "judge_v_missing_id")
    monkeypatch.setenv("JUDGE_VIEWER_PASSWORD", "TestPass2026!")
    monkeypatch.delenv("JUDGE_ANALYST_USERNAME", raising=False)
    monkeypatch.delenv("JUDGE_ANALYST_PASSWORD", raising=False)

    valid_rec = {
        "id": "judge_viewer",
        "username": "judge_v_missing_id",
        "role": "viewer",
        "agency": "judge",
    }
    dup_err = ValueError("Duplicate user ID or username for 'judge_v_missing_id': simulated 23505")

    with (
        patch.object(AuthUserRepository, "get_by_id", side_effect=[None, None]),
        patch.object(AuthUserRepository, "get_by_username", side_effect=[None, valid_rec]),
        patch.object(AuthUserRepository, "create_user", side_effect=dup_err),
    ):
        with pytest.raises(RuntimeError, match="Judge seed conflict for 'judge_viewer'"):
            seed_mod.seed_judge_users()


def test_seed_judge_users_missing_username_lookup_rejected(monkeypatch):
    """If get_by_username returns None after duplicate create_user error, seed_judge_users() raises RuntimeError."""
    pg_db = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db)

    monkeypatch.setenv("JUDGE_VIEWER_USERNAME", "judge_v_missing_name")
    monkeypatch.setenv("JUDGE_VIEWER_PASSWORD", "TestPass2026!")
    monkeypatch.delenv("JUDGE_ANALYST_USERNAME", raising=False)
    monkeypatch.delenv("JUDGE_ANALYST_PASSWORD", raising=False)

    valid_rec = {
        "id": "judge_viewer",
        "username": "judge_v_missing_name",
        "role": "viewer",
        "agency": "judge",
    }
    dup_err = ValueError("Duplicate user ID or username for 'judge_v_missing_name': simulated 23505")

    with (
        patch.object(AuthUserRepository, "get_by_id", side_effect=[None, valid_rec]),
        patch.object(AuthUserRepository, "get_by_username", side_effect=[None, None]),
        patch.object(AuthUserRepository, "create_user", side_effect=dup_err),
    ):
        with pytest.raises(RuntimeError, match="Judge seed conflict for 'judge_viewer'"):
            seed_mod.seed_judge_users()


def test_seed_judge_users_different_ids_rejected(monkeypatch):
    """If get_by_id and get_by_username return different IDs after duplicate error, raise RuntimeError."""
    pg_db = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db)

    monkeypatch.setenv("JUDGE_VIEWER_USERNAME", "judge_v_split_id")
    monkeypatch.setenv("JUDGE_VIEWER_PASSWORD", "TestPass2026!")
    monkeypatch.delenv("JUDGE_ANALYST_USERNAME", raising=False)
    monkeypatch.delenv("JUDGE_ANALYST_PASSWORD", raising=False)

    rec_by_id = {
        "id": "judge_viewer",
        "username": "judge_v_split_id",
        "role": "viewer",
        "agency": "judge",
    }
    rec_by_name = {
        "id": "other-user-id",
        "username": "judge_v_split_id",
        "role": "viewer",
        "agency": "judge",
    }
    dup_err = ValueError("Duplicate user ID or username for 'judge_v_split_id': simulated 23505")

    with (
        patch.object(AuthUserRepository, "get_by_id", side_effect=[None, rec_by_id]),
        patch.object(AuthUserRepository, "get_by_username", side_effect=[None, rec_by_name]),
        patch.object(AuthUserRepository, "create_user", side_effect=dup_err),
    ):
        with pytest.raises(RuntimeError, match="Judge seed conflict for 'judge_viewer'"):
            seed_mod.seed_judge_users()


@pytest.mark.parametrize("bad_field", ["role", "agency", "username"])
def test_seed_judge_users_wrong_role_agency_or_username_rejected(monkeypatch, bad_field):
    """seed_judge_users() rejects concurrent duplicates with mismatched role, agency, or username."""
    pg_db = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db)
    monkeypatch.setattr(_FakePgUniqueError, "sqlstate", "23505", raising=False)

    monkeypatch.setenv("JUDGE_ANALYST_USERNAME", "judge_a_conflict")
    monkeypatch.setenv("JUDGE_ANALYST_PASSWORD", "TestPass2026!")
    monkeypatch.delenv("JUDGE_VIEWER_USERNAME", raising=False)
    monkeypatch.delenv("JUDGE_VIEWER_PASSWORD", raising=False)

    orig_create = AuthUserRepository.create_user

    def racing_mismatch(user_id, username, password_hash, role, agency=None, district=None, is_active=True, **kw):
        if user_id == "judge_analyst" and "judge_analyst" not in pg_db.rows:
            pg_db.rows["judge_analyst"] = {
                "id": "judge_analyst",
                "username": "other_username" if bad_field == "username" else "judge_a_conflict",
                "password_hash": auth_mod.hash_password("OtherPass2026!"),
                "role": "admin" if bad_field == "role" else "analyst",
                "agency": "police" if bad_field == "agency" else "judge",
                "district": None,
                "is_active": True,
                "failed_attempts": 0,
                "locked_until": None,
                "created_at": datetime.now(timezone.utc),
                "updated_at": datetime.now(timezone.utc),
            }
        return orig_create(user_id, username, password_hash, role, agency=agency, district=district, is_active=is_active, **kw)

    with patch.object(AuthUserRepository, "create_user", side_effect=racing_mismatch):
        with pytest.raises(RuntimeError, match="Judge seed conflict for 'judge_analyst'"):
            seed_mod.seed_judge_users()


def test_seed_judge_users_non_duplicate_value_error_propagated(monkeypatch):
    """Non-duplicate ValueError from create_user() in seed_judge_users() is propagated untouched."""
    pg_db = _FakePgAppUsersDB()
    _patch_pg(monkeypatch, pg_db)

    monkeypatch.setenv("JUDGE_VIEWER_USERNAME", "judge_v_valerr")
    monkeypatch.setenv("JUDGE_VIEWER_PASSWORD", "TestPass2026!")
    monkeypatch.delenv("JUDGE_ANALYST_USERNAME", raising=False)
    monkeypatch.delenv("JUDGE_ANALYST_PASSWORD", raising=False)

    validation_err = ValueError("Invalid role 'corrupt'")
    with patch.object(AuthUserRepository, "create_user", side_effect=validation_err):
        with pytest.raises(ValueError, match="Invalid role"):
            seed_mod.seed_judge_users()
