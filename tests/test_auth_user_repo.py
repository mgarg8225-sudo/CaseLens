"""
tests/test_auth_user_repo.py - Unit Tests for Phase 2.2C.1:
Migration 005 (public.app_users) and AuthUserRepository Foundation.
All PostgreSQL checks use mocks; no live database or .env reads occur.
"""

import os
import re
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from src.auth import ALL_VALID_ROLES
from src.repository import (
    APP_USER_VALID_ROLES,
    AuthUserRepository,
    _local_app_users,
    _local_store_lock,
)


@pytest.fixture(autouse=True)
def isolated_repo_env(monkeypatch):
    """Ensures explicit test mode and cleans in-memory _local_app_users around each test."""
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("ALLOW_IN_MEMORY_FALLBACK", "1")
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("CASELENS_ENV", raising=False)
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.delenv("RENDER_SERVICE_ID", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with _local_store_lock:
        _local_app_users.clear()
    yield
    with _local_store_lock:
        _local_app_users.clear()


SAMPLE_ARGON2_HASH = "$argon2id$v=19$m=65536,t=2,p=1$c29tZXNhbHQxMjM0NTY3OA$9vX1/n8O1yW1s4iG123456789012345678901234567"


# ==============================================================================
# 1. Local Fallback CRUD, Case-Insensitive Lookup, & Secret Protection
# ==============================================================================

def test_create_and_lookup_by_id_and_case_insensitive_username():
    created = AuthUserRepository.create_user(
        user_id="usr_hex_001",
        username="Analyst_One",
        password_hash=SAMPLE_ARGON2_HASH,
        role="ANALYST",
        agency="police",
        district="D3_Rudrapur",
    )

    assert created["id"] == "usr_hex_001"
    assert created["username"] == "Analyst_One"
    assert created["role"] == "analyst"
    assert created["is_active"] is True
    assert created["failed_attempts"] == 0
    assert created["locked_until"] is None
    assert "password_hash" not in created

    by_id = AuthUserRepository.get_by_id("usr_hex_001")
    assert by_id is not None
    assert by_id["username"] == "Analyst_One"
    assert "password_hash" not in by_id

    for variant in ("analyst_one", "ANALYST_ONE", "  Analyst_One  "):
        found = AuthUserRepository.get_by_username(variant)
        assert found is not None
        assert found["id"] == "usr_hex_001"
        assert "password_hash" not in found

    # Explicit internal password_hash access preserves Argon2id hash verbatim
    with_hash = AuthUserRepository.get_by_username("analyst_one", include_password_hash=True)
    assert with_hash is not None
    assert with_hash["password_hash"] == SAMPLE_ARGON2_HASH


def test_duplicate_id_and_case_insensitive_username_rejected():
    AuthUserRepository.create_user(
        user_id="usr_dup_1",
        username="CourtClerk",
        password_hash=SAMPLE_ARGON2_HASH,
        role="court",
    )

    with pytest.raises(ValueError, match="already exists"):
        AuthUserRepository.create_user(
            user_id="usr_dup_1",
            username="DifferentName",
            password_hash=SAMPLE_ARGON2_HASH,
            role="viewer",
        )

    with pytest.raises(ValueError, match="already exists"):
        AuthUserRepository.create_user(
            user_id="usr_dup_2",
            username="courtclerk",
            password_hash=SAMPLE_ARGON2_HASH,
            role="court",
        )

    with pytest.raises(ValueError, match="Invalid role"):
        AuthUserRepository.create_user(
            user_id="usr_bad_role",
            username="BadRoleUser",
            password_hash=SAMPLE_ARGON2_HASH,
            role="superadmin",
        )


def test_list_users_omits_password_hashes_and_orders_cleanly():
    AuthUserRepository.create_user("u_b", "zeta_user", SAMPLE_ARGON2_HASH, "viewer")
    AuthUserRepository.create_user("u_a", "alpha_user", SAMPLE_ARGON2_HASH, "admin")
    AuthUserRepository.create_user("u_c", "mid_user", SAMPLE_ARGON2_HASH, "analyst")

    users = AuthUserRepository.list_users()
    assert [u["username"] for u in users] == ["alpha_user", "mid_user", "zeta_user"]
    for u in users:
        assert "password_hash" not in u

    page = AuthUserRepository.list_users(limit=1, offset=1)
    assert len(page) == 1
    assert page[0]["username"] == "mid_user"


def test_activation_and_deactivation_updates():
    AuthUserRepository.create_user("u_toggle", "toggle_user", SAMPLE_ARGON2_HASH, "viewer")

    deact = AuthUserRepository.set_active_status("u_toggle", is_active=False)
    assert deact is not None
    assert deact["is_active"] is False
    assert "password_hash" not in deact

    react = AuthUserRepository.set_active_status("u_toggle", is_active=True)
    assert react is not None
    assert react["is_active"] is True
    assert "password_hash" not in react

    assert AuthUserRepository.set_active_status("nonexistent_id", is_active=False) is None


# ==============================================================================
# 2. Failed-Login Lockout & Successful-Login Reset (Local + Mocked PG)
# ==============================================================================

def test_failed_login_increments_lockout_and_success_reset():
    AuthUserRepository.create_user("u_lock", "lock_user", SAMPLE_ARGON2_HASH, "analyst")
    t0 = datetime(2026, 12, 2, 12, 0, 0, tzinfo=timezone.utc)

    for attempt in range(1, 5):
        res = AuthUserRepository.record_failed_login("u_lock", max_attempts=5, lockout_minutes=15, now_ts=t0)
        assert res["failed_attempts"] == attempt
        assert res["locked_until"] is None
        assert "password_hash" not in res

    # 5th failure triggers 15-minute lockout
    locked = AuthUserRepository.record_failed_login("u_lock", max_attempts=5, lockout_minutes=15, now_ts=t0)
    assert locked["failed_attempts"] == 5
    assert locked["locked_until"] == (t0 + timedelta(minutes=15)).isoformat()

    # Additional failure during active lockout preserves active locked_until
    during_lock = AuthUserRepository.record_failed_login(
        "u_lock", max_attempts=5, lockout_minutes=15, now_ts=t0 + timedelta(minutes=5)
    )
    assert during_lock["locked_until"] == (t0 + timedelta(minutes=15)).isoformat()

    # Failure after lockout expiry resets attempt counter cleanly to 1
    after_expiry = AuthUserRepository.record_failed_login(
        "u_lock", max_attempts=5, lockout_minutes=15, now_ts=t0 + timedelta(minutes=20)
    )
    assert after_expiry["failed_attempts"] == 1
    assert after_expiry["locked_until"] is None

    # Successful login resets counter and lockout
    AuthUserRepository.record_failed_login("u_lock", max_attempts=2, lockout_minutes=15, now_ts=t0)
    reset_res = AuthUserRepository.reset_login_state("u_lock", now_ts=t0 + timedelta(minutes=1))
    assert reset_res["failed_attempts"] == 0
    assert reset_res["locked_until"] is None
    assert "password_hash" not in reset_res


def test_postgres_atomic_sql_paths_and_transaction_rollback():
    now_ts = datetime(2026, 12, 2, 12, 0, 0, tzinfo=timezone.utc)
    fake_row = {
        "id": "pg_usr_1",
        "username": "PgAdmin",
        "role": "admin",
        "agency": None,
        "district": None,
        "is_active": True,
        "failed_attempts": 1,
        "locked_until": None,
        "created_at": now_ts,
        "updated_at": now_ts,
    }

    mock_cur = MagicMock()
    mock_cur.fetchone.return_value = fake_row
    mock_cur.fetchall.return_value = [fake_row]

    with patch("src.repository.is_postgres_enabled", return_value=True):
        with patch("src.repository.get_db_cursor") as mock_get_cur:
            mock_get_cur.return_value.__enter__.return_value = mock_cur

            # Case-insensitive lookup uses LOWER(username) = LOWER(%s)
            found = AuthUserRepository.get_by_username("pgadmin")
            assert found["id"] == "pg_usr_1"
            assert "password_hash" not in found
            assert "LOWER(username) = LOWER(%s)" in mock_cur.execute.call_args[0][0]
            assert "password_hash" not in mock_cur.execute.call_args[0][0]

            # Atomic failed login executes single UPDATE ... RETURNING without password_hash
            upd = AuthUserRepository.record_failed_login("pg_usr_1", now_ts=now_ts)
            assert upd["failed_attempts"] == 1
            sql_fail = mock_cur.execute.call_args[0][0]
            assert "UPDATE public.app_users" in sql_fail
            assert "failed_attempts = CASE" in sql_fail
            assert "RETURNING" in sql_fail
            assert "password_hash" not in sql_fail

            # Atomic reset executes UPDATE public.app_users SET failed_attempts = 0, locked_until = NULL
            rst = AuthUserRepository.reset_login_state("pg_usr_1", now_ts=now_ts)
            assert rst is not None
            sql_rst = mock_cur.execute.call_args[0][0]
            assert "SET failed_attempts = 0" in sql_rst
            assert "locked_until = NULL" in sql_rst

    # Transaction rollback check when SQL error occurs inside get_db_cursor
    class _UniqueErr(Exception):
        sqlstate = "23505"

    mock_conn = MagicMock()
    failing_cur = MagicMock()
    failing_cur.execute.side_effect = _UniqueErr("duplicate key value violates unique constraint uq_app_users_username_lower")
    mock_conn.cursor.return_value = failing_cur

    @contextmanager
    def _simulated_get_db_cursor(commit: bool = True, dict_cursor: bool = True):
        cur = mock_conn.cursor()
        try:
            yield cur
            if commit:
                mock_conn.commit()
        except Exception:
            mock_conn.rollback()
            raise

    with patch("src.repository.is_postgres_enabled", return_value=True):
        with patch("src.repository.get_db_cursor", side_effect=_simulated_get_db_cursor):
            with pytest.raises(ValueError, match="Duplicate user ID or username"):
                AuthUserRepository.create_user(
                    user_id="pg_dup_id",
                    username="pgadmin",
                    password_hash=SAMPLE_ARGON2_HASH,
                    role="admin",
                )
    assert mock_conn.rollback.call_count == 1
    assert mock_conn.commit.call_count == 0


# ==============================================================================
# 3. Fail-Closed Behavior When PostgreSQL Is Unavailable or Prod Fallback Attempted
# ==============================================================================

def test_postgres_error_fails_closed_without_local_fallback():
    with _local_store_lock:
        _local_app_users["fallback_only"] = {
            "id": "fallback_only",
            "username": "fallback_only",
            "password_hash": SAMPLE_ARGON2_HASH,
            "role": "viewer",
            "is_active": True,
            "failed_attempts": 0,
        }

    with patch("src.repository.is_postgres_enabled", return_value=True):
        with patch("src.repository.get_db_cursor", side_effect=RuntimeError("PG connection pool unavailable")):
            with pytest.raises(RuntimeError, match="PG connection pool unavailable"):
                AuthUserRepository.get_by_id("fallback_only")

            with pytest.raises(RuntimeError, match="PG connection pool unavailable"):
                AuthUserRepository.list_users()

            with pytest.raises(RuntimeError, match="PG connection pool unavailable"):
                AuthUserRepository.set_active_status("fallback_only", False)


def test_production_mode_rejects_local_fallback_when_postgres_disabled(monkeypatch):
    monkeypatch.setenv("CASELENS_ENV", "production")
    with patch("src.repository.is_postgres_enabled", return_value=False):
        with pytest.raises(RuntimeError, match="FATAL SECURITY VIOLATION"):
            AuthUserRepository.get_by_username("admin")


# ==============================================================================
# 4. Non-Destructive Conflict-Safe Import Inspection
# ==============================================================================

def test_check_import_conflicts_detects_all_collision_classes_non_destructively():
    other_hash = "$argon2id$v=19$m=65536,t=2,p=1$b3RoZXJzYWx0MTIzNDU2Nw$zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"

    AuthUserRepository.create_user("id_same", "Alice", SAMPLE_ARGON2_HASH, "analyst")
    AuthUserRepository.create_user("id_target_only", "TargetUser", SAMPLE_ARGON2_HASH, "viewer")
    AuthUserRepository.create_user("id_pg_admin", "Admin", SAMPLE_ARGON2_HASH, "admin")
    AuthUserRepository.create_user("id_diff_hash", "Bob", SAMPLE_ARGON2_HASH, "viewer")

    source_records = [
        # 1. Exact identical already imported -> no conflict
        {"id": "id_same", "username": "alice", "password_hash": SAMPLE_ARGON2_HASH, "role": "analyst", "is_active": True},
        # 2. Clean new user -> ready_to_insert
        {"id": "id_new", "username": "Charlie", "password_hash": SAMPLE_ARGON2_HASH, "role": "police", "agency": "police"},
        # 3. Same id in target, different username -> ID_COLLISION
        {"id": "id_target_only", "username": "OtherName", "password_hash": SAMPLE_ARGON2_HASH, "role": "viewer"},
        # 4. Same username (case-insensitive), different id -> USERNAME_ID_MISMATCH
        {"id": "id_new_random_hex", "username": "admin", "password_hash": SAMPLE_ARGON2_HASH, "role": "admin"},
        # 5. Same id & username, different password_hash -> PASSWORD_HASH_CONFLICT
        {"id": "id_diff_hash", "username": "Bob", "password_hash": other_hash, "role": "viewer"},
        # 6. Source-side duplicate username (case-insensitive) -> SOURCE_CASE_COLLISION
        {"id": "id_dup_src", "username": "charlie", "password_hash": SAMPLE_ARGON2_HASH, "role": "viewer"},
        # 7. Source-side duplicate id -> SOURCE_DUPLICATE_ID
        {"id": "id_new", "username": "UniqueName", "password_hash": SAMPLE_ARGON2_HASH, "role": "viewer"},
        # 8. Invalid record -> INVALID_SOURCE_RECORD
        {"id": "", "username": "broken", "password_hash": SAMPLE_ARGON2_HASH, "role": "viewer"},
    ]

    before_snapshot = {k: dict(v) for k, v in _local_app_users.items()}
    report = AuthUserRepository.check_import_conflicts(source_records)
    after_snapshot = {k: dict(v) for k, v in _local_app_users.items()}

    # Non-destructive: store completely unchanged
    assert before_snapshot == after_snapshot
    assert report["has_conflicts"] is True
    assert report["summary"]["total_source"] == 8
    assert report["summary"]["ready_count"] == 1
    assert report["summary"]["already_imported_count"] == 1
    assert report["summary"]["conflict_count"] == 6

    assert report["ready_to_insert"][0]["id"] == "id_new"
    assert "password_hash" not in report["ready_to_insert"][0]
    assert report["already_imported"] == [{"id": "id_same", "username": "alice"}]

    conflict_types = [c["conflict_type"] for c in report["conflicts"]]
    assert conflict_types == [
        "ID_COLLISION",
        "USERNAME_ID_MISMATCH",
        "PASSWORD_HASH_CONFLICT",
        "SOURCE_CASE_COLLISION",
        "SOURCE_DUPLICATE_ID",
        "INVALID_SOURCE_RECORD",
    ]
    # No password hashes appear anywhere in the report
    assert SAMPLE_ARGON2_HASH not in str(report)
    assert other_hash not in str(report)


# ==============================================================================
# 5. Migration 005 Structure, Constraints, Unique Index, RLS, & Ledger Checks
# ==============================================================================

def test_migration_005_app_users_schema_and_security():
    mig_path = os.path.join("supabase", "migrations", "005_app_users.sql")
    assert os.path.exists(mig_path)

    with open(mig_path, "r", encoding="utf-8") as f:
        sql = f.read()

    sql_low = sql.lower()

    # Transaction & Migration 004 advisory-lock / ledger conventions
    assert "begin;" in sql_low
    assert "commit;" in sql_low
    assert "pg_advisory_xact_lock(1129074259, 5)" in sql_low
    assert "insert into public.schema_migrations (version, name, applied_at)" in sql_low
    assert "values ('005', 'app_users', now())" in sql_low

    # Table & required columns
    assert "create table if not exists public.app_users" in sql_low
    for col_fragment in (
        "id text primary key",
        "username text not null",
        "password_hash text not null",
        "role text not null",
        "agency text",
        "district text",
        "is_active boolean not null default true",
        "failed_attempts integer not null default 0",
        "locked_until timestamptz",
        "created_at timestamptz not null",
        "updated_at timestamptz not null",
    ):
        assert col_fragment in sql_low

    # Case-insensitive unique index & non-negative counter constraint
    assert "create unique index if not exists uq_app_users_username_lower" in sql_low
    assert "on public.app_users (lower(username))" in sql_low
    assert "failed_attempts >= 0" in sql_low

    # Role CHECK constraint matches ALL_VALID_ROLES exactly
    for role_name in ALL_VALID_ROLES:
        assert f"'{role_name}'" in sql_low
    assert APP_USER_VALID_ROLES == set(ALL_VALID_ROLES)

    # Strict default-deny RLS with zero policies / no public grants
    assert "alter table public.app_users enable row level security;" in sql_low
    assert "create policy" not in sql_low
    assert not re.search(r"grant\s+.*\s+to\s+(?:anon|public|authenticated)", sql_low)

    # No foreign keys added to existing identity tables
    assert "references " not in sql_low



# ==============================================================================
# 11. External cursor transaction ownership & SAVEPOINT protection
# ==============================================================================


class _RecordingCursor:
    """Minimal mock DB cursor recording SQL calls and verifying no commit/rollback."""

    def __init__(self, handler):
        self._handler = handler
        self.executed = []
        self.commit_calls = 0
        self.rollback_calls = 0
        self._last_row = None
        self._last_rows = []

    def execute(self, sql, params=None):
        norm_sql = " ".join(str(sql).split())
        self.executed.append((norm_sql, params))
        res = self._handler(norm_sql, params)
        if isinstance(res, list):
            self._last_rows = res
            self._last_row = res[0] if res else None
        else:
            self._last_row = res
            self._last_rows = [res] if res is not None else []

    def fetchone(self):
        return self._last_row

    def fetchall(self):
        return list(self._last_rows)

    def commit(self):
        self.commit_calls += 1

    def rollback(self):
        self.rollback_calls += 1


class _UniqueViolationError(Exception):
    pgcode = "23505"


def _make_pg_row(**overrides):
    now_ts = datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc)
    row = {
        "id": "pg-user-01",
        "username": "pg_officer",
        "role": "police",
        "agency": "State Police",
        "district": "North",
        "is_active": True,
        "failed_attempts": 0,
        "locked_until": None,
        "created_at": now_ts,
        "updated_at": now_ts,
    }
    row.update(overrides)
    return row


def test_external_cursor_never_opens_get_db_cursor_or_commits_or_rolls_back():
    """Supplying cur= bypasses get_db_cursor and never commits/rolls back caller transaction."""
    sample_row = _make_pg_row(id="ext-1", username="ext_alice")

    def handler(sql, params):
        if sql.startswith("SAVEPOINT ") or sql.startswith("RELEASE SAVEPOINT "):
            return None
        if "FROM public.app_users;" in sql and "password_hash" in sql:
            return [_make_pg_row(id="existing-1", username="existing_u", password_hash=SAMPLE_ARGON2_HASH)]
        if "FROM public.app_users" in sql and "LIMIT %s OFFSET %s" in sql:
            return [sample_row]
        return sample_row

    cur = _RecordingCursor(handler)
    get_db_mock = MagicMock(side_effect=AssertionError("get_db_cursor must not be called when cur is supplied"))

    with (
        patch("src.repository.is_postgres_enabled", return_value=True),
        patch("src.repository.get_db_cursor", get_db_mock),
    ):
        created = AuthUserRepository.create_user(
            user_id="ext-1",
            username="ext_alice",
            password_hash=SAMPLE_ARGON2_HASH,
            role="police",
            cur=cur,
        )
        by_id = AuthUserRepository.get_by_id("ext-1", cur=cur)
        by_uname = AuthUserRepository.get_by_username("EXT_ALICE", cur=cur)
        listed = AuthUserRepository.list_users(limit=10, offset=0, cur=cur)
        toggled = AuthUserRepository.set_active_status("ext-1", False, cur=cur)
        failed = AuthUserRepository.record_failed_login("ext-1", cur=cur)
        reset = AuthUserRepository.reset_login_state("ext-1", cur=cur)
        report = AuthUserRepository.check_import_conflicts(
            [{
                "id": "ext-2",
                "username": "new_user",
                "password_hash": SAMPLE_ARGON2_HASH,
                "role": "viewer",
            }],
            cur=cur,
        )

    assert created["id"] == "ext-1"
    assert by_id["id"] == "ext-1"
    assert by_uname["username"] == "ext_alice"
    assert len(listed) == 1
    assert toggled["id"] == "ext-1"
    assert failed["id"] == "ext-1"
    assert reset["id"] == "ext-1"
    assert report["summary"]["ready_count"] == 1
    assert get_db_mock.call_count == 0
    assert cur.commit_calls == 0
    assert cur.rollback_calls == 0


def test_create_user_external_cursor_uses_savepoint_rollback_on_unique_violation():
    """Unique violation on external cur rolls back only to SAVEPOINT, keeping caller transaction alive."""
    tx_aborted = False
    savepoints = set()

    def handler(sql, params):
        nonlocal tx_aborted
        if sql == "SAVEPOINT sp_auth_user_create;":
            savepoints.add("sp_auth_user_create")
            return None
        if sql == "ROLLBACK TO SAVEPOINT sp_auth_user_create;":
            assert "sp_auth_user_create" in savepoints
            tx_aborted = False
            return None
        if sql == "RELEASE SAVEPOINT sp_auth_user_create;":
            savepoints.discard("sp_auth_user_create")
            return None
        if sql.startswith("INSERT INTO public.app_users"):
            tx_aborted = True
            raise _UniqueViolationError('duplicate key value violates unique constraint "uq_app_users_username_lower"')
        raise AssertionError(f"Unexpected SQL: {sql}")

    cur = _RecordingCursor(handler)

    with (
        patch("src.repository.is_postgres_enabled", return_value=True),
        patch("src.repository.get_db_cursor", side_effect=AssertionError("must not open new cursor")),
    ):
        with pytest.raises(ValueError, match="Duplicate user ID or username"):
            AuthUserRepository.create_user(
                user_id="ext-dup",
                username="ExistingUser",
                password_hash=SAMPLE_ARGON2_HASH,
                role="viewer",
                cur=cur,
            )

    sql_seq = [s for s, _ in cur.executed]
    assert sql_seq[0] == "SAVEPOINT sp_auth_user_create;"
    assert "ROLLBACK TO SAVEPOINT sp_auth_user_create;" in sql_seq
    assert "RELEASE SAVEPOINT sp_auth_user_create;" in sql_seq
    assert tx_aborted is False
    assert cur.commit_calls == 0
    assert cur.rollback_calls == 0


def test_create_user_non_unique_db_exception_propagates_unwrapped_with_savepoint_cleanup():
    """Non-unique DB exceptions propagate as-is (not ValueError), while cleaning up SAVEPOINT."""

    class _OperationalError(Exception):
        pgcode = "57P01"

    def handler(sql, params):
        if sql.startswith(("SAVEPOINT ", "ROLLBACK TO SAVEPOINT ", "RELEASE SAVEPOINT ")):
            return None
        if sql.startswith("INSERT INTO public.app_users"):
            raise _OperationalError("terminating connection due to administrator command")
        raise AssertionError(f"Unexpected SQL: {sql}")

    cur = _RecordingCursor(handler)

    with patch("src.repository.is_postgres_enabled", return_value=True):
        with pytest.raises(_OperationalError, match="terminating connection"):
            AuthUserRepository.create_user(
                user_id="ext-err",
                username="err_user",
                password_hash=SAMPLE_ARGON2_HASH,
                role="viewer",
                cur=cur,
            )

    sql_seq = [s for s, _ in cur.executed]
    assert "ROLLBACK TO SAVEPOINT sp_auth_user_create;" in sql_seq
    assert "RELEASE SAVEPOINT sp_auth_user_create;" in sql_seq
    assert cur.commit_calls == 0
    assert cur.rollback_calls == 0


# ==============================================================================
# 12. PostgreSQL happy-path coverage (mocked DB cursor, commit flags verified)
# ==============================================================================


def test_postgres_happy_paths_commit_flags_and_hash_exclusion():
    """Verifies PG SQL execution, commit=True/False flags, and include_password_hash controls."""
    pg_calls = []

    @contextmanager
    def fake_get_db_cursor(commit=False):
        def handler(sql, params):
            if "INSERT INTO public.app_users" in sql:
                return _make_pg_row(id="pg-1", username="pg_alice", role="admin")
            if "ORDER BY LOWER(username)" in sql:
                return [_make_pg_row(id="pg-1", username="pg_alice", role="admin")]
            if "UPDATE public.app_users" in sql and "SET is_active" in sql:
                return _make_pg_row(id="pg-1", username="pg_alice", is_active=False)
            if "FROM public.app_users;" in sql and "password_hash" in sql:
                return [_make_pg_row(id="pg-1", username="pg_alice", role="admin", password_hash=SAMPLE_ARGON2_HASH)]
            if "WHERE id = %s" in sql:
                row = _make_pg_row(id="pg-1", username="pg_alice", role="admin")
                if "password_hash" in sql:
                    row["password_hash"] = SAMPLE_ARGON2_HASH
                return row
            if "WHERE LOWER(username) = LOWER(%s)" in sql:
                row = _make_pg_row(id="pg-1", username="pg_alice", role="admin")
                if "password_hash" in sql:
                    row["password_hash"] = SAMPLE_ARGON2_HASH
                return row
            raise AssertionError(f"Unexpected SQL: {sql}")

        cur = _RecordingCursor(handler)
        pg_calls.append((commit, cur))
        yield cur

    with (
        patch("src.repository.is_postgres_enabled", return_value=True),
        patch("src.repository.get_db_cursor", side_effect=fake_get_db_cursor),
    ):
        created = AuthUserRepository.create_user(
            user_id="pg-1",
            username="pg_alice",
            password_hash=SAMPLE_ARGON2_HASH,
            role="admin",
            agency="HQ",
            district="D1",
        )
        listed = AuthUserRepository.list_users(limit=25, offset=5)
        deactivated = AuthUserRepository.set_active_status("pg-1", False)
        fetched_safe = AuthUserRepository.get_by_id("pg-1", include_password_hash=False)
        fetched_hash_id = AuthUserRepository.get_by_id("pg-1", include_password_hash=True)
        fetched_hash_uname = AuthUserRepository.get_by_username("PG_ALICE", include_password_hash=True)
        conflicts = AuthUserRepository.check_import_conflicts([
            {
                "id": "pg-1",
                "username": "pg_alice",
                "password_hash": SAMPLE_ARGON2_HASH,
                "role": "admin",
                "agency": "State Police",
                "district": "North",
                "is_active": True,
            },
            {
                "id": "pg-2",
                "username": "pg_bob",
                "password_hash": SAMPLE_ARGON2_HASH,
                "role": "viewer",
                "agency": "Metro PD",
                "district": "East",
                "is_active": True,
            },
        ])

    assert [c for c, _ in pg_calls] == [True, False, True, False, False, False, False]
    assert "password_hash" not in created
    assert len(listed) == 1 and "password_hash" not in listed[0]
    assert deactivated["is_active"] is False and "password_hash" not in deactivated
    assert "password_hash" not in fetched_safe
    assert fetched_hash_id["password_hash"] == SAMPLE_ARGON2_HASH
    assert fetched_hash_uname["password_hash"] == SAMPLE_ARGON2_HASH
    assert conflicts["already_imported"] == [{"id": "pg-1", "username": "pg_alice"}]
    assert len(conflicts["ready_to_insert"]) == 1
    assert "password_hash" not in str(conflicts)


# ==============================================================================
# 13. Conflict analyzer hardening (agency/district, A/B cross-collision, PG)
# ==============================================================================


def test_conflict_analyzer_detects_agency_and_district_metadata_conflicts():
    """Differences in agency or district trigger METADATA_CONFLICT instead of ALREADY_IMPORTED."""
    AuthUserRepository.create_user(
        user_id="meta-u1",
        username="meta_one",
        password_hash=SAMPLE_ARGON2_HASH,
        role="police",
        agency="Alpha Agency",
        district="District 1",
        is_active=True,
    )
    AuthUserRepository.create_user(
        user_id="meta-u2",
        username="meta_two",
        password_hash=SAMPLE_ARGON2_HASH,
        role="viewer",
        agency="Beta Agency",
        district="District 2",
        is_active=True,
    )

    report = AuthUserRepository.check_import_conflicts([
        {
            "id": "meta-u1",
            "username": "meta_one",
            "password_hash": SAMPLE_ARGON2_HASH,
            "role": "police",
            "agency": "Changed Agency",
            "district": "District 1",
            "is_active": True,
        },
        {
            "id": "meta-u2",
            "username": "meta_two",
            "password_hash": SAMPLE_ARGON2_HASH,
            "role": "viewer",
            "agency": "Beta Agency",
            "district": None,
            "is_active": True,
        },
    ])

    assert report["has_conflicts"] is True
    assert report["already_imported"] == []
    assert report["ready_to_insert"] == []
    assert [c["conflict_type"] for c in report["conflicts"]] == ["METADATA_CONFLICT", "METADATA_CONFLICT"]


def test_conflict_analyzer_cross_row_id_and_username_collision_plus_source_duplicates():
    """
    Tests:
    - Same source ID matching target A while source username matches target B
    - Duplicate source IDs
    - Case-insensitive duplicate source usernames
    - Clean record reaching ready_to_insert with zero password_hash leakage
    """
    AuthUserRepository.create_user("target-a", "target_a_user", SAMPLE_ARGON2_HASH, "viewer")
    AuthUserRepository.create_user("target-b", "target_b_user", SAMPLE_ARGON2_HASH, "viewer")

    report = AuthUserRepository.check_import_conflicts([
        {
            # id hits target-a, username hits target-b
            "id": "target-a",
            "username": "TARGET_B_USER",
            "password_hash": SAMPLE_ARGON2_HASH,
            "role": "viewer",
        },
        {
            "id": "clean-1",
            "username": "FreshUser",
            "password_hash": SAMPLE_ARGON2_HASH,
            "role": "admin",
            "agency": "Central",
            "district": "D5",
            "is_active": True,
        },
        {
            "id": "clean-1",
            "username": "AnotherName",
            "password_hash": SAMPLE_ARGON2_HASH,
            "role": "viewer",
        },
        {
            "id": "clean-2",
            "username": "freshuser",
            "password_hash": SAMPLE_ARGON2_HASH,
            "role": "viewer",
        },
    ])

    conflict_types = [c["conflict_type"] for c in report["conflicts"]]
    assert conflict_types == [
        "ID_AND_USERNAME_COLLISION",
        "SOURCE_DUPLICATE_ID",
        "SOURCE_CASE_COLLISION",
    ]
    cross = report["conflicts"][0]
    assert cross["target_id"] == "target-a"
    assert cross["target_username"] == "target_a_user"
    assert cross["conflicting_username_target_id"] == "target-b"
    assert cross["conflicting_username_target_username"] == "target_b_user"

    assert len(report["ready_to_insert"]) == 1
    assert report["ready_to_insert"][0]["id"] == "clean-1"
    assert report["ready_to_insert"][0]["username"] == "FreshUser"
    assert report["summary"] == {
        "total_source": 4,
        "ready_count": 1,
        "already_imported_count": 0,
        "conflict_count": 3,
    }
    assert SAMPLE_ARGON2_HASH not in str(report)
    assert "password_hash" not in str(report["ready_to_insert"])


def test_conflict_analyzer_pg_mode_fetches_agency_and_district():
    """PG mode SELECT includes agency and district so metadata drift is caught."""
    @contextmanager
    def fake_get_db_cursor(commit=False):
        def handler(sql, params):
            assert "agency" in sql and "district" in sql
            return [
                _make_pg_row(
                    id="pg-meta",
                    username="pg_meta",
                    password_hash=SAMPLE_ARGON2_HASH,
                    role="viewer",
                    agency="Original",
                    district="North",
                    is_active=True,
                )
            ]

        yield _RecordingCursor(handler)

    with (
        patch("src.repository.is_postgres_enabled", return_value=True),
        patch("src.repository.get_db_cursor", side_effect=fake_get_db_cursor),
    ):
        report = AuthUserRepository.check_import_conflicts([
            {
                "id": "pg-meta",
                "username": "pg_meta",
                "password_hash": SAMPLE_ARGON2_HASH,
                "role": "viewer",
                "agency": "Different",
                "district": "North",
                "is_active": True,
            }
        ])

    assert report["has_conflicts"] is True
    assert report["conflicts"][0]["conflict_type"] == "METADATA_CONFLICT"


# ==============================================================================
# 14. Input & failure boundaries
# ==============================================================================


@pytest.mark.parametrize("bad_val", ["", "   ", "\t\n"])
def test_empty_and_whitespace_inputs_rejected(bad_val):
    """Empty and whitespace-only IDs, usernames, and password_hashes raise ValueError."""
    with pytest.raises(ValueError):
        AuthUserRepository.create_user(bad_val, "valid_user", SAMPLE_ARGON2_HASH, "viewer")
    with pytest.raises(ValueError):
        AuthUserRepository.create_user("valid-id", bad_val, SAMPLE_ARGON2_HASH, "viewer")
    with pytest.raises(ValueError):
        AuthUserRepository.create_user("valid-id", "valid_user", bad_val, "viewer")
    with pytest.raises(ValueError):
        AuthUserRepository.get_by_id(bad_val)
    with pytest.raises(ValueError):
        AuthUserRepository.get_by_username(bad_val)
    with pytest.raises(ValueError):
        AuthUserRepository.set_active_status(bad_val, False)
    with pytest.raises(ValueError):
        AuthUserRepository.record_failed_login(bad_val)
    with pytest.raises(ValueError):
        AuthUserRepository.reset_login_state(bad_val)


def test_list_users_and_lockout_parameter_boundaries():
    """Invalid pagination (limit=0, offset=-1) and lockout args (0) raise ValueError."""
    with pytest.raises(ValueError):
        AuthUserRepository.list_users(limit=0)
    with pytest.raises(ValueError):
        AuthUserRepository.list_users(offset=-1)
    with pytest.raises(ValueError):
        AuthUserRepository.record_failed_login("u-1", max_attempts=0, lockout_minutes=15)
    with pytest.raises(ValueError):
        AuthUserRepository.record_failed_login("u-1", max_attempts=5, lockout_minutes=0)


def test_naive_and_tz_aware_datetimes_and_missing_user_none_results():
    """Naive and TZ-aware datetimes normalize to UTC; missing users cleanly return None."""
    AuthUserRepository.create_user("u-naive", "naive_user", SAMPLE_ARGON2_HASH, "viewer")
    AuthUserRepository.create_user("u-aware", "aware_user", SAMPLE_ARGON2_HASH, "viewer")

    naive_now = datetime(2026, 2, 1, 10, 0, 0)
    aware_plus2 = datetime(2026, 2, 1, 12, 0, 0, tzinfo=timezone(timedelta(hours=2)))

    r_naive = AuthUserRepository.record_failed_login("u-naive", max_attempts=1, lockout_minutes=15, now_ts=naive_now)
    r_aware = AuthUserRepository.record_failed_login("u-aware", max_attempts=1, lockout_minutes=15, now_ts=aware_plus2)
    naive_locked = datetime.fromisoformat(str(r_naive["locked_until"]))
    aware_locked = datetime.fromisoformat(str(r_aware["locked_until"]))
    assert naive_locked.tzinfo == timezone.utc
    assert aware_locked.tzinfo == timezone.utc
    assert naive_locked == datetime(2026, 2, 1, 10, 15, 0, tzinfo=timezone.utc)
    assert aware_locked == datetime(2026, 2, 1, 10, 15, 0, tzinfo=timezone.utc)

    # Missing user returns None across lookup and state-mutation methods
    assert AuthUserRepository.get_by_id("no-such-user") is None
    assert AuthUserRepository.get_by_username("no_such_user") is None
    assert AuthUserRepository.set_active_status("no-such-user", True) is None
    assert AuthUserRepository.record_failed_login("no-such-user") is None
    assert AuthUserRepository.reset_login_state("no-such-user") is None

    # PG mode missing-user None results
    @contextmanager
    def empty_pg_cursor(commit=False):
        yield _RecordingCursor(lambda sql, params: None)

    with (
        patch("src.repository.is_postgres_enabled", return_value=True),
        patch("src.repository.get_db_cursor", side_effect=empty_pg_cursor),
    ):
        assert AuthUserRepository.get_by_id("no-such-pg") is None
        assert AuthUserRepository.get_by_username("no_such_pg") is None
        assert AuthUserRepository.set_active_status("no-such-pg", True) is None
        assert AuthUserRepository.record_failed_login("no-such-pg") is None
        assert AuthUserRepository.reset_login_state("no-such-pg") is None


def test_postgres_failures_fail_closed_without_local_fallback():
    """Connection or query errors in PG mode propagate and never write to _local_app_users."""

    class _ConnError(RuntimeError):
        pass

    with (
        patch("src.repository.is_postgres_enabled", return_value=True),
        patch("src.repository.get_db_cursor", side_effect=_ConnError("PG connection pool exhausted")),
    ):
        with pytest.raises(_ConnError, match="PG connection pool exhausted"):
            AuthUserRepository.create_user("fail-1", "fail_u", SAMPLE_ARGON2_HASH, "viewer")
        with pytest.raises(_ConnError):
            AuthUserRepository.record_failed_login("fail-1")
        with pytest.raises(_ConnError):
            AuthUserRepository.reset_login_state("fail-1")
        with pytest.raises(_ConnError):
            AuthUserRepository.check_import_conflicts([
                {"id": "fail-1", "username": "fail_u", "password_hash": SAMPLE_ARGON2_HASH, "role": "viewer"}
            ])

    # Local store must remain untouched
    with _local_store_lock:
        assert _local_app_users == {}



# ==============================================================================
# 15. Lockout State Preservation & Validation (Phase 2.2C.4B)
# ==============================================================================


@pytest.mark.parametrize("bad_attempts", [-1, -100, True, False, "2", 1.5, None])
def test_create_user_rejects_invalid_failed_attempts(bad_attempts):
    """failed_attempts must be a non-negative int; rejects bool, None, strings, floats, and negatives."""
    with pytest.raises(ValueError):
        AuthUserRepository.create_user(
            "bad-fa-1",
            "bad_fa_user",
            SAMPLE_ARGON2_HASH,
            "viewer",
            failed_attempts=bad_attempts,
        )


@pytest.mark.parametrize("bad_locked", ["", "   ", "not-an-iso-timestamp", 12345, True, False, {"ts": 1}])
def test_create_user_rejects_invalid_locked_until(bad_locked):
    """locked_until accepts only None, datetime, or valid ISO-8601 strings."""
    with pytest.raises(ValueError):
        AuthUserRepository.create_user(
            "bad-lu-1",
            "bad_lu_user",
            SAMPLE_ARGON2_HASH,
            "viewer",
            locked_until=bad_locked,
        )


def test_create_user_preserves_explicit_lockout_and_defaults_utc_normalized():
    """
    Verifies:
    - Omitting failed_attempts/locked_until keeps (0, None) backward-compatible defaults.
    - Explicit active/expired timestamps normalize to UTC verbatim without extension/shortening.
    - Parameterized PG SQL binds all 11 parameters safely.
    """
    default_user = AuthUserRepository.create_user(
        "default-lu", "default_lu_u", SAMPLE_ARGON2_HASH, "viewer"
    )
    assert default_user["failed_attempts"] == 0
    assert default_user["locked_until"] is None

    naive_lock = datetime(2026, 6, 1, 10, 0, 0)
    aware_plus530 = datetime(2026, 6, 1, 15, 30, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    iso_lock = "2026-06-01T10:00:00Z"

    u_naive = AuthUserRepository.create_user(
        "lu-naive", "lu_naive_u", SAMPLE_ARGON2_HASH, "viewer",
        failed_attempts=5, locked_until=naive_lock,
    )
    u_aware = AuthUserRepository.create_user(
        "lu-aware", "lu_aware_u", SAMPLE_ARGON2_HASH, "viewer",
        failed_attempts=3, locked_until=aware_plus530,
    )
    u_iso = AuthUserRepository.create_user(
        "lu-iso", "lu_iso_u", SAMPLE_ARGON2_HASH, "viewer",
        failed_attempts=5, locked_until=iso_lock,
    )

    assert u_naive["failed_attempts"] == 5
    assert u_aware["failed_attempts"] == 3
    assert u_iso["failed_attempts"] == 5
    expected_utc = datetime(2026, 6, 1, 10, 0, 0, tzinfo=timezone.utc)
    assert datetime.fromisoformat(str(u_naive["locked_until"])) == expected_utc
    assert datetime.fromisoformat(str(u_aware["locked_until"])) == expected_utc
    assert datetime.fromisoformat(str(u_iso["locked_until"])) == expected_utc

    # Verify PostgreSQL INSERT binds normalized failed_attempts & UTC locked_until
    captured_params = []

    def handler(sql, params):
        if sql.startswith("INSERT INTO public.app_users"):
            captured_params.append(params)
            return {
                "id": params[0],
                "username": params[1],
                "role": params[3],
                "agency": params[4],
                "district": params[5],
                "is_active": params[6],
                "failed_attempts": params[7],
                "locked_until": params[8],
                "created_at": params[9],
                "updated_at": params[10],
            }
        return None

    cur = _RecordingCursor(handler)
    with patch("src.repository.is_postgres_enabled", return_value=True):
        pg_res = AuthUserRepository.create_user(
            "pg-lock-1",
            "pg_lock_u",
            SAMPLE_ARGON2_HASH,
            "analyst",
            failed_attempts=4,
            locked_until=aware_plus530,
            cur=cur,
        )

    assert len(captured_params) == 1
    assert captured_params[0][7] == 4
    assert captured_params[0][8] == expected_utc
    assert pg_res["failed_attempts"] == 4
    assert datetime.fromisoformat(str(pg_res["locked_until"])) == expected_utc
