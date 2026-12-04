"""
tests/test_middleware_audit_isolation.py - Regression tests for Phase 2.2B.5
Middleware Audit Failure Isolation and Authenticated Identity Attribution.
"""

import logging
import os
from unittest.mock import patch

import pytest
from starlette.testclient import TestClient

# Isolated local test mode before importing application modules
os.environ["APP_ENV"] = "test"
os.environ["ALLOW_IN_MEMORY_FALLBACK"] = "1"
os.environ.pop("DATABASE_URL", None)

import src.api as api_mod
from src.auth import close_db, create_access_token, get_db, init_auth_db


def _jwt(user_id: str, role: str) -> dict:
    token = create_access_token(user_id=user_id, username=user_id, role=role)
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="module")
def mw_env(tmp_path_factory):
    """Creates an isolated TestClient with local DuckDB auth and synthetic test routes."""
    mp = pytest.MonkeyPatch()
    temp_dir = tmp_path_factory.mktemp("mw_audit_isolation")
    db_file = os.path.join(temp_dir, "test_mw_audit.duckdb")

    mp.setenv("JWT_SECRET_KEY", "middleware-audit-isolation-secret-key-32b!!")
    mp.setenv("LEAKY_DB_PATH", db_file)
    mp.setenv("API_KEY_ADMIN", "mw-test-admin-key-001")
    mp.setenv("API_KEY_ANALYST", "mw-test-analyst-key-001")
    mp.setenv("API_KEY_VIEWER", "mw-test-viewer-key-001")
    mp.setattr("src.auth.load_env_file", lambda *a, **k: None)
    mp.setattr("src.seed_users.load_env_file", lambda *a, **k: None)

    initial_total = api_mod.DATA_STORE.budget_tracker.total_epsilon
    initial_spent = api_mod.DATA_STORE.budget_tracker.spent_epsilon

    conn = get_db(db_file)
    init_auth_db(conn)
    app = api_mod.create_app(data_dir="data")

    call_counters = {"ok": 0, "boom": 0}

    @app.get("/__test/middleware-ok")
    def _test_ok():
        call_counters["ok"] += 1
        return {"ok": True, "calls": call_counters["ok"]}

    @app.get("/__test/middleware-boom")
    def _test_boom():
        call_counters["boom"] += 1
        raise RuntimeError("Unhandled endpoint RuntimeError boom")

    api_mod.DATA_STORE.budget_tracker.reset()
    api_mod.DATA_STORE.filter_cache.clear()
    api_mod.DATA_STORE.audit_logger.clear()

    client = TestClient(app)
    try:
        yield {"app": app, "client": client, "counters": call_counters}
    finally:
        client.close()
        try:
            close_db(db_file)
        except Exception:
            pass
        api_mod.DATA_STORE.budget_tracker.total_epsilon = initial_total
        api_mod.DATA_STORE.budget_tracker.spent_epsilon = initial_spent
        api_mod.DATA_STORE.filter_cache.clear()
        api_mod.DATA_STORE.audit_logger.clear()
        mp.undo()


def test_a_successful_endpoint_preserves_200_and_executes_once_when_audit_fails(mw_env, caplog):
    """
    A. Successful endpoint with middleware log_event() raising:
    - Original HTTP 200 remains HTTP 200.
    - Endpoint executes exactly once.
    - Logging failure does not escape or trigger a second audit call.
    """
    client: TestClient = mw_env["client"]
    counters = mw_env["counters"]
    counters["ok"] = 0
    audit_calls = 0

    def _failing_log_event(*args, **kwargs):
        nonlocal audit_calls
        audit_calls += 1
        raise OSError("Simulated audit sink failure")

    with caplog.at_level(logging.WARNING, logger="caselens.registry"):
        with patch.object(api_mod.DATA_STORE.audit_logger, "log_event", side_effect=_failing_log_event):
            resp = client.get("/__test/middleware-ok")
            settings_resp = client.get("/api/v1/privacy/settings", headers=_jwt("jwt_viewer_ok", "viewer"))

    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "calls": 1}
    assert counters["ok"] == 1
    assert settings_resp.status_code == 200
    assert audit_calls == 2  # Exactly 1 log attempt per request (no retry)
    assert "Middleware audit logging failed" in caplog.text


def test_b_analyst_403_preserved_when_middleware_audit_fails(mw_env):
    """
    B. Analyst request rejected with HTTP 403 while middleware logging fails:
    - Response remains HTTP 403, not HTTP 500.
    """
    client: TestClient = mw_env["client"]
    audit_calls = 0

    def _failing_log_event(*args, **kwargs):
        nonlocal audit_calls
        audit_calls += 1
        raise RuntimeError("Simulated middleware log crash")

    with patch.object(api_mod.DATA_STORE.audit_logger, "log_event", side_effect=_failing_log_event):
        resp = client.post(
            "/api/v1/privacy/budget/reset",
            json={"total_epsilon": 10.0},
            headers=_jwt("jwt_analyst_denied", "analyst"),
        )

    assert resp.status_code == 403
    assert audit_calls == 1


def test_c_unhandled_runtime_error_not_masked_when_audit_fails(mw_env):
    """
    C. Endpoint raises unhandled RuntimeError while audit logging also raises:
    - Original RuntimeError remains the propagated exception.
    - Audit logging failure does not mask it and runs only once.
    """
    app = mw_env["app"]
    counters = mw_env["counters"]
    counters["boom"] = 0
    seen_calls = []

    def _failing_log_event(*args, **kwargs):
        seen_calls.append(kwargs)
        raise OSError("Audit failure should never mask RuntimeError")

    raising_client = TestClient(app, raise_server_exceptions=True)
    try:
        with patch.object(api_mod.DATA_STORE.audit_logger, "log_event", side_effect=_failing_log_event):
            with pytest.raises(RuntimeError, match="Unhandled endpoint RuntimeError boom"):
                raising_client.get("/__test/middleware-boom")
    finally:
        raising_client.close()

    assert counters["boom"] == 1
    assert len(seen_calls) == 1
    assert seen_calls[0]["status_code"] == 500
    assert "Unhandled endpoint RuntimeError boom" in seen_calls[0]["details"]["error"]


def test_d_privacy_budget_reset_stays_200_and_runs_once_when_audit_fails(mw_env):
    """
    D. Privacy budget reset in isolated local test mode:
    - Admin JWT reset remains HTTP 200 when middleware and endpoint audit logging fail.
    - Cache remains cleared.
    - budget_tracker.reset executes exactly once.
    """
    client: TestClient = mw_env["client"]
    api_mod.DATA_STORE.filter_cache["stale_entry"] = {"cached": True}

    orig_reset = api_mod.DATA_STORE.budget_tracker.reset
    reset_calls = []

    def _spy_reset(*args, **kwargs):
        reset_calls.append(kwargs)
        return orig_reset(*args, **kwargs)

    audit_calls = []

    def _always_fail_audit(*args, **kwargs):
        audit_calls.append(kwargs.get("event_type") or "API_REQUEST")
        raise OSError("Simulated global audit failure")

    with (
        patch.object(api_mod.DATA_STORE.budget_tracker, "reset", side_effect=_spy_reset),
        patch.object(api_mod.DATA_STORE.audit_logger, "log_event", side_effect=_always_fail_audit),
    ):
        resp = client.post(
            "/api/v1/privacy/budget/reset",
            json={"total_epsilon": 14.0, "total_delta": 0.0003, "reason": "Middleware failure resilience"},
            headers=_jwt("jwt_admin_mw_reset", "admin"),
        )

    assert resp.status_code == 200, resp.text
    assert resp.json()["remaining_epsilon"] == 14.0
    assert api_mod.DATA_STORE.budget_tracker.total_epsilon == 14.0
    assert api_mod.DATA_STORE.budget_tracker.total_delta == 0.0003
    assert api_mod.DATA_STORE.budget_tracker.remaining_epsilon == 14.0
    assert "stale_entry" not in api_mod.DATA_STORE.filter_cache
    assert len(api_mod.DATA_STORE.filter_cache) == 0
    assert len(reset_calls) == 1
    # 1 from reset_privacy_budget (PRIVACY_BUDGET_RESET) + 1 from middleware (API_REQUEST); no retry
    assert audit_calls == ["PRIVACY_BUDGET_RESET", "API_REQUEST"]


def test_e_normal_middleware_audit_records_identity_and_normalized_role(mw_env):
    """
    E. Normal middleware audit:
    - Records request_id, status_code, authenticated user_id, and normalized role when available.
    """
    client: TestClient = mw_env["client"]
    api_mod.DATA_STORE.audit_logger.clear()

    # 1. Legacy role 'linkage_reviewer' in JWT normalizes to 'analyst' via request.state
    r_reviewer = client.get(
        "/api/v1/privacy/settings",
        headers=_jwt("jwt_reviewer_norm", "linkage_reviewer"),
    )
    assert r_reviewer.status_code == 200

    # 2. Admin JWT request
    r_admin = client.get(
        "/api/v1/privacy/settings",
        headers=_jwt("jwt_admin_norm", "admin"),
    )
    assert r_admin.status_code == 200

    # 3. API-key request
    r_key = client.get(
        "/api/v1/privacy/settings",
        headers={"X-API-Key": "mw-test-viewer-key-001"},
    )
    assert r_key.status_code == 200

    # 4. Denied Analyst JWT (403)
    r_denied = client.post(
        "/api/v1/privacy/budget/reset",
        json={"total_epsilon": 10.0},
        headers=_jwt("jwt_analyst_norm_denied", "analyst"),
    )
    assert r_denied.status_code == 403

    logs = api_mod.DATA_STORE.audit_logger.get_logs(limit=20)
    by_user = {entry["user_id"]: entry for entry in logs}

    rev_entry = by_user.get("jwt_reviewer_norm")
    assert rev_entry is not None
    assert rev_entry["request_id"]
    assert rev_entry["status_code"] == 200
    assert rev_entry["role"] == "analyst"

    adm_entry = by_user.get("jwt_admin_norm")
    assert adm_entry is not None
    assert adm_entry["request_id"]
    assert adm_entry["status_code"] == 200
    assert adm_entry["role"] == "admin"

    key_entry = by_user.get("key_viewer")
    assert key_entry is not None
    assert key_entry["request_id"]
    assert key_entry["status_code"] == 200
    assert key_entry["role"] == "viewer"

    denied_entry = by_user.get("jwt_analyst_norm_denied")
    assert denied_entry is not None
    assert denied_entry["request_id"]
    assert denied_entry["status_code"] == 403
    assert denied_entry["role"] == "analyst"
