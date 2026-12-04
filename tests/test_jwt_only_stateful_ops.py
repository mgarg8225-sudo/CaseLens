"""
tests/test_jwt_only_stateful_ops.py - Phase 2.2B Regression Tests for JWT-Only Stateful Operations
and Published-Only API-Key Dataset Read Isolation.
"""

import io
import os
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from starlette.testclient import TestClient

# Isolated test environment before importing app/repositories
os.environ["APP_ENV"] = "test"
os.environ["ALLOW_IN_MEMORY_FALLBACK"] = "1"
os.environ.pop("DATABASE_URL", None)

from src.api import create_app, DATA_STORE
from src.auth import close_db, create_access_token, get_db, init_auth_db
from src.repository import (
    AnalysisRepository,
    DatasetRepository,
    UserActiveDatasetRepository,
    _local_analyses,
    _local_datasets,
    _local_store_lock,
    _local_user_active_datasets,
)
from src.upload_analysis import REQUIRED_COLUMNS


@pytest.fixture(scope="module")
def jwt_ops_env(tmp_path_factory):
    """Provides an isolated TestClient with DuckDB auth DB and configured API keys."""
    mp = pytest.MonkeyPatch()
    temp_dir = tmp_path_factory.mktemp("jwt_only_ops")
    db_file = os.path.join(temp_dir, "test_jwt_ops.duckdb")

    mp.setenv("JWT_SECRET_KEY", "jwt-only-stateful-ops-test-secret-key-32b!!")
    mp.setenv("LEAKY_DB_PATH", db_file)
    mp.setenv("API_KEY_ADMIN", "prod-test-admin-key-001")
    mp.setenv("API_KEY_ANALYST", "prod-test-analyst-key-001")
    mp.setenv("API_KEY_VIEWER", "prod-test-viewer-key-001")
    mp.setattr("src.auth.load_env_file", lambda *a, **k: None)
    mp.setattr("src.seed_users.load_env_file", lambda *a, **k: None)

    initial_total = DATA_STORE.budget_tracker.total_epsilon
    initial_spent = DATA_STORE.budget_tracker.spent_epsilon

    conn = get_db(db_file)
    init_auth_db(conn)
    app = create_app(data_dir="data")
    DATA_STORE.budget_tracker.reset()
    DATA_STORE.filter_cache.clear()

    client = TestClient(app)
    try:
        yield {"client": client, "db_path": db_file}
    finally:
        client.close()
        try:
            close_db(db_file)
        except Exception:
            pass
        DATA_STORE.budget_tracker.total_epsilon = initial_total
        DATA_STORE.budget_tracker.spent_epsilon = initial_spent
        DATA_STORE.filter_cache.clear()
        mp.undo()


@pytest.fixture(autouse=True)
def reset_local_dataset_state():
    """Clears in-memory dataset and active-dataset stores around each test."""
    with _local_store_lock:
        _local_datasets.clear()
        _local_analyses.clear()
        _local_user_active_datasets.clear()
    DATA_STORE.filter_cache.clear()
    yield
    with _local_store_lock:
        _local_datasets.clear()
        _local_analyses.clear()
        _local_user_active_datasets.clear()
    DATA_STORE.filter_cache.clear()


def _jwt(user_id: str, role: str) -> dict:
    token = create_access_token(user_id=user_id, username=user_id, role=role)
    return {"Authorization": f"Bearer {token}"}


def _upload_files() -> dict:
    fir = (",".join(REQUIRED_COLUMNS["police_fir"]) + "\nFIR-J1,Sunita,Ramesh,25,Rd,D3_Rudrapur,2024-01-01,2024-01-02,rape,PS1\n").encode("utf-8")
    mlc = (",".join(REQUIRED_COLUMNS["hospital_mlc"]) + "\nMLC-J1,Sunita,Ramesh,1999-01-01,Rd,D3_Rudrapur,2024-01-01,2024-01-02,Trauma,Hosp1\n").encode("utf-8")
    fsl = (",".join(REQUIRED_COLUMNS["forensic_lab"]) + "\n").encode("utf-8")
    pros = (",".join(REQUIRED_COLUMNS["prosecutor"]) + "\n").encode("utf-8")
    court = (",".join(REQUIRED_COLUMNS["court"]) + "\n").encode("utf-8")
    return {
        "police_fir": ("police_fir.csv", fir, "text/csv"),
        "hospital_mlc": ("hospital_mlc.csv", mlc, "text/csv"),
        "forensic_lab": ("forensic_lab.csv", fsl, "text/csv"),
        "prosecutor": ("prosecutor.csv", pros, "text/csv"),
        "court": ("court.csv", court, "text/csv"),
    }


def _single_case_payload() -> dict:
    return {
        "police_fir": {
            "fir_number": "FIR-JWT-01",
            "complainant_name": "Sunita Sharma",
            "district": "D3_Rudrapur",
            "incident_date": "2024-01-10",
            "fir_date": "2024-01-11",
        },
        "hospital_mlc": {
            "mlc_number": "MLC-JWT-01",
            "patient_name": "Sunita Sharma",
            "district": "D3_Rudrapur",
            "incident_date": "2024-01-10",
            "examination_date": "2024-01-11",
        },
    }


@pytest.mark.parametrize(
    "auth_headers",
    [
        {"X-API-Key": "prod-test-admin-key-001"},
        {"X-API-Key": "prod-test-analyst-key-001"},
        {"X-API-Key": "prod-test-viewer-key-001"},
        {"Authorization": "Bearer prod-test-admin-key-001"},
        {"Authorization": "Bearer prod-test-analyst-key-001"},
        {"Authorization": "Bearer prod-test-viewer-key-001"},
    ],
)
def test_api_keys_rejected_on_all_stateful_api_routes(jwt_ops_env, auth_headers):
    """Verify API_KEY_ADMIN, API_KEY_ANALYST, and API_KEY_VIEWER get 403 on all JWT-only routes."""
    client: TestClient = jwt_ops_env["client"]

    DatasetRepository.save_dataset("ds_target", "Target Draft", created_by="jwt_owner", status="draft")
    AnalysisRepository.save_analysis("ds_target", aggregates={"summary_kpis": {"total_cases": 1}})

    responses = [
        client.post("/api/v1/analyze/sample?limit=25", headers=auth_headers),
        client.post("/api/v1/analyze/upload", files=_upload_files(), headers=auth_headers),
        client.post("/api/v1/analyze/case", json=_single_case_payload(), headers=auth_headers),
        client.post("/api/v1/datasets/active", json={"dataset_id": "sample"}, headers=auth_headers),
        client.delete("/api/v1/datasets/active", headers=auth_headers),
        client.post("/api/v1/datasets/ds_target/publish", headers=auth_headers),
        client.post("/api/v1/datasets/ds_target/unpublish", headers=auth_headers),
        client.post("/api/v1/privacy/settings", json={"epsilon": 0.25}, headers=auth_headers),
        client.post("/api/v1/privacy/budget/reset", json={"total_epsilon": 10.0}, headers=auth_headers),
        client.post("/api/v1/policy-context/refresh", headers=auth_headers),
    ]

    for resp in responses:
        assert resp.status_code == 403, f"Expected 403 for API key on stateful route, got {resp.status_code}: {resp.text}"
        assert "JWT" in resp.json()["detail"] or "Forbidden" in resp.json()["detail"]

    with _local_store_lock:
        assert "key_admin" not in _local_user_active_datasets
        assert "key_analyst" not in _local_user_active_datasets
        assert "key_viewer" not in _local_user_active_datasets


def test_test_role_header_rejected_on_all_stateful_routes(jwt_ops_env, monkeypatch):
    """Verify CASELENS_TEST_AUTH=1 X-User-Role headers are rejected with 403 on JWT-only routes."""
    client: TestClient = jwt_ops_env["client"]
    monkeypatch.setenv("CASELENS_TEST_AUTH", "1")
    DatasetRepository.save_dataset("ds_hdr_target", "Header Draft", created_by="jwt_owner", status="draft")
    AnalysisRepository.save_analysis("ds_hdr_target", aggregates={"summary_kpis": {"total_cases": 1}})

    for role_val in ("admin", "analyst", "viewer"):
        hdrs = {"X-User-Role": role_val}
        checks = [
            client.post("/api/v1/analyze/sample?limit=25", headers=hdrs),
            client.post("/api/v1/analyze/upload", files=_upload_files(), headers=hdrs),
            client.post("/api/v1/analyze/case", json=_single_case_payload(), headers=hdrs),
            client.post("/api/v1/datasets/active", json={"dataset_id": "sample"}, headers=hdrs),
            client.delete("/api/v1/datasets/active", headers=hdrs),
            client.post("/api/v1/datasets/ds_hdr_target/publish", headers=hdrs),
            client.post("/api/v1/datasets/ds_hdr_target/unpublish", headers=hdrs),
            client.post("/api/v1/privacy/settings", json={"epsilon": 0.25}, headers=hdrs),
            client.post("/api/v1/privacy/budget/reset", json={"total_epsilon": 10.0}, headers=hdrs),
            client.post("/api/v1/policy-context/refresh", headers=hdrs),
            client.get("/api/v1/auth/users", headers=hdrs),
            client.post(
                "/api/v1/auth/users",
                json={"username": "hdr_bad_user", "password": "Password123!", "role": "viewer"},
                headers=hdrs,
            ),
        ]
        for resp in checks:
            assert resp.status_code == 403, f"Expected 403 for X-User-Role={role_val}, got {resp.status_code}: {resp.text}"


def test_user_admin_endpoints_reject_api_keys_and_allow_admin_jwt(jwt_ops_env):
    """Verify /api/v1/auth/users* reject API keys (403) and accept Admin JWT."""
    client: TestClient = jwt_ops_env["client"]

    for api_key in ("prod-test-admin-key-001", "prod-test-analyst-key-001", "prod-test-viewer-key-001"):
        hdrs = {"X-API-Key": api_key}
        assert client.get("/api/v1/auth/users", headers=hdrs).status_code == 403
        assert client.post(
            "/api/v1/auth/users",
            json={"username": "blocked_api_u", "password": "Password123!", "role": "viewer"},
            headers=hdrs,
        ).status_code == 403
        assert client.patch("/api/v1/auth/users/some-id/deactivate", headers=hdrs).status_code == 403
        assert client.patch("/api/v1/auth/users/some-id/activate", headers=hdrs).status_code == 403

    # Non-admin JWT rejected with 403
    assert client.get("/api/v1/auth/users", headers=_jwt("jwt_analyst_u", "analyst")).status_code == 403
    assert client.get("/api/v1/auth/users", headers=_jwt("jwt_viewer_u", "viewer")).status_code == 403

    # Admin JWT succeeds
    admin_hdrs = _jwt("jwt_admin_u", "admin")
    create_resp = client.post(
        "/api/v1/auth/users",
        json={"username": "jwt_created_user", "password": "Password123!", "role": "analyst"},
        headers=admin_hdrs,
    )
    assert create_resp.status_code == 201
    created_id = create_resp.json()["id"]

    list_resp = client.get("/api/v1/auth/users", headers=admin_hdrs)
    assert list_resp.status_code == 200
    assert any(u["id"] == created_id for u in list_resp.json())

    deact_resp = client.patch(f"/api/v1/auth/users/{created_id}/deactivate", headers=admin_hdrs)
    assert deact_resp.status_code == 200
    assert deact_resp.json()["is_active"] is False

    act_resp = client.patch(f"/api/v1/auth/users/{created_id}/activate", headers=admin_hdrs)
    assert act_resp.status_code == 200
    assert act_resp.json()["is_active"] is True


def test_api_key_dataset_reads_published_only_and_never_touch_user_active_datasets(jwt_ops_env):
    """
    Verify API-key callers (including API_KEY_ADMIN & API_KEY_ANALYST):
    - Never expose draft datasets on GET /datasets, GET /datasets/{id}, or GET /datasets/active
    - Only see published datasets
    - Never call UserActiveDatasetRepository for shared key_* identities
    """
    client: TestClient = jwt_ops_env["client"]
    future_ts = datetime.now(timezone.utc) + timedelta(days=3)
    past_ts = datetime.now(timezone.utc) - timedelta(days=1)

    # Seed published canonical sample, a published dataset, an unexpired draft (even with legacy key_analyst owner),
    # and an expired draft.
    DatasetRepository.initialize_canonical_sample_if_absent(
        aggregates={"summary_kpis": {"total_cases": 25}, "funnel_stages": [{"display_count": 25}], "bottlenecks": {}}
    )
    DatasetRepository.save_dataset("ds_pub", "Published Study", created_by="jwt_admin_1", status="published")
    AnalysisRepository.save_analysis("ds_pub", aggregates={"summary_kpis": {"total_cases": 18}, "bottlenecks": {}})

    DatasetRepository.save_dataset("ds_draft_legacy_key", "Legacy Key Draft", created_by="key_analyst", status="draft", expires_at=future_ts)
    AnalysisRepository.save_analysis("ds_draft_legacy_key", aggregates={"summary_kpis": {"total_cases": 9}, "bottlenecks": {}})

    DatasetRepository.save_dataset("ds_draft_expired", "Expired Draft", created_by="jwt_analyst_1", status="draft", expires_at=past_ts)
    AnalysisRepository.save_analysis("ds_draft_expired", aggregates={"summary_kpis": {"total_cases": 7}, "bottlenecks": {}})

    # Pre-seed stale key_analyst row in _local_user_active_datasets to verify API-key reads ignore & never reset it
    UserActiveDatasetRepository.set_active("key_analyst", "ds_draft_legacy_key")

    with (
        patch.object(UserActiveDatasetRepository, "get_active", wraps=UserActiveDatasetRepository.get_active) as spy_get,
        patch.object(UserActiveDatasetRepository, "reset_to_initial", wraps=UserActiveDatasetRepository.reset_to_initial) as spy_reset,
        patch.object(UserActiveDatasetRepository, "set_active", wraps=UserActiveDatasetRepository.set_active) as spy_set,
        patch.object(UserActiveDatasetRepository, "set_sample", wraps=UserActiveDatasetRepository.set_sample) as spy_sample,
        patch.object(UserActiveDatasetRepository, "clear_active", wraps=UserActiveDatasetRepository.clear_active) as spy_clear,
    ):
        for api_key in ("prod-test-admin-key-001", "prod-test-analyst-key-001", "prod-test-viewer-key-001"):
            hdrs = {"X-API-Key": api_key}

            # 1. GET /datasets returns published datasets only
            list_resp = client.get("/api/v1/datasets", headers=hdrs)
            assert list_resp.status_code == 200
            ids = [d["dataset_id"] for d in list_resp.json()["datasets"]]
            assert "ds_pub" in ids
            assert "ds_draft_legacy_key" not in ids
            assert "ds_draft_expired" not in ids

            # 2. GET /datasets/{draft_id} returns 403 for all API keys (even ADMIN, unexpired or expired)
            for draft_id in ("ds_draft_legacy_key", "ds_draft_expired"):
                draft_resp = client.get(f"/api/v1/datasets/{draft_id}", headers=hdrs)
                assert draft_resp.status_code == 403

            # 3. GET /datasets/{published_id} succeeds
            pub_resp = client.get("/api/v1/datasets/ds_pub", headers=hdrs)
            assert pub_resp.status_code == 200
            assert pub_resp.json()["dataset_id"] == "ds_pub"

            # 4. GET /datasets/active returns published default only, never legacy key_analyst draft
            active_resp = client.get("/api/v1/datasets/active", headers=hdrs)
            assert active_resp.status_code == 200
            assert active_resp.json()["dataset_id"] == "ds_pub"
            assert active_resp.json()["is_published"] is True

        assert spy_get.call_count == 0
        assert spy_reset.call_count == 0
        assert spy_set.call_count == 0
        assert spy_sample.call_count == 0
        assert spy_clear.call_count == 0


def test_production_mode_api_key_analytics_preserved_while_stateful_blocked(jwt_ops_env, monkeypatch):
    """
    Verify in production mode:
    - API_KEY_ADMIN / API_KEY_ANALYST / API_KEY_VIEWER remain enabled for read-only analytics & audit/log.
    - Stateful dataset and privacy-admin mutations reject API keys with 403.
    """
    client: TestClient = jwt_ops_env["client"]
    monkeypatch.setenv("CASELENS_ENV", "production")

    # Read-only analytics + POST /api/v1/audit/log work with API keys in production mode
    assert client.get("/api/v1/districts", headers={"X-API-Key": "prod-test-admin-key-001"}).status_code == 200
    assert client.get("/api/v1/funnel", headers={"X-API-Key": "prod-test-viewer-key-001"}).status_code == 200
    assert client.get("/api/v1/bottlenecks", headers={"X-API-Key": "prod-test-analyst-key-001"}).status_code == 200
    assert client.post(
        "/api/v1/audit/log",
        json={"event_type": "READ_ONLY_INTEGRATION", "page": "Overview"},
        headers={"X-API-Key": "prod-test-viewer-key-001"},
    ).status_code == 200

    # Stateful mutations rejected with 403
    assert client.post(
        "/api/v1/datasets/active",
        json={"dataset_id": "sample"},
        headers={"X-API-Key": "prod-test-analyst-key-001"},
    ).status_code == 403
    assert client.post(
        "/api/v1/privacy/budget/reset",
        json={"total_epsilon": 10.0},
        headers={"X-API-Key": "prod-test-admin-key-001"},
    ).status_code == 403


def test_privacy_budget_reset_end_to_end_audit_and_cache_clear(jwt_ops_env):
    """
    Verify end-to-end POST /api/v1/privacy/budget/reset behavior:
    - Non-admin JWT and API keys are rejected with 403.
    - Admin JWT resets remaining epsilon and total_delta cleanly.
    - DATA_STORE.filter_cache is cleared after reset.
    - ApiAuditLogger records PRIVACY_BUDGET_RESET with admin user_id, role, request metadata, and details.
    - Subsequent uncached queries succeed after reset.
    """
    client: TestClient = jwt_ops_env["client"]
    DATA_STORE.audit_logger.clear()
    DATA_STORE.filter_cache.clear()

    # Rejection checks
    for bad_hdrs in (
        _jwt("jwt_analyst_no_reset", "analyst"),
        _jwt("jwt_viewer_no_reset", "viewer"),
        {"X-API-Key": "prod-test-admin-key-001"},
    ):
        assert client.post(
            "/api/v1/privacy/budget/reset",
            json={"total_epsilon": 99.0},
            headers=bad_hdrs,
        ).status_code == 403

    # Spend epsilon on an uncached query and ensure filter_cache is populated
    q_resp = client.get(
        "/api/v1/summary?district=D3_Rudrapur",
        headers={"X-API-Key": "prod-test-analyst-key-001"},
    )
    assert q_resp.status_code == 200
    assert len(DATA_STORE.filter_cache) >= 1

    # Admin JWT performs reset
    admin_hdrs = _jwt("jwt_admin_budget_e2e", "admin")
    reset_resp = client.post(
        "/api/v1/privacy/budget/reset",
        json={"total_epsilon": 12.0, "total_delta": 0.0005, "reason": "Quarterly reset audit"},
        headers=admin_hdrs,
    )
    assert reset_resp.status_code == 200, reset_resp.text
    body = reset_resp.json()
    assert body["new_total_epsilon"] == 12.0
    assert body["new_total_delta"] == 0.0005
    assert body["remaining_epsilon"] == 12.0
    assert DATA_STORE.budget_tracker.total_epsilon == 12.0
    assert DATA_STORE.budget_tracker.total_delta == 0.0005
    assert DATA_STORE.budget_tracker.remaining_epsilon == 12.0
    assert len(DATA_STORE.filter_cache) == 0

    # Verify audit log record matches ApiAuditLogger schema with admin user_id
    logs = DATA_STORE.audit_logger.get_logs(limit=20)
    reset_entry = next((e for e in logs if e.get("event_type") == "PRIVACY_BUDGET_RESET"), None)
    assert reset_entry is not None
    assert reset_entry["user_id"] == "jwt_admin_budget_e2e"
    assert reset_entry["role"] == "admin"
    assert reset_entry["endpoint"] == "/api/v1/privacy/budget/reset"
    assert reset_entry["method"] == "POST"
    assert reset_entry["status_code"] == 200
    assert reset_entry["request_id"]
    assert reset_entry["client_ip"]
    assert reset_entry["details"]["new_total_epsilon"] == 12.0
    assert reset_entry["details"]["new_total_delta"] == 0.0005
    assert reset_entry["details"]["reason"] == "Quarterly reset audit"

    # Subsequent uncached query succeeds after reset
    q_after = client.get(
        "/api/v1/summary?district=D1_Suryapur",
        headers={"X-API-Key": "prod-test-viewer-key-001"},
    )
    assert q_after.status_code == 200


def test_privacy_budget_reset_failure_preserves_cache_and_best_effort_audit(jwt_ops_env):
    """
    Verify reset failure and secondary audit failure behavior:
    - If budget_tracker.reset fails, filter_cache is NOT cleared and success is NOT returned.
    - If secondary ApiAuditLogger.log_event fails after commit, reset still clears cache and returns 200.
    """
    app = jwt_ops_env["client"].app
    no_raise_client = TestClient(app, raise_server_exceptions=False)
    admin_hdrs = _jwt("jwt_admin_resilience", "admin")

    DATA_STORE.filter_cache["sentinel_key"] = {"cached": True}

    def _boom(*args, **kwargs):
        raise RuntimeError("Simulated budget reset failure")

    with patch.object(DATA_STORE.budget_tracker, "reset", side_effect=_boom):
        fail_resp = no_raise_client.post(
            "/api/v1/privacy/budget/reset",
            json={"total_epsilon": 25.0},
            headers=admin_hdrs,
        )
    assert fail_resp.status_code == 500
    assert "sentinel_key" in DATA_STORE.filter_cache

    orig_log_event = DATA_STORE.audit_logger.log_event

    def _fail_only_reset_audit(*args, **kwargs):
        if kwargs.get("event_type") == "PRIVACY_BUDGET_RESET":
            raise OSError("disk full")
        return orig_log_event(*args, **kwargs)

    with patch.object(DATA_STORE.audit_logger, "log_event", side_effect=_fail_only_reset_audit):
        ok_resp = no_raise_client.post(
            "/api/v1/privacy/budget/reset",
            json={"total_epsilon": 15.0, "total_delta": 0.0002},
            headers=admin_hdrs,
        )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["remaining_epsilon"] == 15.0
    assert DATA_STORE.budget_tracker.total_epsilon == 15.0
    assert DATA_STORE.budget_tracker.total_delta == 0.0002
    assert len(DATA_STORE.filter_cache) == 0
