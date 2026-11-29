"""
tests/test_api_active_datasets.py - Comprehensive Unit & API Tests for Per-User Active Dataset Management.

Phase 2.2B-2A:
Tests per-user active dataset resolution, state transitions, RBAC authorization,
stale selection handling, and response contract preservation.
Uses isolated in-memory fixtures with zero database connections or SQL execution.
"""

import os
from datetime import datetime, timezone, timedelta
import pytest
from fastapi import HTTPException
from starlette.requests import Request

# Ensure isolated development/test environment without database connection
os.environ["APP_ENV"] = "test"
os.environ["ALLOW_IN_MEMORY_FALLBACK"] = "1"
os.environ.pop("DATABASE_URL", None)

from src.api import (
    app,
    Role,
    UserContext,
    SetActiveDatasetRequest,
    DATA_STORE,
    _is_draft_expired,
    _resolve_published_dataset_info,
    require_role,
)
from src.repository import (
    UserActiveDatasetRepository,
    DatasetRepository,
    AnalysisRepository,
    _local_user_active_datasets,
    _local_datasets,
    _local_analyses,
    _local_store_lock,
)


def _get_api_route(path: str, method: str = "GET"):
    """Helper to locate specific route handler endpoint function."""
    for route in app.routes:
        if getattr(route, "path", None) == path and method in getattr(route, "methods", []):
            return route.endpoint
    raise ValueError(f"Route {method} {path} not found")


def _make_mock_request() -> Request:
    """Helper creating a minimal mock request for middleware/dependency checking."""
    return Request({"type": "http", "state": {}})


@pytest.fixture(autouse=True)
def clean_in_memory_stores():
    """Resets in-memory repository dictionaries before and after each test."""
    with _local_store_lock:
        _local_user_active_datasets.clear()
        _local_datasets.clear()
        _local_analyses.clear()
    DATA_STORE.filter_cache.clear()
    yield
    with _local_store_lock:
        _local_user_active_datasets.clear()
        _local_datasets.clear()
        _local_analyses.clear()
    DATA_STORE.filter_cache.clear()


# ==============================================================================
# 1. Per-User Isolation Tests
# ==============================================================================

def test_per_user_isolation_analysts_select_different_datasets():
    """
    Verify per-user isolation:
    Analyst A selects dataset A.
    Analyst B selects dataset B.
    GET for each returns only their own selection.
    Clearing Analyst A leaves Analyst B completely unaffected.
    """
    # Setup two custom datasets
    DatasetRepository.save_dataset("ds_alpha", "Dataset Alpha", "analyst_a", status="published")
    AnalysisRepository.save_analysis("ds_alpha", aggregates={"summary_kpis": {"total_cases": 100}, "funnel": {}})

    DatasetRepository.save_dataset("ds_beta", "Dataset Beta", "analyst_b", status="published")
    AnalysisRepository.save_analysis("ds_beta", aggregates={"summary_kpis": {"total_cases": 200}, "funnel": {}})

    user_a = UserContext(user_id="user_analyst_a", role=Role.ANALYST, auth_method="jwt")
    user_b = UserContext(user_id="user_analyst_b", role=Role.ANALYST, auth_method="jwt")

    activate_fn = _get_api_route("/api/v1/datasets/active", method="POST")
    get_fn = _get_api_route("/api/v1/datasets/active", method="GET")
    delete_fn = _get_api_route("/api/v1/datasets/active", method="DELETE")

    # 1. User A activates ds_alpha
    res_a = activate_fn(request_body=SetActiveDatasetRequest(dataset_id="ds_alpha"), user=user_a)
    assert res_a["status"] == "success"
    assert res_a["dataset_id"] == "ds_alpha"

    # 2. User B activates ds_beta
    res_b = activate_fn(request_body=SetActiveDatasetRequest(dataset_id="ds_beta"), user=user_b)
    assert res_b["status"] == "success"
    assert res_b["dataset_id"] == "ds_beta"

    # 3. User A gets ds_alpha
    get_a = get_fn(user=user_a)
    assert get_a["status"] == "success"
    assert get_a["dataset_id"] == "ds_alpha"
    assert get_a["analysis_result"]["summary_kpis"]["total_cases"] == 100

    # 4. User B gets ds_beta
    get_b = get_fn(user=user_b)
    assert get_b["status"] == "success"
    assert get_b["dataset_id"] == "ds_beta"
    assert get_b["analysis_result"]["summary_kpis"]["total_cases"] == 200

    # 5. Clear User A's selection
    del_res = delete_fn(user=user_a)
    assert del_res["status"] == "success"

    # 6. User A receives empty
    get_a_after = get_fn(user=user_a)
    assert get_a_after["status"] == "empty"
    assert get_a_after["dataset_id"] is None

    # 7. User B remains completely unchanged on ds_beta
    get_b_after = get_fn(user=user_b)
    assert get_b_after["status"] == "success"
    assert get_b_after["dataset_id"] == "ds_beta"
    assert get_b_after["analysis_result"]["summary_kpis"]["total_cases"] == 200


# ==============================================================================
# 2. State Transition Tests
# ==============================================================================

def test_state_transition_explicitly_cleared_stays_empty_across_repeated_gets():
    """
    Verify Branch 1: Explicitly cleared state returns empty and stays empty
    across repeated GET calls, never restoring the published default.
    """
    user = UserContext(user_id="user_cleared_test", role=Role.ANALYST, auth_method="jwt")
    delete_fn = _get_api_route("/api/v1/datasets/active", method="DELETE")
    get_fn = _get_api_route("/api/v1/datasets/active", method="GET")

    del_res = delete_fn(user=user)
    assert del_res["status"] == "success"

    # First GET
    res1 = get_fn(user=user)
    assert res1["status"] == "empty"
    assert res1["dataset_id"] is None
    assert res1["analysis_result"] is None

    # Second GET
    res2 = get_fn(user=user)
    assert res2["status"] == "empty"
    assert res2["dataset_id"] is None

    # Third GET
    res3 = get_fn(user=user)
    assert res3["status"] == "empty"
    assert res3["dataset_id"] is None


def test_state_transition_sample_state_resolves_benchmark_sample():
    """
    Verify Branch 2: Selecting sample resolves the benchmark sample dataset
    and does not write 'sample' into active_dataset_id.
    """
    user = UserContext(user_id="user_sample_test", role=Role.ANALYST, auth_method="jwt")
    activate_fn = _get_api_route("/api/v1/datasets/active", method="POST")
    get_fn = _get_api_route("/api/v1/datasets/active", method="GET")

    # Activate sample
    act_res = activate_fn(request_body=SetActiveDatasetRequest(dataset_id="sample"), user=user)
    assert act_res["status"] == "success"
    assert act_res["dataset_id"] == "sample"

    # Verify repository record: active_dataset_id must be None, is_sample must be True
    rec = UserActiveDatasetRepository.get_active(user.user_id)
    assert rec is not None
    assert rec.is_sample is True
    assert rec.active_dataset_id is None
    assert rec.explicitly_cleared is False

    # GET active dataset resolves sample
    get_res = get_fn(user=user)
    assert get_res["status"] == "success"
    assert get_res["dataset_id"] == "sample"
    assert get_res["is_published"] is True
    assert get_res["analysis_result"] is not None


def test_state_transition_custom_dataset_resolves_correct_analysis():
    """
    Verify Branch 3: Custom dataset resolves metadata and analysis from repositories.
    """
    DatasetRepository.save_dataset("ds_custom_1", "State Transition Custom", "user_owner", status="published")
    AnalysisRepository.save_analysis("ds_custom_1", aggregates={"summary_kpis": {"total_cases": 450}, "funnel": {}})

    user = UserContext(user_id="user_custom_test", role=Role.ANALYST, auth_method="jwt")
    activate_fn = _get_api_route("/api/v1/datasets/active", method="POST")
    get_fn = _get_api_route("/api/v1/datasets/active", method="GET")

    activate_fn(request_body=SetActiveDatasetRequest(dataset_id="ds_custom_1"), user=user)
    get_res = get_fn(user=user)

    assert get_res["status"] == "success"
    assert get_res["dataset_id"] == "ds_custom_1"
    assert get_res["dataset_label"] == "State Transition Custom"
    assert get_res["is_published"] is True
    assert get_res["analysis_result"]["summary_kpis"]["total_cases"] == 450


def test_state_transition_initial_unselected_state_follows_published_default():
    """
    Verify Branch 4: Initial unselected state follows published default behavior.
    """
    user = UserContext(user_id="user_fresh_never_selected", role=Role.ANALYST, auth_method="jwt")
    get_fn = _get_api_route("/api/v1/datasets/active", method="GET")

    # Initial state with no prior record
    res = get_fn(user=user)
    # Default bundled sample dataset is published by default
    assert res["status"] in ("success", "empty")
    if res["status"] == "success":
        assert res["is_published"] is True


# ==============================================================================
# 3. Authorization & Role Tests
# ==============================================================================

def test_authorization_analyst_cannot_activate_another_analysts_draft():
    """
    Verify that an Analyst cannot activate another user's draft (HTTP 403).
    """
    future_ts = datetime.now(timezone.utc) + timedelta(days=2)
    DatasetRepository.save_dataset(
        "ds_analyst_a_draft",
        "Analyst A Private Draft",
        "analyst_a",
        status="draft",
        expires_at=future_ts
    )

    analyst_b = UserContext(user_id="analyst_b", role=Role.ANALYST, auth_method="jwt")
    activate_fn = _get_api_route("/api/v1/datasets/active", method="POST")

    with pytest.raises(HTTPException) as exc_info:
        activate_fn(
            request_body=SetActiveDatasetRequest(dataset_id="ds_analyst_a_draft"),
            user=analyst_b
        )
    assert exc_info.value.status_code == 403
    assert "Analysts cannot activate another user's private draft" in exc_info.value.detail


def test_authorization_analyst_can_activate_own_unexpired_draft():
    """
    Verify that an Analyst can activate their own unexpired draft.
    """
    future_ts = datetime.now(timezone.utc) + timedelta(days=2)
    DatasetRepository.save_dataset(
        "ds_analyst_own_draft",
        "My Own Draft",
        "analyst_owner",
        status="draft",
        expires_at=future_ts
    )
    AnalysisRepository.save_analysis("ds_analyst_own_draft", aggregates={"summary_kpis": {"total_cases": 75}})

    user = UserContext(user_id="analyst_owner", role=Role.ANALYST, auth_method="jwt")
    activate_fn = _get_api_route("/api/v1/datasets/active", method="POST")
    get_fn = _get_api_route("/api/v1/datasets/active", method="GET")

    res = activate_fn(
        request_body=SetActiveDatasetRequest(dataset_id="ds_analyst_own_draft"),
        user=user
    )
    assert res["status"] == "success"
    assert res["dataset_id"] == "ds_analyst_own_draft"

    get_res = get_fn(user=user)
    assert get_res["status"] == "success"
    assert get_res["dataset_id"] == "ds_analyst_own_draft"
    assert get_res["is_published"] is False


def test_authorization_admin_can_activate_another_users_unexpired_draft():
    """
    Verify that an Administrator can activate another user's unexpired draft.
    """
    future_ts = datetime.now(timezone.utc) + timedelta(days=2)
    DatasetRepository.save_dataset(
        "ds_other_draft",
        "Other User Draft",
        "regular_analyst",
        status="draft",
        expires_at=future_ts
    )
    AnalysisRepository.save_analysis("ds_other_draft", aggregates={"summary_kpis": {"total_cases": 80}})

    admin_user = UserContext(user_id="admin_super", role=Role.ADMIN, auth_method="jwt")
    activate_fn = _get_api_route("/api/v1/datasets/active", method="POST")
    get_fn = _get_api_route("/api/v1/datasets/active", method="GET")

    res = activate_fn(
        request_body=SetActiveDatasetRequest(dataset_id="ds_other_draft"),
        user=admin_user
    )
    assert res["status"] == "success"
    assert res["dataset_id"] == "ds_other_draft"

    get_res = get_fn(user=admin_user)
    assert get_res["status"] == "success"
    assert get_res["dataset_id"] == "ds_other_draft"


def test_authorization_admin_cannot_activate_expired_draft():
    """
    Verify that an Administrator cannot activate an expired draft (HTTP 410).
    """
    past_ts = datetime.now(timezone.utc) - timedelta(hours=1)
    DatasetRepository.save_dataset(
        "ds_expired_for_admin",
        "Expired Draft",
        "regular_analyst",
        status="draft",
        expires_at=past_ts
    )

    admin_user = UserContext(user_id="admin_super", role=Role.ADMIN, auth_method="jwt")
    activate_fn = _get_api_route("/api/v1/datasets/active", method="POST")

    with pytest.raises(HTTPException) as exc_info:
        activate_fn(
            request_body=SetActiveDatasetRequest(dataset_id="ds_expired_for_admin"),
            user=admin_user
        )
    assert exc_info.value.status_code == 410
    assert "expired" in exc_info.value.detail.lower()


def test_authorization_viewer_cannot_activate_or_clear_dataset():
    """
    Verify that Viewers are blocked from activating or clearing datasets (HTTP 403).
    """
    viewer = UserContext(user_id="viewer_test", role=Role.VIEWER, auth_method="jwt")
    role_checker = require_role(Role.ANALYST)
    req = _make_mock_request()

    # Calling require_role(Role.ANALYST) with a VIEWER user must raise 403
    with pytest.raises(HTTPException) as exc_info:
        role_checker(request=req, user=viewer)
    assert exc_info.value.status_code == 403


# ==============================================================================
# 4. Stale Selection Tests
# ==============================================================================

def test_stale_selection_deleted_dataset_resets_to_initial_and_returns_empty():
    """
    Verify that a deleted active dataset resets the user's active state to initial
    and returns an empty response without leaking data.
    """
    user = UserContext(user_id="user_stale_del", role=Role.ANALYST, auth_method="jwt")

    # Save, activate, then delete the dataset
    DatasetRepository.save_dataset("ds_deleted_target", "Will Be Deleted", user.user_id, status="published")
    AnalysisRepository.save_analysis("ds_deleted_target", aggregates={"summary_kpis": {"total_cases": 10}})
    UserActiveDatasetRepository.set_active(user.user_id, "ds_deleted_target")

    # Simulate deletion from repository
    with _local_store_lock:
        _local_datasets.pop("ds_deleted_target", None)

    get_fn = _get_api_route("/api/v1/datasets/active", method="GET")
    res = get_fn(user=user)

    assert res["status"] == "empty"
    assert res["dataset_id"] is None
    assert res["analysis_result"] is None

    # Verify user's repository state was reset to initial
    rec = UserActiveDatasetRepository.get_active(user.user_id)
    assert rec is not None
    assert rec.active_dataset_id is None
    assert rec.is_sample is False
    assert rec.explicitly_cleared is False


def test_stale_selection_expired_draft_resets_to_initial_and_returns_empty():
    """
    Verify that an expired draft active dataset resets user state and returns empty.
    """
    past_ts = datetime.now(timezone.utc) - timedelta(hours=2)
    DatasetRepository.save_dataset(
        "ds_draft_stale_exp",
        "Stale Expired Draft",
        "user_stale_exp",
        status="draft",
        expires_at=past_ts
    )
    AnalysisRepository.save_analysis("ds_draft_stale_exp", aggregates={"summary_kpis": {"total_cases": 50}})

    user = UserContext(user_id="user_stale_exp", role=Role.ANALYST, auth_method="jwt")
    UserActiveDatasetRepository.set_active(user.user_id, "ds_draft_stale_exp")

    get_fn = _get_api_route("/api/v1/datasets/active", method="GET")
    res = get_fn(user=user)

    assert res["status"] == "empty"
    assert res["dataset_id"] is None

    rec = UserActiveDatasetRepository.get_active(user.user_id)
    assert rec.active_dataset_id is None


def test_stale_selection_inaccessible_private_draft_resets_to_initial():
    """
    Verify that an Analyst whose active selection points to another user's draft
    resets to initial and receives an empty response.
    """
    future_ts = datetime.now(timezone.utc) + timedelta(days=2)
    DatasetRepository.save_dataset(
        "ds_other_private_draft",
        "Private Draft of User Other",
        "user_other",
        status="draft",
        expires_at=future_ts
    )
    AnalysisRepository.save_analysis("ds_other_private_draft", aggregates={"summary_kpis": {"total_cases": 50}})

    analyst_intruder = UserContext(user_id="analyst_intruder", role=Role.ANALYST, auth_method="jwt")
    UserActiveDatasetRepository.set_active(analyst_intruder.user_id, "ds_other_private_draft")

    get_fn = _get_api_route("/api/v1/datasets/active", method="GET")
    res = get_fn(user=analyst_intruder)

    assert res["status"] == "empty"
    assert res["dataset_id"] is None

    rec = UserActiveDatasetRepository.get_active(analyst_intruder.user_id)
    assert rec.active_dataset_id is None


def test_stale_selection_viewer_with_draft_resets_to_initial():
    """
    Verify that a Viewer whose state somehow points to a draft resets to initial
    and never receives the draft.
    """
    future_ts = datetime.now(timezone.utc) + timedelta(days=2)
    DatasetRepository.save_dataset(
        "ds_draft_view_attempt",
        "Draft Attempt",
        "admin_user",
        status="draft",
        expires_at=future_ts
    )
    AnalysisRepository.save_analysis("ds_draft_view_attempt", aggregates={"summary_kpis": {"total_cases": 50}})

    viewer = UserContext(user_id="viewer_stale", role=Role.VIEWER, auth_method="jwt")
    UserActiveDatasetRepository.set_active(viewer.user_id, "ds_draft_view_attempt")

    get_fn = _get_api_route("/api/v1/datasets/active", method="GET")
    res = get_fn(user=viewer)

    # Must NOT expose the draft
    assert res.get("dataset_id") != "ds_draft_view_attempt"

    rec = UserActiveDatasetRepository.get_active(viewer.user_id)
    assert rec.active_dataset_id is None


def test_stale_selection_does_not_affect_another_user():
    """
    Verify that handling a stale selection for User A leaves User B's valid selection intact.
    """
    # User A activates a dataset that is then deleted
    user_a = UserContext(user_id="user_stale_iso_a", role=Role.ANALYST, auth_method="jwt")
    DatasetRepository.save_dataset("ds_ghost_a", "Ghost A", user_a.user_id, status="published")
    AnalysisRepository.save_analysis("ds_ghost_a", aggregates={"summary_kpis": {"total_cases": 10}})
    UserActiveDatasetRepository.set_active(user_a.user_id, "ds_ghost_a")
    with _local_store_lock:
        _local_datasets.pop("ds_ghost_a", None)

    # User B has valid published dataset
    DatasetRepository.save_dataset("ds_valid_iso_b", "Valid Dataset B", "user_b", status="published")
    AnalysisRepository.save_analysis("ds_valid_iso_b", aggregates={"summary_kpis": {"total_cases": 999}})
    user_b = UserContext(user_id="user_valid_iso_b", role=Role.ANALYST, auth_method="jwt")
    UserActiveDatasetRepository.set_active(user_b.user_id, "ds_valid_iso_b")

    get_fn = _get_api_route("/api/v1/datasets/active", method="GET")

    # User A triggers stale reset
    res_a = get_fn(user=user_a)
    assert res_a["status"] == "empty"

    # User B is completely unaffected
    res_b = get_fn(user=user_b)
    assert res_b["status"] == "success"
    assert res_b["dataset_id"] == "ds_valid_iso_b"
    assert res_b["analysis_result"]["summary_kpis"]["total_cases"] == 999


# ==============================================================================
# 5. Contract Preservation & Validation Tests
# ==============================================================================

def test_post_nonexistent_dataset_returns_404():
    """
    Verify activating a nonexistent dataset returns 404 Not Found.
    """
    user = UserContext(user_id="user_404_test", role=Role.ANALYST, auth_method="jwt")
    activate_fn = _get_api_route("/api/v1/datasets/active", method="POST")

    with pytest.raises(HTTPException) as exc_info:
        activate_fn(
            request_body=SetActiveDatasetRequest(dataset_id="nonexistent_dataset_xyz"),
            user=user
        )
    assert exc_info.value.status_code == 404
    assert "not found" in exc_info.value.detail.lower()


def test_is_draft_expired_helper_robustness():
    """
    Verify _is_draft_expired fails closed on invalid/missing input and correctly
    evaluates datetime and ISO strings.
    """
    now = datetime.now(timezone.utc)
    future = now + timedelta(days=1)
    past = now - timedelta(days=1)

    assert _is_draft_expired(None) is True
    assert _is_draft_expired("") is True
    assert _is_draft_expired("not-a-date") is True
    assert _is_draft_expired(12345) is True

    assert _is_draft_expired(past) is True
    assert _is_draft_expired(past.isoformat()) is True
    assert _is_draft_expired(future) is False
    assert _is_draft_expired(future.isoformat()) is False


# ==============================================================================
# 6. Published Dataset Resolution Hardening Tests (Phase 2.2B-2A.1)
# ==============================================================================

def test_resolve_published_first_candidate_has_no_analysis():
    """
    Test A: First published dataset has no analysis.
    Second published dataset has valid aggregates.
    Verify that the second dataset is returned.
    """
    DatasetRepository.save_dataset("ds_pub_no_analysis", "Published No Analysis", "admin", status="published")
    # ds_pub_no_analysis has no entry in AnalysisRepository

    DatasetRepository.save_dataset("ds_pub_valid_second", "Published Valid Second", "admin", status="published")
    AnalysisRepository.save_analysis("ds_pub_valid_second", aggregates={"summary_kpis": {"total_cases": 120}})

    res = _resolve_published_dataset_info()
    assert res is not None
    assert res["dataset_id"] == "ds_pub_valid_second"
    assert res["dataset_label"] == "Published Valid Second"
    assert res["is_published"] is True
    assert res["analysis_result"]["summary_kpis"]["total_cases"] == 120


def test_resolve_published_first_candidate_has_empty_aggregates():
    """
    Test B: First published dataset has an analysis record with empty aggregates.
    Second published dataset has valid aggregates.
    Verify that the second dataset is returned.
    """
    DatasetRepository.save_dataset("ds_pub_empty_agg", "Published Empty Agg", "admin", status="published")
    AnalysisRepository.save_analysis("ds_pub_empty_agg", aggregates={})

    DatasetRepository.save_dataset("ds_pub_valid_target", "Published Valid Target", "admin", status="published")
    AnalysisRepository.save_analysis("ds_pub_valid_target", aggregates={"summary_kpis": {"total_cases": 250}})

    res = _resolve_published_dataset_info()
    assert res is not None
    assert res["dataset_id"] == "ds_pub_valid_target"
    assert res["dataset_label"] == "Published Valid Target"
    assert res["is_published"] is True
    assert res["analysis_result"]["summary_kpis"]["total_cases"] == 250


def test_resolve_published_no_valid_candidates():
    """
    Test C: Multiple published datasets exist, but none has a valid analysis.
    Verify that the helper returns None.
    """
    DatasetRepository.save_dataset("ds_pub_none_1", "Published No Analysis 1", "admin", status="published")
    DatasetRepository.save_dataset("ds_pub_none_2", "Published No Analysis 2", "admin", status="published")
    AnalysisRepository.save_analysis("ds_pub_none_2", aggregates={})

    res = _resolve_published_dataset_info()
    assert res is None


def test_resolve_published_persistent_analysis_lookup_failure(monkeypatch):
    """
    Test D: Persistent analysis lookup failure:
    Simulate PostgreSQL-enabled mode.
    Make AnalysisRepository.get_analysis() raise an exception.
    Verify that the exception propagates and no local DATA_STORE fallback is used.
    """
    import src.api

    # 1. Simulate PostgreSQL-enabled mode
    monkeypatch.setattr(src.api, "is_postgres_enabled", lambda: True)

    # 2. Mock DatasetRepository.list_datasets to return published dataset
    mock_published = [
        {"id": "pg_pub_ds", "name": "PG Published", "status": "published", "created_by": "admin", "created_at": "2026-01-01T00:00:00Z"}
    ]
    monkeypatch.setattr("src.repository.DatasetRepository.list_datasets", lambda status=None: mock_published)

    # 3. Make AnalysisRepository.get_analysis raise a database operational error
    def mock_get_analysis(ds_id):
        raise RuntimeError("PostgreSQL connection failure during analysis fetch")

    monkeypatch.setattr("src.repository.AnalysisRepository.get_analysis", mock_get_analysis)

    # 4. Verify exception propagates without being swallowed or falling back to DATA_STORE
    with pytest.raises(RuntimeError) as exc_info:
        _resolve_published_dataset_info()
    assert "PostgreSQL connection failure during analysis fetch" in str(exc_info.value)


def test_resolve_published_preserve_candidate_ordering():
    """
    Test E: Multiple valid published datasets exist.
    Verify that the first valid candidate in repository order is returned.
    """
    DatasetRepository.save_dataset("ds_pub_order_first", "Candidate 1", "admin", status="published")
    AnalysisRepository.save_analysis("ds_pub_order_first", aggregates={"summary_kpis": {"total_cases": 111}})

    DatasetRepository.save_dataset("ds_pub_order_second", "Candidate 2", "admin", status="published")
    AnalysisRepository.save_analysis("ds_pub_order_second", aggregates={"summary_kpis": {"total_cases": 222}})

    res = _resolve_published_dataset_info()
    assert res is not None
    assert res["dataset_id"] == "ds_pub_order_first"
    assert res["dataset_label"] == "Candidate 1"
    assert res["analysis_result"]["summary_kpis"]["total_cases"] == 111


# ==============================================================================
# 7. Local Repository Fallback Error-Handling Hardening Tests (Phase 2.2B-2A.2)
# ==============================================================================

def test_local_fallback_error_propagation_on_list_datasets(monkeypatch):
    """
    Test A: Local repository lookup raises an exception:
    Simulate is_postgres_enabled() == False.
    Make DatasetRepository.list_datasets() raise RuntimeError.
    Verify the exception propagates and DATA_STORE.get_published_dataset() is not called.
    """
    import src.api

    monkeypatch.setattr(src.api, "is_postgres_enabled", lambda: False)

    def mock_list_datasets(status=None):
        raise RuntimeError("Local repository list_datasets failed unexpectedly")

    monkeypatch.setattr("src.repository.DatasetRepository.list_datasets", mock_list_datasets)

    datastore_called = []
    original_get_pub = DATA_STORE.get_published_dataset
    monkeypatch.setattr(DATA_STORE, "get_published_dataset", lambda: datastore_called.append(True) or original_get_pub())

    with pytest.raises(RuntimeError) as exc_info:
        _resolve_published_dataset_info()

    assert "Local repository list_datasets failed unexpectedly" in str(exc_info.value)
    assert len(datastore_called) == 0, "DATA_STORE fallback must NOT be called on repository exception"


def test_local_fallback_error_propagation_on_get_analysis(monkeypatch):
    """
    Test B: Local analysis lookup raises an exception:
    Return at least one published candidate.
    Make AnalysisRepository.get_analysis() raise RuntimeError.
    Verify the exception propagates and no DATA_STORE fallback occurs.
    """
    import src.api

    monkeypatch.setattr(src.api, "is_postgres_enabled", lambda: False)
    DatasetRepository.save_dataset("ds_local_error_cand", "Local Error Candidate", "admin", status="published")

    def mock_get_analysis(ds_id):
        raise RuntimeError("Local analysis retrieval failed unexpectedly")

    monkeypatch.setattr("src.repository.AnalysisRepository.get_analysis", mock_get_analysis)

    datastore_called = []
    original_get_pub = DATA_STORE.get_published_dataset
    monkeypatch.setattr(DATA_STORE, "get_published_dataset", lambda: datastore_called.append(True) or original_get_pub())

    with pytest.raises(RuntimeError) as exc_info:
        _resolve_published_dataset_info()

    assert "Local analysis retrieval failed unexpectedly" in str(exc_info.value)
    assert len(datastore_called) == 0, "DATA_STORE fallback must NOT be called on analysis exception"


def test_local_fallback_genuinely_empty_repository(monkeypatch):
    """
    Test C: Local repository is genuinely empty:
    Return an empty candidate list successfully.
    Provide a valid published DATA_STORE record.
    Verify the existing DATA_STORE fallback is returned.
    """
    import src.api

    monkeypatch.setattr(src.api, "is_postgres_enabled", lambda: False)
    # Ensure local datasets are empty
    with _local_store_lock:
        _local_datasets.clear()

    # Ensure DATA_STORE has a published dataset
    DATA_STORE.registered_datasets["sample"] = {
        "dataset_id": "sample",
        "dataset_label": "Benchmark Sample Dataset",
        "is_published": True,
        "analysis_result": {
            "summary_kpis": {"total_cases": 60},
            "funnel_stages": [{"stage_id": "FIR"}],
            "bottlenecks": {}
        }
    }
    DATA_STORE.published_dataset_id = "sample"

    res = _resolve_published_dataset_info()
    assert res is not None
    assert res["dataset_id"] == "sample"
    assert res["is_published"] is True
    assert res["analysis_result"]["summary_kpis"]["total_cases"] == 60


def test_local_fallback_candidates_exist_without_valid_analysis_no_datastore_fallback(monkeypatch):
    """
    Test D: Local repository has candidates but no valid analysis:
    Return multiple published candidates with missing or empty aggregates.
    Provide a valid DATA_STORE record.
    Verify the helper returns None and does not call DATA_STORE.
    """
    import src.api

    monkeypatch.setattr(src.api, "is_postgres_enabled", lambda: False)

    DatasetRepository.save_dataset("ds_no_agg_1", "No Agg 1", "admin", status="published")
    DatasetRepository.save_dataset("ds_no_agg_2", "No Agg 2", "admin", status="published")
    AnalysisRepository.save_analysis("ds_no_agg_2", aggregates={})

    # Provide valid DATA_STORE published record
    DATA_STORE.registered_datasets["sample"] = {
        "dataset_id": "sample",
        "dataset_label": "Benchmark Sample Dataset",
        "is_published": True,
        "analysis_result": {"summary_kpis": {"total_cases": 60}}
    }
    DATA_STORE.published_dataset_id = "sample"

    datastore_called = []
    original_get_pub = DATA_STORE.get_published_dataset
    monkeypatch.setattr(DATA_STORE, "get_published_dataset", lambda: datastore_called.append(True) or original_get_pub())

    res = _resolve_published_dataset_info()
    assert res is None, "Must return None when published candidates exist but lack valid analysis"
    assert len(datastore_called) == 0, "DATA_STORE fallback must NOT be called when candidates exist"


def test_postgresql_error_propagation_on_list_datasets(monkeypatch):
    """
    Test E: PostgreSQL error behavior remains unchanged:
    Simulate PostgreSQL-enabled mode.
    Make persistent repository lookup raise an exception.
    Verify the exception propagates and DATA_STORE is not called.
    """
    import src.api

    monkeypatch.setattr(src.api, "is_postgres_enabled", lambda: True)

    def mock_list_datasets(status=None):
        raise RuntimeError("PostgreSQL connection drop during list_datasets")

    monkeypatch.setattr("src.repository.DatasetRepository.list_datasets", mock_list_datasets)

    datastore_called = []
    original_get_pub = DATA_STORE.get_published_dataset
    monkeypatch.setattr(DATA_STORE, "get_published_dataset", lambda: datastore_called.append(True) or original_get_pub())

    with pytest.raises(RuntimeError) as exc_info:
        _resolve_published_dataset_info()

    assert "PostgreSQL connection drop during list_datasets" in str(exc_info.value)
    assert len(datastore_called) == 0, "DATA_STORE fallback must NOT be called in PostgreSQL mode"


