"""
tests/test_api_dataset_lifecycle.py - Focused Unit & API Tests for Dataset Publishing Lifecycle (Phase 2.2B-2B.3).

Verifies POST /api/v1/datasets/{dataset_id}/publish and POST /api/v1/datasets/{dataset_id}/unpublish:
1. Admin-only publish and unpublish authorization.
2. Publishing an expired draft returns HTTP 410.
3. Publishing without analysis is rejected (HTTP 400).
4. Publishing with empty or invalid aggregates is rejected (HTTP 400).
5. PostgreSQL dataset absence returns 404 without in-memory fallback.
6. PostgreSQL persistence failure does not mutate DATA_STORE.
7. Successful PostgreSQL unpublish persists before compatibility-state updates.
8. Local unpublish updates _local_datasets and DATA_STORE.
9. Unpublish clears publication metadata.
10. Unpublish restores draft expiration using configured retention period.
11. Viewer listing no longer includes an unpublished dataset.
12. Viewer individual retrieval cannot access an unpublished dataset.
13. Repeated publish/unpublish behavior follows the existing API contract.
14. Existing response fields and status codes remain compatible.
"""

import os
from datetime import datetime, timezone, timedelta
from unittest.mock import patch
import pytest
from fastapi import HTTPException, Request

# Ensure isolated development/test environment without database connection
os.environ["APP_ENV"] = "test"
os.environ["ALLOW_IN_MEMORY_FALLBACK"] = "1"
os.environ.pop("DATABASE_URL", None)

from src.api import (
    app,
    Role,
    UserContext,
    DATA_STORE,
    require_role,
)
from src.repository import (
    DatasetRepository,
    AnalysisRepository,
    _local_store_lock,
    _local_datasets,
    _local_analyses,
    _local_user_active_datasets,
)


def _get_api_route(path: str, method: str = "POST"):
    """Helper to locate specific route handler endpoint function."""
    for route in app.routes:
        if getattr(route, "path", None) == path and method in getattr(route, "methods", []):
            return route.endpoint
    raise ValueError(f"Route {method} {path} not found")


@pytest.fixture(autouse=True)
def clean_in_memory_stores():
    """Resets in-memory repository dictionaries before and after each test."""
    with _local_store_lock:
        _local_user_active_datasets.clear()
        _local_datasets.clear()
        _local_analyses.clear()
    DATA_STORE.registered_datasets.clear()
    DATA_STORE.filter_cache.clear()
    DATA_STORE.published_dataset_id = None
    # Ensure benchmark sample dataset in DATA_STORE
    DATA_STORE.registered_datasets["sample"] = {
        "dataset_id": "sample",
        "dataset_label": "Benchmark Sample Dataset",
        "total_cases": 60,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "updated_by": "system",
        "is_published": True,
        "analysis_result": {"summary_kpis": {"total_cases": 60}, "funnel": {}}
    }
    yield
    with _local_store_lock:
        _local_user_active_datasets.clear()
        _local_datasets.clear()
        _local_analyses.clear()
    DATA_STORE.registered_datasets.clear()
    DATA_STORE.filter_cache.clear()
    DATA_STORE.published_dataset_id = None


# ==============================================================================
# 1. Authorization: Admin-Only Role Enforcement
# ==============================================================================

def test_admin_only_publish_and_unpublish_authorization():
    """Non-admin callers (Viewers and Analysts) are rejected with 403 Forbidden."""
    admin_checker = require_role(Role.ADMIN)

    viewer = UserContext(user_id="viewer_1", role=Role.VIEWER, auth_method="jwt")
    analyst = UserContext(user_id="analyst_1", role=Role.ANALYST, auth_method="jwt")
    admin = UserContext(user_id="admin_1", role=Role.ADMIN, auth_method="jwt")

    # Starlette Request mock for dependency testing
    req = Request({"type": "http"})

    # Viewer fails with 403
    with pytest.raises(HTTPException) as exc_v:
        admin_checker(request=req, user=viewer)
    assert exc_v.value.status_code == 403
    assert "Forbidden" in exc_v.value.detail

    # Analyst fails with 403
    with pytest.raises(HTTPException) as exc_a:
        admin_checker(request=req, user=analyst)
    assert exc_a.value.status_code == 403
    assert "Forbidden" in exc_a.value.detail

    # Admin passes without error
    passed_user = admin_checker(request=req, user=admin)
    assert passed_user.user_id == "admin_1"


# ==============================================================================
# 2. Expiration Safety: Rejection of Expired Drafts (HTTP 410)
# ==============================================================================

def test_publish_expired_draft_returns_410():
    """Publishing an expired draft is rejected with HTTP 410 Gone (cannot resurrect expired drafts)."""
    past_ts = datetime.now(timezone.utc) - timedelta(days=2)
    DatasetRepository.save_dataset(
        "ds_expired_draft",
        "Expired Draft Investigation",
        created_by="analyst_1",
        status="draft",
        expires_at=past_ts
    )
    AnalysisRepository.save_analysis(
        "ds_expired_draft",
        aggregates={"summary_kpis": {"total_cases": 45}}
    )

    publish_fn = _get_api_route("/api/v1/datasets/{dataset_id}/publish", method="POST")
    admin = UserContext(user_id="admin_1", role=Role.ADMIN, auth_method="jwt")

    with pytest.raises(HTTPException) as exc_info:
        publish_fn(dataset_id="ds_expired_draft", user=admin)

    assert exc_info.value.status_code == 410
    assert "has expired and cannot be published" in exc_info.value.detail

    # Confirm dataset remains draft and unpublished
    ds = DatasetRepository.get_dataset("ds_expired_draft")
    assert ds["status"] == "draft"


def test_publish_draft_missing_expiration_returns_410():
    """Publishing a draft with missing expires_at (None) fails closed with HTTP 410 Gone."""
    DatasetRepository.save_dataset(
        "ds_missing_exp_draft",
        "Missing Expiration Draft",
        created_by="analyst_1",
        status="draft",
        expires_at=None
    )
    from src.repository import _local_datasets, _local_store_lock
    with _local_store_lock:
        _local_datasets["ds_missing_exp_draft"]["expires_at"] = None

    AnalysisRepository.save_analysis(
        "ds_missing_exp_draft",
        aggregates={"summary_kpis": {"total_cases": 10}}
    )

    publish_fn = _get_api_route("/api/v1/datasets/{dataset_id}/publish", method="POST")
    admin = UserContext(user_id="admin_1", role=Role.ADMIN, auth_method="jwt")

    with pytest.raises(HTTPException) as exc_info:
        publish_fn(dataset_id="ds_missing_exp_draft", user=admin)

    assert exc_info.value.status_code == 410
    assert "has expired and cannot be published" in exc_info.value.detail


def test_publish_draft_malformed_expiration_returns_410():
    """Publishing a draft with malformed expires_at string fails closed with HTTP 410 Gone."""
    DatasetRepository.save_dataset(
        "ds_malformed_exp_draft",
        "Malformed Expiration Draft",
        created_by="analyst_1",
        status="draft",
        expires_at=None
    )
    from src.repository import _local_datasets, _local_store_lock
    with _local_store_lock:
        _local_datasets["ds_malformed_exp_draft"]["expires_at"] = "invalid-iso-timestamp"

    AnalysisRepository.save_analysis(
        "ds_malformed_exp_draft",
        aggregates={"summary_kpis": {"total_cases": 10}}
    )

    publish_fn = _get_api_route("/api/v1/datasets/{dataset_id}/publish", method="POST")
    admin = UserContext(user_id="admin_1", role=Role.ADMIN, auth_method="jwt")

    with pytest.raises(HTTPException) as exc_info:
        publish_fn(dataset_id="ds_malformed_exp_draft", user=admin)

    assert exc_info.value.status_code == 410
    assert "has expired and cannot be published" in exc_info.value.detail


# ==============================================================================
# 3. Analysis Validation: Rejection Without Analysis (HTTP 400)
# ==============================================================================

def test_publish_without_analysis_rejected():
    """Publishing a dataset that has no analysis results is rejected with HTTP 400."""
    future_ts = datetime.now(timezone.utc) + timedelta(days=5)
    DatasetRepository.save_dataset(
        "ds_no_analysis",
        "Dataset Without Analysis",
        created_by="analyst_1",
        status="draft",
        expires_at=future_ts
    )
    # AnalysisRepository.save_analysis is NOT called

    publish_fn = _get_api_route("/api/v1/datasets/{dataset_id}/publish", method="POST")
    admin = UserContext(user_id="admin_1", role=Role.ADMIN, auth_method="jwt")

    with pytest.raises(HTTPException) as exc_info:
        publish_fn(dataset_id="ds_no_analysis", user=admin)

    assert exc_info.value.status_code == 400
    assert "analysis results are missing" in exc_info.value.detail.lower()

    # Confirm dataset remains draft
    ds = DatasetRepository.get_dataset("ds_no_analysis")
    assert ds["status"] == "draft"


# ==============================================================================
# 4. Aggregate Validation: Rejection With Empty/Invalid Aggregates (HTTP 400)
# ==============================================================================

def test_publish_with_empty_or_invalid_aggregates_rejected():
    """Publishing a dataset with empty aggregates dict is rejected with HTTP 400."""
    future_ts = datetime.now(timezone.utc) + timedelta(days=5)
    DatasetRepository.save_dataset(
        "ds_empty_aggregates",
        "Dataset With Empty Aggregates",
        created_by="analyst_1",
        status="draft",
        expires_at=future_ts
    )
    AnalysisRepository.save_analysis(
        "ds_empty_aggregates",
        aggregates={}  # Empty dict
    )

    publish_fn = _get_api_route("/api/v1/datasets/{dataset_id}/publish", method="POST")
    admin = UserContext(user_id="admin_1", role=Role.ADMIN, auth_method="jwt")

    with pytest.raises(HTTPException) as exc_info:
        publish_fn(dataset_id="ds_empty_aggregates", user=admin)

    assert exc_info.value.status_code == 400
    assert "empty aggregates" in exc_info.value.detail.lower()

    # Confirm dataset remains draft
    ds = DatasetRepository.get_dataset("ds_empty_aggregates")
    assert ds["status"] == "draft"


# ==============================================================================
# 5. PostgreSQL Absence: Fail-Closed 404 (No In-Memory Fallback)
# ==============================================================================

def test_postgres_mode_absence_returns_404_without_in_memory_fallback():
    """In PostgreSQL mode, if dataset does not exist in repository, return 404 without falling back to DATA_STORE."""
    # Pre-register dataset only in memory
    DATA_STORE.registered_datasets["ds_ram_only"] = {
        "dataset_id": "ds_ram_only",
        "dataset_label": "RAM Only Dataset",
        "analysis_result": {"summary_kpis": {"total_cases": 10}},
        "is_published": False
    }

    with patch("src.api.is_postgres_enabled", return_value=True), \
         patch.object(DatasetRepository, "get_dataset", return_value=None):

        publish_fn = _get_api_route("/api/v1/datasets/{dataset_id}/publish", method="POST")
        admin = UserContext(user_id="admin_1", role=Role.ADMIN, auth_method="jwt")

        with pytest.raises(HTTPException) as exc_info:
            publish_fn(dataset_id="ds_ram_only", user=admin)

        assert exc_info.value.status_code == 404
        assert "not found in registered datasets" in exc_info.value.detail

        # In-memory record must NOT be published
        assert DATA_STORE.registered_datasets["ds_ram_only"]["is_published"] is False


# ==============================================================================
# 6. PostgreSQL Failure: Persistence Failure Does Not Corrupt In-Memory State
# ==============================================================================

def test_postgres_persistence_failure_does_not_mutate_datastore():
    """If repository publication fails, HTTP 500 is returned and in-memory state remains unpublished."""
    future_ts = datetime.now(timezone.utc) + timedelta(days=4)
    mock_draft = {
        "id": "ds_pg_fail",
        "name": "Failing Persistent Dataset",
        "status": "draft",
        "created_by": "analyst_1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "expires_at": future_ts.isoformat()
    }
    mock_analysis = {"aggregates": {"summary_kpis": {"total_cases": 80}}}

    DATA_STORE.registered_datasets["ds_pg_fail"] = {
        "dataset_id": "ds_pg_fail",
        "dataset_label": "Failing Persistent Dataset",
        "analysis_result": {"summary_kpis": {"total_cases": 80}},
        "is_published": False
    }

    with patch("src.api.is_postgres_enabled", return_value=True), \
         patch.object(DatasetRepository, "get_dataset", return_value=mock_draft), \
         patch.object(AnalysisRepository, "get_analysis", return_value=mock_analysis), \
         patch.object(DatasetRepository, "publish_dataset", return_value=False):

        publish_fn = _get_api_route("/api/v1/datasets/{dataset_id}/publish", method="POST")
        admin = UserContext(user_id="admin_1", role=Role.ADMIN, auth_method="jwt")

        with pytest.raises(HTTPException) as exc_info:
            publish_fn(dataset_id="ds_pg_fail", user=admin)

        assert exc_info.value.status_code == 500
        assert "Failed to publish dataset" in exc_info.value.detail

        # In-memory state remains False
        assert DATA_STORE.registered_datasets["ds_pg_fail"]["is_published"] is False


# ==============================================================================
# 7. Unpublish Persistence Order: Repository Persists Before In-Memory State
# ==============================================================================

def test_postgres_unpublish_persists_before_compatibility_state_updates():
    """Unpublish writes to repository before mutating DATA_STORE in-memory state."""
    mock_pub = {
        "id": "ds_pg_unpub",
        "name": "Persistent Published Dataset",
        "status": "published",
        "created_by": "analyst_1",
        "published_by": "admin_1",
        "published_at": datetime.now(timezone.utc).isoformat(),
        "expires_at": None
    }
    DATA_STORE.registered_datasets["ds_pg_unpub"] = {
        "dataset_id": "ds_pg_unpub",
        "dataset_label": "Persistent Published Dataset",
        "is_published": True
    }
    DATA_STORE.published_dataset_id = "ds_pg_unpub"

    events = []

    def mock_repo_unpublish(dataset_id, retention_days=None, cur=None, get_cursor_fn=None):
        # Assert in-memory state is still True when repo unpublish runs
        assert DATA_STORE.registered_datasets["ds_pg_unpub"]["is_published"] is True
        events.append(("repo_unpublish", dataset_id))
        return True

    with patch("src.api.is_postgres_enabled", return_value=True), \
         patch.object(DatasetRepository, "get_dataset", return_value=mock_pub), \
         patch.object(DatasetRepository, "unpublish_dataset", side_effect=mock_repo_unpublish):

        unpublish_fn = _get_api_route("/api/v1/datasets/{dataset_id}/unpublish", method="POST")
        admin = UserContext(user_id="admin_1", role=Role.ADMIN, auth_method="jwt")

        res = unpublish_fn(dataset_id="ds_pg_unpub", user=admin)
        assert res["status"] == "success"
        assert res["is_published"] is False
        assert ("repo_unpublish", "ds_pg_unpub") in events
        assert DATA_STORE.registered_datasets["ds_pg_unpub"]["is_published"] is False


# ==============================================================================
# 8. Local Unpublish Parity: Updates _local_datasets and DATA_STORE
# ==============================================================================

def test_local_unpublish_updates_local_datasets_and_datastore():
    """In local mode, unpublish updates both _local_datasets and DATA_STORE, resolving the split-brain bug."""
    DatasetRepository.save_dataset(
        "ds_local_unpub",
        "Local Dataset",
        created_by="analyst_1",
        status="published"
    )
    DatasetRepository.publish_dataset("ds_local_unpub", published_by="admin_1")
    AnalysisRepository.save_analysis("ds_local_unpub", aggregates={"summary_kpis": {"total_cases": 25}})

    DATA_STORE.registered_datasets["ds_local_unpub"] = {
        "dataset_id": "ds_local_unpub",
        "dataset_label": "Local Dataset",
        "analysis_result": {"summary_kpis": {"total_cases": 25}},
        "is_published": True
    }
    DATA_STORE.published_dataset_id = "ds_local_unpub"

    unpublish_fn = _get_api_route("/api/v1/datasets/{dataset_id}/unpublish", method="POST")
    admin = UserContext(user_id="admin_1", role=Role.ADMIN, auth_method="jwt")

    res = unpublish_fn(dataset_id="ds_local_unpub", user=admin)
    assert res["status"] == "success"
    assert res["is_published"] is False

    # 1. Authoritative _local_datasets is reverted to draft
    assert _local_datasets["ds_local_unpub"]["status"] == "draft"

    # 2. DATA_STORE is synchronized to False
    assert DATA_STORE.registered_datasets["ds_local_unpub"]["is_published"] is False


# ==============================================================================
# 9. Metadata Clearing: Unpublish Clears published_by and published_at
# ==============================================================================

def test_unpublish_clears_publication_metadata():
    """Unpublishing clears published_by and published_at in both repository and DATA_STORE."""
    DatasetRepository.save_dataset(
        "ds_meta_clear",
        "Metadata Clearing Test",
        created_by="analyst_1",
        status="published"
    )
    DatasetRepository.publish_dataset("ds_meta_clear", published_by="admin_author")
    AnalysisRepository.save_analysis("ds_meta_clear", aggregates={"summary_kpis": {"total_cases": 30}})

    DATA_STORE.registered_datasets["ds_meta_clear"] = {
        "dataset_id": "ds_meta_clear",
        "dataset_label": "Metadata Clearing Test",
        "analysis_result": {"summary_kpis": {"total_cases": 30}},
        "published_by": "admin_author",
        "published_at": datetime.now(timezone.utc).isoformat(),
        "is_published": True
    }

    unpublish_fn = _get_api_route("/api/v1/datasets/{dataset_id}/unpublish", method="POST")
    admin = UserContext(user_id="admin_1", role=Role.ADMIN, auth_method="jwt")

    unpublish_fn(dataset_id="ds_meta_clear", user=admin)

    # Repository metadata cleared
    assert _local_datasets["ds_meta_clear"]["published_by"] is None
    assert _local_datasets["ds_meta_clear"]["published_at"] is None

    # DATA_STORE metadata cleared
    assert DATA_STORE.registered_datasets["ds_meta_clear"]["published_by"] is None
    assert DATA_STORE.registered_datasets["ds_meta_clear"]["published_at"] is None


# ==============================================================================
# 10. Expiration Restoration: Restores Draft Expiration on Unpublish
# ==============================================================================

def test_unpublish_restores_draft_expiration_using_retention_period():
    """Unpublishing sets a valid future expires_at timestamp based on the 7-day retention period."""
    DatasetRepository.save_dataset(
        "ds_retention_test",
        "Retention Restoration Test",
        created_by="analyst_1",
        status="published"
    )
    DatasetRepository.publish_dataset("ds_retention_test", published_by="admin_1")
    AnalysisRepository.save_analysis("ds_retention_test", aggregates={"summary_kpis": {"total_cases": 15}})

    # While published, expires_at is None
    assert _local_datasets["ds_retention_test"]["expires_at"] is None

    unpublish_fn = _get_api_route("/api/v1/datasets/{dataset_id}/unpublish", method="POST")
    admin = UserContext(user_id="admin_1", role=Role.ADMIN, auth_method="jwt")

    unpublish_fn(dataset_id="ds_retention_test", user=admin)

    # Repository expires_at restored
    restored_repo_exp = _local_datasets["ds_retention_test"]["expires_at"]
    assert restored_repo_exp is not None
    exp_dt = datetime.fromisoformat(restored_repo_exp)
    now_utc = datetime.now(timezone.utc)
    # Check that expiration is between 6 and 8 days in the future (default 7 days)
    diff_days = (exp_dt - now_utc).total_seconds() / 86400.0
    assert 6.0 <= diff_days <= 8.0

    # DATA_STORE expires_at restored
    restored_ds_exp = DATA_STORE.registered_datasets["ds_retention_test"].get("expires_at")
    assert restored_ds_exp is not None


# ==============================================================================
# 11. Viewer Listing Revocation: Unpublished Dataset Removed from Viewer List
# ==============================================================================

def test_viewer_listing_no_longer_includes_unpublished_dataset():
    """After unpublishing, Viewers calling GET /api/v1/datasets no longer see the dataset in listing."""
    DatasetRepository.save_dataset(
        "ds_list_revoke",
        "List Revocation Dataset",
        created_by="analyst_1",
        status="published"
    )
    DatasetRepository.publish_dataset("ds_list_revoke", published_by="admin_1")
    AnalysisRepository.save_analysis("ds_list_revoke", aggregates={"summary_kpis": {"total_cases": 55}})

    list_fn = _get_api_route("/api/v1/datasets", method="GET")
    unpublish_fn = _get_api_route("/api/v1/datasets/{dataset_id}/unpublish", method="POST")

    viewer = UserContext(user_id="viewer_1", role=Role.VIEWER, auth_method="jwt")
    admin = UserContext(user_id="admin_1", role=Role.ADMIN, auth_method="jwt")

    # 1. While published: Viewer sees it
    res_before = list_fn(user=viewer)
    assert any(d["dataset_id"] == "ds_list_revoke" for d in res_before["datasets"])

    # 2. Admin unpublishes
    unpublish_fn(dataset_id="ds_list_revoke", user=admin)

    # 3. After unpublish: Viewer does NOT see it
    res_after = list_fn(user=viewer)
    assert not any(d["dataset_id"] == "ds_list_revoke" for d in res_after["datasets"])


# ==============================================================================
# 12. Viewer Retrieval Revocation: Unpublished Dataset Returns 403 to Viewer
# ==============================================================================

def test_viewer_retrieval_cannot_access_unpublished_dataset():
    """After unpublishing, Viewers calling GET /api/v1/datasets/{id} receive 403 Forbidden."""
    DatasetRepository.save_dataset(
        "ds_get_revoke",
        "Get Revocation Dataset",
        created_by="analyst_1",
        status="published"
    )
    DatasetRepository.publish_dataset("ds_get_revoke", published_by="admin_1")
    AnalysisRepository.save_analysis("ds_get_revoke", aggregates={"summary_kpis": {"total_cases": 60}})

    get_fn = _get_api_route("/api/v1/datasets/{dataset_id}", method="GET")
    unpublish_fn = _get_api_route("/api/v1/datasets/{dataset_id}/unpublish", method="POST")

    viewer = UserContext(user_id="viewer_1", role=Role.VIEWER, auth_method="jwt")
    admin = UserContext(user_id="admin_1", role=Role.ADMIN, auth_method="jwt")

    # 1. While published: Viewer retrieves it successfully
    res_before = get_fn(dataset_id="ds_get_revoke", user=viewer)
    assert res_before["status"] == "success"
    assert res_before["dataset_id"] == "ds_get_revoke"

    # 2. Admin unpublishes
    unpublish_fn(dataset_id="ds_get_revoke", user=admin)

    # 3. After unpublish: Viewer is denied 403 Forbidden
    with pytest.raises(HTTPException) as exc_info:
        get_fn(dataset_id="ds_get_revoke", user=viewer)
    assert exc_info.value.status_code == 403
    assert "Forbidden" in exc_info.value.detail


# ==============================================================================
# 13. Repeated Lifecycle Transitions: State Determinism
# ==============================================================================

def test_repeated_publish_unpublish_lifecycle():
    """Publish -> Unpublish -> Publish transitions follow deterministic state without corruption."""
    future_ts = datetime.now(timezone.utc) + timedelta(days=5)
    DatasetRepository.save_dataset(
        "ds_lifecycle_repeat",
        "Lifecycle Repeat Dataset",
        created_by="analyst_1",
        status="draft",
        expires_at=future_ts
    )
    AnalysisRepository.save_analysis("ds_lifecycle_repeat", aggregates={"summary_kpis": {"total_cases": 70}})

    publish_fn = _get_api_route("/api/v1/datasets/{dataset_id}/publish", method="POST")
    unpublish_fn = _get_api_route("/api/v1/datasets/{dataset_id}/unpublish", method="POST")
    admin = UserContext(user_id="admin_1", role=Role.ADMIN, auth_method="jwt")

    # 1. Publish draft -> published
    res_pub1 = publish_fn(dataset_id="ds_lifecycle_repeat", user=admin)
    assert res_pub1["is_published"] is True
    assert _local_datasets["ds_lifecycle_repeat"]["status"] == "published"
    assert _local_datasets["ds_lifecycle_repeat"]["expires_at"] is None

    # 2. Repeated publish is idempotent
    res_pub2 = publish_fn(dataset_id="ds_lifecycle_repeat", user=admin)
    assert res_pub2["is_published"] is True

    # 3. Unpublish -> draft
    res_unpub1 = unpublish_fn(dataset_id="ds_lifecycle_repeat", user=admin)
    assert res_unpub1["is_published"] is False
    assert _local_datasets["ds_lifecycle_repeat"]["status"] == "draft"
    assert _local_datasets["ds_lifecycle_repeat"]["expires_at"] is not None

    # 4. Repeated unpublish is idempotent
    res_unpub2 = unpublish_fn(dataset_id="ds_lifecycle_repeat", user=admin)
    assert res_unpub2["is_published"] is False

    # 5. Re-publish restored draft -> published
    res_pub3 = publish_fn(dataset_id="ds_lifecycle_repeat", user=admin)
    assert res_pub3["is_published"] is True
    assert _local_datasets["ds_lifecycle_repeat"]["status"] == "published"
    assert _local_datasets["ds_lifecycle_repeat"]["expires_at"] is None


# ==============================================================================
# 14. Response Contract & Status Code Compatibility
# ==============================================================================

def test_response_contracts_and_status_codes_compatibility():
    """Verifies that response schemas and status codes preserve existing API contracts."""
    future_ts = datetime.now(timezone.utc) + timedelta(days=5)
    DatasetRepository.save_dataset(
        "ds_contract_check",
        "Contract Verification Dataset",
        created_by="analyst_1",
        status="draft",
        expires_at=future_ts
    )
    AnalysisRepository.save_analysis("ds_contract_check", aggregates={"summary_kpis": {"total_cases": 99}})

    publish_fn = _get_api_route("/api/v1/datasets/{dataset_id}/publish", method="POST")
    unpublish_fn = _get_api_route("/api/v1/datasets/{dataset_id}/unpublish", method="POST")
    admin = UserContext(user_id="admin_chief", role=Role.ADMIN, auth_method="jwt")

    # Publish contract
    pub_res = publish_fn(dataset_id="ds_contract_check", user=admin)
    assert pub_res["status"] == "success"
    assert pub_res["dataset_id"] == "ds_contract_check"
    assert pub_res["dataset_label"] == "Contract Verification Dataset"
    assert pub_res["is_published"] is True
    assert "successfully approved and published" in pub_res["message"]

    # Unpublish contract
    unpub_res = unpublish_fn(dataset_id="ds_contract_check", user=admin)
    assert unpub_res["status"] == "success"
    assert unpub_res["dataset_id"] == "ds_contract_check"
    assert unpub_res["is_published"] is False
    assert "publication revoked" in unpub_res["message"]
