"""
tests/test_api_datasets_ownership.py - Comprehensive Unit & API Tests for Dataset Listing Ownership (Phase 2.2B-2B.1).

Verifies GET /api/v1/datasets:
1. Analyst sees their own draft.
2. Analyst cannot see another Analyst's draft.
3. Admin sees drafts from multiple users.
4. Viewer sees published datasets only.
5. Expired drafts are excluded for all roles.
6. Active dataset indicators are user-specific.
7. Two users can have different active datasets.
8. Sample active state.
9. Explicitly-cleared active state.
10. PostgreSQL repository behavior using mocks.
11. Local fallback behavior using mocks.
12. Ownership checks use created_by, not updated_by.
"""

import os
from datetime import datetime, timezone, timedelta
from unittest.mock import patch
import pytest
from fastapi import HTTPException

# Ensure isolated development/test environment without database connection
os.environ["APP_ENV"] = "test"
os.environ["ALLOW_IN_MEMORY_FALLBACK"] = "1"
os.environ.pop("DATABASE_URL", None)

from src.api import (
    app,
    Role,
    UserContext,
    DATA_STORE,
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


@pytest.fixture(autouse=True)
def clean_in_memory_stores():
    """Resets in-memory repository dictionaries before and after each test."""
    with _local_store_lock:
        _local_user_active_datasets.clear()
        _local_datasets.clear()
        _local_analyses.clear()
    DATA_STORE.filter_cache.clear()
    # Ensure default sample dataset in DATA_STORE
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
    DATA_STORE.filter_cache.clear()


# ==============================================================================
# 1. Analyst Draft Visibility Tests
# ==============================================================================

def test_analyst_sees_own_unexpired_draft():
    """Analyst sees published datasets and their own unexpired draft in GET /api/v1/datasets."""
    future_ts = datetime.now(timezone.utc) + timedelta(days=2)
    DatasetRepository.save_dataset(
        dataset_id="ds_analyst_own",
        name="Analyst 1 Draft",
        created_by="user_analyst_1",
        status="draft",
        expires_at=future_ts
    )
    AnalysisRepository.save_analysis(
        "ds_analyst_own",
        aggregates={"summary_kpis": {"total_cases": 42}, "bottlenecks": {}}
    )

    list_fn = _get_api_route("/api/v1/datasets", method="GET")
    analyst_user = UserContext(user_id="user_analyst_1", role=Role.ANALYST, auth_method="jwt")

    res = list_fn(user=analyst_user)
    assert res["status"] == "success"
    listed_ids = [d["dataset_id"] for d in res["datasets"]]
    assert "ds_analyst_own" in listed_ids
    item = next(d for d in res["datasets"] if d["dataset_id"] == "ds_analyst_own")
    assert item["dataset_label"] == "Analyst 1 Draft"
    assert item["total_cases"] == 42
    assert item["is_published"] is False


def test_analyst_cannot_see_another_analysts_draft():
    """Analyst cannot see another Analyst's draft in GET /api/v1/datasets."""
    future_ts = datetime.now(timezone.utc) + timedelta(days=2)
    DatasetRepository.save_dataset(
        dataset_id="ds_analyst_private",
        name="Analyst 1 Private Draft",
        created_by="user_analyst_1",
        status="draft",
        expires_at=future_ts
    )
    AnalysisRepository.save_analysis(
        "ds_analyst_private",
        aggregates={"summary_kpis": {"total_cases": 100}}
    )

    list_fn = _get_api_route("/api/v1/datasets", method="GET")
    analyst_user_2 = UserContext(user_id="user_analyst_2", role=Role.ANALYST, auth_method="jwt")

    res = list_fn(user=analyst_user_2)
    assert res["status"] == "success"
    listed_ids = [d["dataset_id"] for d in res["datasets"]]
    assert "ds_analyst_private" not in listed_ids, "Private draft of Analyst 1 must NOT appear in Analyst 2 listing"


# ==============================================================================
# 2. Admin Visibility Across Multiple Users
# ==============================================================================

def test_admin_sees_drafts_from_multiple_users():
    """Admin sees drafts created by multiple different users in GET /api/v1/datasets."""
    future_ts = datetime.now(timezone.utc) + timedelta(days=2)
    DatasetRepository.save_dataset("ds_user_a", "Draft User A", "analyst_a", status="draft", expires_at=future_ts)
    AnalysisRepository.save_analysis("ds_user_a", aggregates={"summary_kpis": {"total_cases": 10}})

    DatasetRepository.save_dataset("ds_user_b", "Draft User B", "analyst_b", status="draft", expires_at=future_ts)
    AnalysisRepository.save_analysis("ds_user_b", aggregates={"summary_kpis": {"total_cases": 20}})

    list_fn = _get_api_route("/api/v1/datasets", method="GET")
    admin_user = UserContext(user_id="user_admin", role=Role.ADMIN, auth_method="jwt")

    res = list_fn(user=admin_user)
    assert res["status"] == "success"
    listed_ids = [d["dataset_id"] for d in res["datasets"]]
    assert "ds_user_a" in listed_ids
    assert "ds_user_b" in listed_ids


# ==============================================================================
# 3. Viewer Visibility Tests
# ==============================================================================

def test_viewer_sees_published_datasets_only():
    """Viewer sees approved and published datasets only; drafts are strictly omitted."""
    future_ts = datetime.now(timezone.utc) + timedelta(days=2)
    DatasetRepository.save_dataset("ds_pub_for_viewer", "Published Dataset", "admin", status="published")
    AnalysisRepository.save_analysis("ds_pub_for_viewer", aggregates={"summary_kpis": {"total_cases": 80}})

    DatasetRepository.save_dataset("ds_draft_hidden", "Draft Hidden", "analyst", status="draft", expires_at=future_ts)
    AnalysisRepository.save_analysis("ds_draft_hidden", aggregates={"summary_kpis": {"total_cases": 40}})

    list_fn = _get_api_route("/api/v1/datasets", method="GET")
    viewer_user = UserContext(user_id="user_viewer", role=Role.VIEWER, auth_method="jwt")

    res = list_fn(user=viewer_user)
    assert res["status"] == "success"
    listed_ids = [d["dataset_id"] for d in res["datasets"]]
    assert "ds_pub_for_viewer" in listed_ids
    assert "ds_draft_hidden" not in listed_ids


# ==============================================================================
# 4. Expired Drafts Excluded for All Roles
# ==============================================================================

def test_expired_drafts_excluded_for_all_roles():
    """Expired drafts are strictly excluded from GET /api/v1/datasets for every role."""
    past_ts = datetime.now(timezone.utc) - timedelta(hours=2)
    DatasetRepository.save_dataset(
        "ds_expired_draft",
        "Expired Draft",
        "user_owner",
        status="draft",
        expires_at=past_ts
    )
    AnalysisRepository.save_analysis("ds_expired_draft", aggregates={"summary_kpis": {"total_cases": 50}})

    list_fn = _get_api_route("/api/v1/datasets", method="GET")

    roles_to_test = [
        UserContext(user_id="user_viewer", role=Role.VIEWER, auth_method="jwt"),
        UserContext(user_id="user_owner", role=Role.ANALYST, auth_method="jwt"),
        UserContext(user_id="other_analyst", role=Role.ANALYST, auth_method="jwt"),
        UserContext(user_id="admin_user", role=Role.ADMIN, auth_method="jwt"),
    ]

    for user in roles_to_test:
        res = list_fn(user=user)
        listed_ids = [d["dataset_id"] for d in res["datasets"]]
        assert "ds_expired_draft" not in listed_ids, f"Expired draft must NOT be listed for {user.role}"


# ==============================================================================
# 5. User-Specific Active Indicators & Isolation
# ==============================================================================

def test_active_dataset_indicators_are_user_specific():
    """Active dataset indicator (is_active) is calculated strictly against the requesting user's active state."""
    DatasetRepository.save_dataset("ds_item_1", "Item 1", "creator", status="published")
    AnalysisRepository.save_analysis("ds_item_1", aggregates={"summary_kpis": {"total_cases": 15}})

    DatasetRepository.save_dataset("ds_item_2", "Item 2", "creator", status="published")
    AnalysisRepository.save_analysis("ds_item_2", aggregates={"summary_kpis": {"total_cases": 25}})

    user = UserContext(user_id="user_active_check", role=Role.ANALYST, auth_method="jwt")
    UserActiveDatasetRepository.set_active("user_active_check", "ds_item_1")

    # Global DATA_STORE pointer intentionally set to a different dataset to verify it is NOT used
    DATA_STORE.active_dataset_id = "ds_item_2"

    list_fn = _get_api_route("/api/v1/datasets", method="GET")
    res = list_fn(user=user)

    assert res["active_dataset_id"] == "ds_item_1"
    item_1 = next(d for d in res["datasets"] if d["dataset_id"] == "ds_item_1")
    item_2 = next(d for d in res["datasets"] if d["dataset_id"] == "ds_item_2")
    assert item_1["is_active"] is True
    assert item_2["is_active"] is False


def test_two_users_can_have_different_active_datasets():
    """Two users querying GET /api/v1/datasets observe independent active_dataset_id and is_active flags."""
    DatasetRepository.save_dataset("ds_alpha", "Alpha", "creator", status="published")
    AnalysisRepository.save_analysis("ds_alpha", aggregates={"summary_kpis": {"total_cases": 10}})

    DatasetRepository.save_dataset("ds_beta", "Beta", "creator", status="published")
    AnalysisRepository.save_analysis("ds_beta", aggregates={"summary_kpis": {"total_cases": 20}})

    user_a = UserContext(user_id="user_iso_a", role=Role.ANALYST, auth_method="jwt")
    user_b = UserContext(user_id="user_iso_b", role=Role.ANALYST, auth_method="jwt")

    UserActiveDatasetRepository.set_active("user_iso_a", "ds_alpha")
    UserActiveDatasetRepository.set_active("user_iso_b", "ds_beta")

    list_fn = _get_api_route("/api/v1/datasets", method="GET")

    # User A listing
    res_a = list_fn(user=user_a)
    assert res_a["active_dataset_id"] == "ds_alpha"
    alpha_a = next(d for d in res_a["datasets"] if d["dataset_id"] == "ds_alpha")
    beta_a = next(d for d in res_a["datasets"] if d["dataset_id"] == "ds_beta")
    assert alpha_a["is_active"] is True
    assert beta_a["is_active"] is False

    # User B listing
    res_b = list_fn(user=user_b)
    assert res_b["active_dataset_id"] == "ds_beta"
    alpha_b = next(d for d in res_b["datasets"] if d["dataset_id"] == "ds_alpha")
    beta_b = next(d for d in res_b["datasets"] if d["dataset_id"] == "ds_beta")
    assert alpha_b["is_active"] is False
    assert beta_b["is_active"] is True


def test_sample_active_state_in_listing():
    """When user selects sample, active_dataset_id is 'sample' and sample dataset has is_active=True."""
    user = UserContext(user_id="user_sample_eval", role=Role.ANALYST, auth_method="jwt")
    UserActiveDatasetRepository.set_sample("user_sample_eval")

    list_fn = _get_api_route("/api/v1/datasets", method="GET")
    res = list_fn(user=user)

    assert res["active_dataset_id"] == "sample"
    sample_item = next(d for d in res["datasets"] if d["dataset_id"] == "sample")
    assert sample_item["is_active"] is True


def test_explicitly_cleared_active_state_in_listing():
    """When user explicitly clears active selection, active_dataset_id is None and all is_active are False."""
    DatasetRepository.save_dataset("ds_cleared_test", "Cleared Test", "creator", status="published")
    AnalysisRepository.save_analysis("ds_cleared_test", aggregates={"summary_kpis": {"total_cases": 10}})

    user = UserContext(user_id="user_cleared_eval", role=Role.ANALYST, auth_method="jwt")
    UserActiveDatasetRepository.clear_active("user_cleared_eval")

    list_fn = _get_api_route("/api/v1/datasets", method="GET")
    res = list_fn(user=user)

    assert res["active_dataset_id"] is None
    for item in res["datasets"]:
        assert item["is_active"] is False


# ==============================================================================
# 6. Edge-Case 1: Stale Active Selection Parity Tests
# ==============================================================================

def test_stale_active_selection_returns_none_on_same_turn_and_resolves_published_next():
    """
    1. A stale active selection is detected (e.g. dataset deleted or expired).
    2. The user's active state is reset to initial via reset_to_initial.
    3. The current listing request returns active_dataset_id = None and no dataset marked is_active.
    4. The next listing request resolves the published default.
    """
    past_ts = datetime.now(timezone.utc) - timedelta(hours=1)
    DatasetRepository.save_dataset(
        "ds_stale_target",
        "Stale Target",
        "user_stale_test",
        status="draft",
        expires_at=past_ts
    )
    AnalysisRepository.save_analysis("ds_stale_target", aggregates={"summary_kpis": {"total_cases": 10}})

    DatasetRepository.save_dataset("ds_published_fallback", "Published Fallback", "admin", status="published")
    AnalysisRepository.save_analysis("ds_published_fallback", aggregates={"summary_kpis": {"total_cases": 100}})

    user = UserContext(user_id="user_stale_test", role=Role.ANALYST, auth_method="jwt")
    UserActiveDatasetRepository.set_active("user_stale_test", "ds_stale_target")

    list_fn = _get_api_route("/api/v1/datasets", method="GET")

    # Turn 1: Stale selection detected -> resets state and returns active_dataset_id = None
    res_1 = list_fn(user=user)
    assert res_1["status"] == "success"
    assert res_1["active_dataset_id"] is None, "Turn 1 must return active_dataset_id = None on stale reset"
    for d in res_1["datasets"]:
        assert d["is_active"] is False, "No dataset can have is_active=True on Turn 1 stale reset"

    # Verify user state was reset in repository
    rec_after = UserActiveDatasetRepository.get_active("user_stale_test")
    assert rec_after is not None
    assert rec_after.active_dataset_id is None
    assert rec_after.is_sample is False
    assert rec_after.explicitly_cleared is False

    # Turn 2: Subsequent request in initial unselected state -> resolves published default
    res_2 = list_fn(user=user)
    assert res_2["status"] == "success"
    assert res_2["active_dataset_id"] == "ds_published_fallback"
    fallback_item = next(d for d in res_2["datasets"] if d["dataset_id"] == "ds_published_fallback")
    assert fallback_item["is_active"] is True


# ==============================================================================
# 7. Edge-Case 2: Sample Dataset Parity Tests
# ==============================================================================

def test_registered_published_sample_appears_in_postgres_mode_listing():
    """A registered, published sample dataset appears in PostgreSQL-mode listing."""
    mock_datasets = [
        {
            "id": "pg_only_ds",
            "name": "Postgres Dataset",
            "status": "published",
            "created_by": "admin",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "published_at": datetime.now(timezone.utc).isoformat(),
            "published_by": "admin",
            "expires_at": None
        }
    ]

    with patch("src.api.is_postgres_enabled", return_value=True), \
         patch.object(UserActiveDatasetRepository, "get_active", return_value=None), \
         patch.object(DatasetRepository, "list_datasets", return_value=mock_datasets), \
         patch.object(AnalysisRepository, "get_analysis", return_value={"aggregates": {"summary_kpis": {"total_cases": 500}}}):

        list_fn = _get_api_route("/api/v1/datasets", method="GET")
        user = UserContext(user_id="user_pg_viewer", role=Role.VIEWER, auth_method="jwt")

        res = list_fn(user=user)
        assert res["status"] == "success"
        listed_ids = [d["dataset_id"] for d in res["datasets"]]
        assert "pg_only_ds" in listed_ids
        assert "sample" in listed_ids, "Registered, published sample must appear in PostgreSQL mode listing"


def test_active_sample_has_matching_listing_entry_with_is_active_true_in_postgres_mode():
    """When sample is active in PostgreSQL mode, active_dataset_id is 'sample' and sample has is_active=True."""
    mock_datasets = [
        {
            "id": "pg_ds",
            "name": "Postgres Dataset",
            "status": "published",
            "created_by": "admin",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "published_at": datetime.now(timezone.utc).isoformat(),
            "published_by": "admin",
            "expires_at": None
        }
    ]
    from src.repository import UserActiveDatasetRecord
    sample_rec = UserActiveDatasetRecord(
        user_id="user_pg_sample",
        active_dataset_id=None,
        is_sample=True,
        explicitly_cleared=False,
        updated_at=datetime.now(timezone.utc)
    )

    with patch("src.api.is_postgres_enabled", return_value=True), \
         patch.object(UserActiveDatasetRepository, "get_active", return_value=sample_rec), \
         patch.object(DatasetRepository, "list_datasets", return_value=mock_datasets), \
         patch.object(AnalysisRepository, "get_analysis", return_value={"aggregates": {"summary_kpis": {"total_cases": 100}}}):

        list_fn = _get_api_route("/api/v1/datasets", method="GET")
        user = UserContext(user_id="user_pg_sample", role=Role.ANALYST, auth_method="jwt")

        res = list_fn(user=user)
        assert res["status"] == "success"
        assert res["active_dataset_id"] == "sample"
        sample_item = next((d for d in res["datasets"] if d["dataset_id"] == "sample"), None)
        assert sample_item is not None
        assert sample_item["is_active"] is True


def test_sample_is_not_duplicated_when_already_returned_by_repository():
    """If repository already returned a dataset with id 'sample', it is not duplicated."""
    repo_datasets = [
        {
            "id": "sample",
            "name": "Repo Defined Sample",
            "status": "published",
            "created_by": "repo_admin",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "published_at": datetime.now(timezone.utc).isoformat(),
            "published_by": "repo_admin",
            "expires_at": None
        }
    ]

    with patch.object(DatasetRepository, "list_datasets", return_value=repo_datasets), \
         patch.object(AnalysisRepository, "get_analysis", return_value={"aggregates": {"summary_kpis": {"total_cases": 70}}}):

        list_fn = _get_api_route("/api/v1/datasets", method="GET")
        user = UserContext(user_id="user_test", role=Role.VIEWER, auth_method="jwt")

        res = list_fn(user=user)
        sample_entries = [d for d in res["datasets"] if d["dataset_id"] == "sample"]
        assert len(sample_entries) == 1
        assert sample_entries[0]["dataset_label"] == "Repo Defined Sample"


def test_unregistered_or_unpublished_sample_is_not_added():
    """If sample is unregistered or unpublished in DATA_STORE, it is not added to listing."""
    # 1. Unregistered: pop sample from registered_datasets
    DATA_STORE.registered_datasets.pop("sample", None)

    list_fn = _get_api_route("/api/v1/datasets", method="GET")
    user = UserContext(user_id="user_test", role=Role.VIEWER, auth_method="jwt")

    res_1 = list_fn(user=user)
    assert not any(d["dataset_id"] == "sample" for d in res_1["datasets"])

    # 2. Unpublished: register sample with is_published = False
    DATA_STORE.registered_datasets["sample"] = {
        "dataset_id": "sample",
        "dataset_label": "Unpublished Sample",
        "is_published": False,
        "total_cases": 10
    }

    res_2 = list_fn(user=user)
    assert not any(d["dataset_id"] == "sample" for d in res_2["datasets"])


# ==============================================================================
# 8. Repository Modes & Ownership Field Authority
# ==============================================================================

def test_postgres_repository_behavior_using_mocks():
    """In PostgreSQL mode, DatasetRepository.list_datasets is queried and local DATA_STORE candidates (except sample) are not used."""
    mock_datasets = [
        {
            "id": "pg_published_ds",
            "name": "Postgres Published",
            "status": "published",
            "created_by": "admin",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "published_at": datetime.now(timezone.utc).isoformat(),
            "published_by": "admin",
            "expires_at": None
        }
    ]

    # Add an arbitrary local non-sample dataset to verify it is NOT included in Postgres mode
    DATA_STORE.registered_datasets["local_extra_ds"] = {
        "dataset_id": "local_extra_ds",
        "dataset_label": "Local Extra",
        "total_cases": 15,
        "is_published": True
    }

    with patch("src.api.is_postgres_enabled", return_value=True), \
         patch.object(UserActiveDatasetRepository, "get_active", return_value=None), \
         patch.object(DatasetRepository, "list_datasets", return_value=mock_datasets), \
         patch.object(AnalysisRepository, "get_analysis", return_value={"aggregates": {"summary_kpis": {"total_cases": 500}}}):

        list_fn = _get_api_route("/api/v1/datasets", method="GET")
        user = UserContext(user_id="user_any", role=Role.ANALYST, auth_method="jwt")

        res = list_fn(user=user)
        assert res["status"] == "success"
        listed_ids = [d["dataset_id"] for d in res["datasets"]]
        assert "pg_published_ds" in listed_ids
        assert "local_extra_ds" not in listed_ids, "Arbitrary local datasets must not be added in Postgres mode"


def test_local_fallback_behavior_using_mocks():
    """In local fallback mode, datasets registered in DATA_STORE are discoverable."""
    DATA_STORE.registered_datasets["local_mock_ds"] = {
        "dataset_id": "local_mock_ds",
        "dataset_label": "Local Fallback Dataset",
        "total_cases": 35,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "updated_by": "local_user",
        "is_published": True,
        "analysis_result": {"summary_kpis": {"total_cases": 35}}
    }

    list_fn = _get_api_route("/api/v1/datasets", method="GET")
    user = UserContext(user_id="user_local", role=Role.VIEWER, auth_method="jwt")

    res = list_fn(user=user)
    assert res["status"] == "success"
    assert any(d["dataset_id"] == "local_mock_ds" for d in res["datasets"])


def test_ownership_checks_use_created_by_not_updated_by():
    """
    Verifies that ownership checks strictly evaluate created_by, not updated_by.
    If updated_by was changed to Analyst 2, Analyst 2 still CANNOT see Analyst 1's draft,
    and Analyst 1 CAN see their own draft.
    """
    future_ts = datetime.now(timezone.utc) + timedelta(days=2)
    DatasetRepository.save_dataset(
        "ds_ownership_check",
        "Ownership Authority Test",
        created_by="analyst_1",
        status="draft",
        expires_at=future_ts
    )
    AnalysisRepository.save_analysis("ds_ownership_check", aggregates={"summary_kpis": {"total_cases": 15}})

    # Simulate updated_by being set to analyst_2 in local store
    _local_datasets["ds_ownership_check"]["updated_by"] = "analyst_2"

    list_fn = _get_api_route("/api/v1/datasets", method="GET")

    user_creator = UserContext(user_id="analyst_1", role=Role.ANALYST, auth_method="jwt")
    user_updater = UserContext(user_id="analyst_2", role=Role.ANALYST, auth_method="jwt")

    # 1. Creator (analyst_1) sees their draft
    res_creator = list_fn(user=user_creator)
    assert "ds_ownership_check" in [d["dataset_id"] for d in res_creator["datasets"]]

    # 2. Updater (analyst_2) does NOT see the draft
    res_updater = list_fn(user=user_updater)
    assert "ds_ownership_check" not in [d["dataset_id"] for d in res_updater["datasets"]]


# ==============================================================================
# 9. Individual Dataset Retrieval Tests (Phase 2.2B-2B.2)
# ==============================================================================

def test_get_analyst_retrieves_own_unexpired_draft():
    """An Analyst can retrieve their own unexpired draft."""
    future_ts = datetime.now(timezone.utc) + timedelta(days=2)
    DatasetRepository.save_dataset(
        "ds_analyst_own",
        "Analyst Draft Dataset",
        created_by="analyst_1",
        status="draft",
        expires_at=future_ts
    )
    AnalysisRepository.save_analysis("ds_analyst_own", aggregates={"summary_kpis": {"total_cases": 42}})

    get_fn = _get_api_route("/api/v1/datasets/{dataset_id}", method="GET")
    user = UserContext(user_id="analyst_1", role=Role.ANALYST, auth_method="jwt")

    res = get_fn(dataset_id="ds_analyst_own", user=user)
    assert res["status"] == "success"
    assert res["dataset_id"] == "ds_analyst_own"
    assert res["dataset_label"] == "Analyst Draft Dataset"
    assert res["is_published"] is False
    assert res["analysis_result"]["summary_kpis"]["total_cases"] == 42


def test_get_analyst_denied_another_analysts_draft():
    """An Analyst receives 403 Forbidden when requesting another Analyst's draft."""
    future_ts = datetime.now(timezone.utc) + timedelta(days=2)
    DatasetRepository.save_dataset(
        "ds_analyst_other",
        "Peer Draft Dataset",
        created_by="analyst_2",
        status="draft",
        expires_at=future_ts
    )
    AnalysisRepository.save_analysis("ds_analyst_other", aggregates={"summary_kpis": {"total_cases": 50}})

    get_fn = _get_api_route("/api/v1/datasets/{dataset_id}", method="GET")
    user = UserContext(user_id="analyst_1", role=Role.ANALYST, auth_method="jwt")

    with pytest.raises(HTTPException) as exc_info:
        get_fn(dataset_id="ds_analyst_other", user=user)
    assert exc_info.value.status_code == 403
    assert "Forbidden: You do not have access to this draft dataset." in exc_info.value.detail


def test_get_analyst_denied_another_analysts_expired_draft_prevents_probe_leak():
    """
    Probe leak prevention: An unauthorized Analyst receives 403 Forbidden, NOT 410 Gone,
    when requesting another user's expired draft.
    Authorization MUST be evaluated before expiration.
    """
    past_ts = datetime.now(timezone.utc) - timedelta(hours=2)
    DatasetRepository.save_dataset(
        "ds_other_expired",
        "Peer Expired Draft",
        created_by="analyst_2",
        status="draft",
        expires_at=past_ts
    )
    AnalysisRepository.save_analysis("ds_other_expired", aggregates={"summary_kpis": {"total_cases": 10}})

    get_fn = _get_api_route("/api/v1/datasets/{dataset_id}", method="GET")
    user = UserContext(user_id="analyst_1", role=Role.ANALYST, auth_method="jwt")

    with pytest.raises(HTTPException) as exc_info:
        get_fn(dataset_id="ds_other_expired", user=user)
    assert exc_info.value.status_code == 403
    assert "Forbidden: You do not have access to this draft dataset." in exc_info.value.detail


def test_get_admin_retrieves_another_users_unexpired_draft():
    """An Administrator can retrieve any user's unexpired draft."""
    future_ts = datetime.now(timezone.utc) + timedelta(days=1)
    DatasetRepository.save_dataset(
        "ds_admin_view_draft",
        "Analyst Work in Progress",
        created_by="analyst_1",
        status="draft",
        expires_at=future_ts
    )
    AnalysisRepository.save_analysis("ds_admin_view_draft", aggregates={"summary_kpis": {"total_cases": 88}})

    get_fn = _get_api_route("/api/v1/datasets/{dataset_id}", method="GET")
    user = UserContext(user_id="admin_sec", role=Role.ADMIN, auth_method="jwt")

    res = get_fn(dataset_id="ds_admin_view_draft", user=user)
    assert res["status"] == "success"
    assert res["dataset_id"] == "ds_admin_view_draft"
    assert res["is_published"] is False
    assert res["analysis_result"]["summary_kpis"]["total_cases"] == 88


def test_get_owning_analyst_and_admin_receive_410_for_expired_draft():
    """Authorized callers (owning Analyst and Admin) receive 410 Gone for an expired draft."""
    past_ts = datetime.now(timezone.utc) - timedelta(days=1)
    DatasetRepository.save_dataset(
        "ds_expired_authorized",
        "Expired Draft",
        created_by="analyst_1",
        status="draft",
        expires_at=past_ts
    )
    AnalysisRepository.save_analysis("ds_expired_authorized", aggregates={"summary_kpis": {"total_cases": 20}})

    get_fn = _get_api_route("/api/v1/datasets/{dataset_id}", method="GET")

    # 1. Owning Analyst receives 410 Gone
    user_owner = UserContext(user_id="analyst_1", role=Role.ANALYST, auth_method="jwt")
    with pytest.raises(HTTPException) as exc_owner:
        get_fn(dataset_id="ds_expired_authorized", user=user_owner)
    assert exc_owner.value.status_code == 410
    assert "has expired and cannot be accessed" in exc_owner.value.detail

    # 2. Administrator receives 410 Gone
    user_admin = UserContext(user_id="admin_1", role=Role.ADMIN, auth_method="jwt")
    with pytest.raises(HTTPException) as exc_admin:
        get_fn(dataset_id="ds_expired_authorized", user=user_admin)
    assert exc_admin.value.status_code == 410
    assert "has expired and cannot be accessed" in exc_admin.value.detail


def test_get_viewer_retrieves_published_dataset():
    """A Viewer can retrieve any published dataset."""
    DatasetRepository.save_dataset(
        "ds_published_viewer",
        "Official Published Dataset",
        created_by="analyst_1",
        status="published"
    )
    DatasetRepository.publish_dataset("ds_published_viewer", published_by="admin_1")
    AnalysisRepository.save_analysis("ds_published_viewer", aggregates={"summary_kpis": {"total_cases": 120}})

    get_fn = _get_api_route("/api/v1/datasets/{dataset_id}", method="GET")
    user = UserContext(user_id="viewer_1", role=Role.VIEWER, auth_method="jwt")

    res = get_fn(dataset_id="ds_published_viewer", user=user)
    assert res["status"] == "success"
    assert res["dataset_id"] == "ds_published_viewer"
    assert res["is_published"] is True
    assert res["analysis_result"]["summary_kpis"]["total_cases"] == 120


def test_get_viewer_denied_unpublished_draft():
    """
    A Viewer receives 403 Forbidden when requesting an unpublished draft,
    even if the draft is expired (preventing disclosure).
    """
    future_ts = datetime.now(timezone.utc) + timedelta(days=3)
    DatasetRepository.save_dataset(
        "ds_draft_unpub",
        "Unpublished Work",
        created_by="analyst_1",
        status="draft",
        expires_at=future_ts
    )
    AnalysisRepository.save_analysis("ds_draft_unpub", aggregates={"summary_kpis": {"total_cases": 15}})

    get_fn = _get_api_route("/api/v1/datasets/{dataset_id}", method="GET")
    user = UserContext(user_id="viewer_1", role=Role.VIEWER, auth_method="jwt")

    # 1. Unexpired draft: 403 Forbidden
    with pytest.raises(HTTPException) as exc_1:
        get_fn(dataset_id="ds_draft_unpub", user=user)
    assert exc_1.value.status_code == 403
    assert "Forbidden: Dataset has not been approved and published by an Administrator." in exc_1.value.detail

    # 2. Expired draft: Still 403 Forbidden for Viewer (not 410)
    past_ts = datetime.now(timezone.utc) - timedelta(days=1)
    DatasetRepository.save_dataset(
        "ds_draft_unpub_exp",
        "Unpublished Expired Work",
        created_by="analyst_1",
        status="draft",
        expires_at=past_ts
    )
    AnalysisRepository.save_analysis("ds_draft_unpub_exp", aggregates={"summary_kpis": {"total_cases": 15}})

    with pytest.raises(HTTPException) as exc_2:
        get_fn(dataset_id="ds_draft_unpub_exp", user=user)
    assert exc_2.value.status_code == 403
    assert "Forbidden: Dataset has not been approved and published by an Administrator." in exc_2.value.detail


def test_get_synthetic_sample_succeeds_in_postgres_and_local_modes():
    """
    The synthetic 'sample' dataset succeeds in both PostgreSQL and local modes
    without calling DatasetRepository.get_dataset.
    """
    get_fn = _get_api_route("/api/v1/datasets/{dataset_id}", method="GET")
    user_viewer = UserContext(user_id="viewer_1", role=Role.VIEWER, auth_method="jwt")

    # 1. Local mode
    res_local = get_fn(dataset_id="sample", user=user_viewer)
    assert res_local["status"] == "success"
    assert res_local["dataset_id"] == "sample"
    assert res_local["is_published"] is True
    assert "analysis_result" in res_local

    # 2. Mocked PostgreSQL mode: verify DatasetRepository.get_dataset is NOT called
    with patch("src.api.is_postgres_enabled", return_value=True), \
         patch.object(DatasetRepository, "get_dataset") as mock_get_ds:

        res_pg = get_fn(dataset_id="sample", user=user_viewer)
        assert res_pg["status"] == "success"
        assert res_pg["dataset_id"] == "sample"
        mock_get_ds.assert_not_called()


def test_get_synthetic_sample_fails_if_unregistered_or_unpublished():
    """
    If 'sample' is missing from DATA_STORE or marked unpublished, canonical
    self-healing triggers: the immutable benchmark is always served with
    is_published=True and non-null analysis_result.
    """
    get_fn = _get_api_route("/api/v1/datasets/{dataset_id}", method="GET")
    user = UserContext(user_id="viewer_1", role=Role.VIEWER, auth_method="jwt")

    # 1. Pop sample: missing entry triggers self-healing
    DATA_STORE.registered_datasets.pop("sample", None)
    res_pop = get_fn(dataset_id="sample", user=user)
    assert res_pop["status"] == "success"
    assert res_pop["dataset_id"] == "sample"
    assert res_pop["is_published"] is True
    assert res_pop["analysis_result"] is not None

    # 2. Unpublished sample: canonical sample is system-owned and permanently published
    DATA_STORE.registered_datasets["sample"] = {
        "dataset_id": "sample",
        "dataset_label": "Unpublished Sample",
        "is_published": False
    }
    res_unpub = get_fn(dataset_id="sample", user=user)
    assert res_unpub["status"] == "success"
    assert res_unpub["dataset_id"] == "sample"
    assert res_unpub["is_published"] is True
    assert res_unpub["analysis_result"] is not None


def test_get_missing_dataset_returns_404():
    """A nonexistent dataset ID returns 404 Not Found."""
    get_fn = _get_api_route("/api/v1/datasets/{dataset_id}", method="GET")
    user = UserContext(user_id="analyst_1", role=Role.ANALYST, auth_method="jwt")

    with pytest.raises(HTTPException) as exc_info:
        get_fn(dataset_id="completely_nonexistent_id", user=user)
    assert exc_info.value.status_code == 404
    assert "not found in registered datasets" in exc_info.value.detail


def test_get_missing_or_empty_analysis_aggregates_returns_404():
    """If dataset metadata exists but analysis aggregates are missing or empty, returns 404."""
    DatasetRepository.save_dataset(
        "ds_no_analysis",
        "No Analysis Dataset",
        created_by="analyst_1",
        status="published"
    )
    # AnalysisRepository.save_analysis is NOT called

    get_fn = _get_api_route("/api/v1/datasets/{dataset_id}", method="GET")
    user = UserContext(user_id="viewer_1", role=Role.VIEWER, auth_method="jwt")

    with pytest.raises(HTTPException) as exc_info:
        get_fn(dataset_id="ds_no_analysis", user=user)
    assert exc_info.value.status_code == 404
    assert "Analysis results for dataset 'ds_no_analysis' not found." in exc_info.value.detail


def test_get_missing_created_by_fails_closed_for_analysts():
    """If a draft dataset is missing created_by (None or empty), Analyst access fails closed (403)."""
    future_ts = datetime.now(timezone.utc) + timedelta(days=2)
    DatasetRepository.save_dataset(
        "ds_no_creator",
        "No Creator Draft",
        created_by="",
        status="draft",
        expires_at=future_ts
    )
    AnalysisRepository.save_analysis("ds_no_creator", aggregates={"summary_kpis": {"total_cases": 10}})

    get_fn = _get_api_route("/api/v1/datasets/{dataset_id}", method="GET")
    user = UserContext(user_id="analyst_1", role=Role.ANALYST, auth_method="jwt")

    with pytest.raises(HTTPException) as exc_info:
        get_fn(dataset_id="ds_no_creator", user=user)
    assert exc_info.value.status_code == 403
    assert "Forbidden: You do not have access to this draft dataset." in exc_info.value.detail


def test_get_updated_by_cannot_grant_ownership():
    """
    Verifies that updated_by cannot grant ownership authority.
    Even if updated_by is set to analyst_2, analyst_2 is denied 403 Forbidden.
    """
    future_ts = datetime.now(timezone.utc) + timedelta(days=2)
    DatasetRepository.save_dataset(
        "ds_updated_by_test",
        "Updated By Authority Test",
        created_by="analyst_1",
        status="draft",
        expires_at=future_ts
    )
    AnalysisRepository.save_analysis("ds_updated_by_test", aggregates={"summary_kpis": {"total_cases": 10}})

    # Modify updated_by in local store to analyst_2
    _local_datasets["ds_updated_by_test"]["updated_by"] = "analyst_2"

    get_fn = _get_api_route("/api/v1/datasets/{dataset_id}", method="GET")
    user_creator = UserContext(user_id="analyst_1", role=Role.ANALYST, auth_method="jwt")
    user_updater = UserContext(user_id="analyst_2", role=Role.ANALYST, auth_method="jwt")

    # Creator has access
    res = get_fn(dataset_id="ds_updated_by_test", user=user_creator)
    assert res["status"] == "success"

    # Updater is denied 403 Forbidden
    with pytest.raises(HTTPException) as exc_info:
        get_fn(dataset_id="ds_updated_by_test", user=user_updater)
    assert exc_info.value.status_code == 403
    assert "Forbidden: You do not have access to this draft dataset." in exc_info.value.detail


def test_get_postgres_repository_errors_propagate_without_fallback():
    """
    In PostgreSQL mode, repository connection and query errors propagate unsuppressed
    and do NOT fall back to local store.
    """
    DATA_STORE.registered_datasets["ds_pg_err"] = {
        "dataset_id": "ds_pg_err",
        "dataset_label": "Local Fallback Attempt",
        "is_published": True,
        "analysis_result": {"summary_kpis": {"total_cases": 5}}
    }

    with patch("src.api.is_postgres_enabled", return_value=True), \
         patch.object(DatasetRepository, "get_dataset", side_effect=RuntimeError("PostgreSQL connection failure")):

        get_fn = _get_api_route("/api/v1/datasets/{dataset_id}", method="GET")
        user = UserContext(user_id="analyst_1", role=Role.ANALYST, auth_method="jwt")

        with pytest.raises(RuntimeError) as exc_info:
            get_fn(dataset_id="ds_pg_err", user=user)
        assert "PostgreSQL connection failure" in str(exc_info.value)

