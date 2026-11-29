"""
tests/test_api_sample_lifecycle.py - Focused Integration & Unit Tests for Benchmark Sample Lifecycle (Phase 2.2B-2B.5B).

Verifies the canonical sample benchmark lifecycle contract:
1. Canonical 500-limit run creates/refreshes canonical analysis.
2. Ad-hoc limit (limit=25) returns request-specific result without overwriting canonical analysis.
3. limit > 500 (limit=1000) cannot overwrite canonical analysis.
4. Viewer active-dataset retrieval returns canonical aggregates after an ad-hoc slice request.
5. Startup hydrates valid persisted aggregates over pre-existing in-memory placeholder.
6. Startup seeds canonical analysis only when missing or invalid.
7. Concurrent initialization cannot overwrite already-valid persisted analysis.
8. Clearing active state (DELETE /api/v1/datasets/active) followed by sample run activates sample for that user.
9. Switching from draft upload to sample clears active_dataset_id to None and sets is_sample=True without affecting another user's active draft.
10. Sample publish and unpublish attempts return HTTP 400 Bad Request.
11. Sample ownership remains 'system' after different users run sample analysis.
12. PostgreSQL errors are not converted into successful in-memory placeholder responses (fail-closed exception propagation in _resolve_published_dataset_info).
"""

import os
import json
import math
import threading
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, Optional
from unittest.mock import patch, MagicMock

import pytest
from fastapi import HTTPException
from starlette.requests import Request

# Ensure isolated development/test environment without live database connection
os.environ["APP_ENV"] = "test"
os.environ["ALLOW_IN_MEMORY_FALLBACK"] = "1"
os.environ.pop("DATABASE_URL", None)

from src.api import (
    app,
    Role,
    UserContext,
    DATA_STORE,
    _resolve_published_dataset_info,
    ensure_sample_benchmark_initialized,
    SetActiveDatasetRequest,
    is_postgres_enabled,
)
from src.repository import (
    DatasetRepository,
    AnalysisRepository,
    UserActiveDatasetRepository,
    is_valid_canonical_aggregates,
    _local_store_lock,
    _local_datasets,
    _local_analyses,
    _local_user_active_datasets,
)


def _get_api_route(path: str, method: str = "GET"):
    """Helper to locate specific route handler endpoint function from app router."""
    for route in app.routes:
        if getattr(route, "path", None) == path and method in getattr(route, "methods", []):
            return route.endpoint
    raise ValueError(f"Route {method} {path} not found in FastAPI app router.")


def _make_mock_request() -> Request:
    """Helper creating a minimal mock request for endpoint execution."""
    return Request({"type": "http", "state": {}})


@pytest.fixture(autouse=True)
def clean_in_memory_stores():
    """Resets in-memory repository dictionaries and DATA_STORE state before and after each test."""
    with _local_store_lock:
        _local_user_active_datasets.clear()
        _local_datasets.clear()
        _local_analyses.clear()
    DATA_STORE.filter_cache.clear()
    DATA_STORE.registered_datasets.clear()
    DATA_STORE.published_dataset_id = None
    DATA_STORE.active_dataset_id = None
    DATA_STORE.active_analysis_result = None
    DATA_STORE.active_dataset_label = None
    yield
    with _local_store_lock:
        _local_user_active_datasets.clear()
        _local_datasets.clear()
        _local_analyses.clear()
    DATA_STORE.filter_cache.clear()
    DATA_STORE.registered_datasets.clear()
    DATA_STORE.published_dataset_id = None
    DATA_STORE.active_dataset_id = None
    DATA_STORE.active_analysis_result = None
    DATA_STORE.active_dataset_label = None


def _make_mock_aggregates(total_cases: int = 500) -> Dict[str, Any]:
    """Helper generating deterministic aggregate analysis dict for testing."""
    return {
        "summary_kpis": {
            "total_cases": total_cases,
            "reconstructed_cases_display": f"{total_cases:,}",
            "attrition_rate": "72.4%",
            "system_bottleneck": "forensic_lab",
            "median_duration_days": 184
        },
        "funnel_stages": [
            {"stage": "police_fir", "display_count": total_cases, "attrition_pct": 0.0},
            {"stage": "hospital_mlc", "display_count": int(total_cases * 0.8), "attrition_pct": 20.0},
            {"stage": "forensic_lab", "display_count": int(total_cases * 0.4), "attrition_pct": 50.0},
            {"stage": "prosecutor", "display_count": int(total_cases * 0.3), "attrition_pct": 25.0},
            {"stage": "court", "display_count": int(total_cases * 0.28), "attrition_pct": 6.7}
        ],
        "bottlenecks": {
            "primary": "forensic_lab",
            "secondary": "hospital_mlc"
        },
        "district_leakage": [
            {"district": "D1_Alampur", "total_cases": total_cases, "is_suppressed": False}
        ],
        "policy_context": {
            "status": "active"
        }
    }


# ==============================================================================
# 1. Canonical 500-limit and Ad-Hoc Limits (Scenarios 1, 2, 3)
# ==============================================================================

def test_canonical_500_limit_creates_or_refreshes_canonical_analysis():
    """Scenario 1: Canonical 500-limit run creates or refreshes canonical analysis in persistent repo and DATA_STORE."""
    sample_fn = _get_api_route("/api/v1/analyze/sample", method="POST")
    user = UserContext(user_id="analyst_1", role=Role.ANALYST, auth_method="jwt")
    mock_aggregates = _make_mock_aggregates(500)

    with patch("src.api.analyze_uploaded_datasets", return_value=mock_aggregates):
        res = sample_fn(request=_make_mock_request(), limit=500, user=user)

    # 1. Response contract
    assert res["dataset_id"] == "sample"
    assert res["summary_kpis"]["total_cases"] == 500

    # 2. Persisted in AnalysisRepository
    an = AnalysisRepository.get_analysis("sample")
    assert an is not None
    assert an["aggregates"]["summary_kpis"]["total_cases"] == 500

    # 3. Synchronized in DATA_STORE
    assert "sample" in DATA_STORE.registered_datasets
    s_meta = DATA_STORE.registered_datasets["sample"]
    assert s_meta["analysis_result"]["summary_kpis"]["total_cases"] == 500
    assert s_meta["is_published"] is True
    assert s_meta["created_by"] == "system"

    # 4. User active state activated
    rec = UserActiveDatasetRepository.get_active("analyst_1")
    assert rec is not None
    assert rec.is_sample is True
    assert rec.active_dataset_id is None
    assert rec.explicitly_cleared is False


def test_adhoc_small_limit_returns_request_specific_without_overwriting_canonical():
    """Scenario 2: Ad-hoc limit (limit=25) returns request-specific analysis but NEVER overwrites canonical benchmark."""
    sample_fn = _get_api_route("/api/v1/analyze/sample", method="POST")
    user_canon = UserContext(user_id="analyst_canon", role=Role.ANALYST, auth_method="jwt")
    user_adhoc = UserContext(user_id="analyst_adhoc", role=Role.ANALYST, auth_method="jwt")

    # Step A: Establish canonical benchmark (500 cases)
    with patch("src.api.analyze_uploaded_datasets", return_value=_make_mock_aggregates(500)):
        sample_fn(request=_make_mock_request(), limit=500, user=user_canon)

    assert AnalysisRepository.get_analysis("sample")["aggregates"]["summary_kpis"]["total_cases"] == 500

    # Step B: Analyst runs ad-hoc analysis with limit=25
    with patch("src.api.analyze_uploaded_datasets", return_value=_make_mock_aggregates(25)):
        res_adhoc = sample_fn(request=_make_mock_request(), limit=25, user=user_adhoc)

    # Ad-hoc caller receives request-specific result
    assert res_adhoc["dataset_id"] == "sample"
    assert res_adhoc["summary_kpis"]["total_cases"] == 25

    # Authoritative canonical persistent repository remains UNTOUCHED at 500 cases
    an_after = AnalysisRepository.get_analysis("sample")
    assert an_after["aggregates"]["summary_kpis"]["total_cases"] == 500

    # In-memory DATA_STORE registered sample remains UNTOUCHED at 500 cases
    assert DATA_STORE.registered_datasets["sample"]["analysis_result"]["summary_kpis"]["total_cases"] == 500


def test_adhoc_large_limit_cannot_overwrite_canonical_analysis():
    """Scenario 3: limit > 500 (e.g. limit=1000) returns request-specific analysis and does not overwrite canonical benchmark."""
    sample_fn = _get_api_route("/api/v1/analyze/sample", method="POST")
    user_canon = UserContext(user_id="analyst_canon", role=Role.ANALYST, auth_method="jwt")
    user_adhoc = UserContext(user_id="analyst_large", role=Role.ANALYST, auth_method="jwt")

    # Step A: Establish canonical benchmark (500 cases)
    with patch("src.api.analyze_uploaded_datasets", return_value=_make_mock_aggregates(500)):
        sample_fn(request=_make_mock_request(), limit=500, user=user_canon)

    # Step B: Analyst runs ad-hoc analysis with limit=1000
    with patch("src.api.analyze_uploaded_datasets", return_value=_make_mock_aggregates(1000)):
        res_large = sample_fn(request=_make_mock_request(), limit=1000, user=user_adhoc)

    assert res_large["dataset_id"] == "sample"
    assert res_large["summary_kpis"]["total_cases"] == 1000

    # Authoritative canonical persistent repository remains UNTOUCHED at 500 cases
    an_after = AnalysisRepository.get_analysis("sample")
    assert an_after["aggregates"]["summary_kpis"]["total_cases"] == 500
    assert DATA_STORE.registered_datasets["sample"]["analysis_result"]["summary_kpis"]["total_cases"] == 500


# ==============================================================================
# 2. Viewer Retrieval and Cross-User Isolation (Scenario 4)
# ==============================================================================

def test_viewer_active_dataset_retrieval_returns_canonical_after_adhoc_request():
    """Scenario 4: Viewer active-dataset retrieval returns canonical aggregates even after an Analyst runs an ad-hoc slice."""
    sample_fn = _get_api_route("/api/v1/analyze/sample", method="POST")
    get_active_fn = _get_api_route("/api/v1/datasets/active", method="GET")

    analyst_user = UserContext(user_id="analyst_slice", role=Role.ANALYST, auth_method="jwt")
    viewer_user = UserContext(user_id="viewer_auditor", role=Role.VIEWER, auth_method="jwt")

    # Establish canonical benchmark (500 cases)
    with patch("src.api.analyze_uploaded_datasets", return_value=_make_mock_aggregates(500)):
        sample_fn(request=_make_mock_request(), limit=500, user=analyst_user)

    # Analyst runs an ad-hoc slice with limit=30
    with patch("src.api.analyze_uploaded_datasets", return_value=_make_mock_aggregates(30)):
        res_slice = sample_fn(request=_make_mock_request(), limit=30, user=analyst_user)
        assert res_slice["summary_kpis"]["total_cases"] == 30

    # Viewer calls GET /api/v1/datasets/active (unselected session falls back to published benchmark)
    viewer_active = get_active_fn(user=viewer_user)
    assert viewer_active["status"] == "success"
    assert viewer_active["dataset_id"] == "sample"
    assert viewer_active["is_published"] is True
    # Viewer sees the authoritative canonical 500 cases, NOT the ad-hoc 30
    assert viewer_active["analysis_result"]["summary_kpis"]["total_cases"] == 500


# ==============================================================================
# 3. Startup Hydration and Idempotent Seeding (Scenarios 5, 6, 7)
# ==============================================================================

def test_startup_hydrates_persisted_aggregates_over_inmemory_placeholder():
    """Scenario 5: Startup hydrates valid persisted aggregates from repository over pre-existing in-memory placeholder."""
    # Seed repository with 500-case canonical benchmark
    DatasetRepository.save_dataset("sample", "Benchmark Sample Dataset (500 cases)", "system", status="published")
    AnalysisRepository.save_analysis("sample", aggregates=_make_mock_aggregates(500))

    # Pre-populate DATA_STORE with legacy/placeholder 60-case metadata
    placeholder_aggregates = _make_mock_aggregates(60)
    DATA_STORE.registered_datasets["sample"] = {
        "dataset_id": "sample",
        "dataset_label": "Benchmark Sample Dataset (60 cases)",
        "analysis_result": placeholder_aggregates,
        "total_cases": 60,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "updated_by": "system",
        "is_published": True
    }

    # Simulate startup reconciliation with PostgreSQL enabled
    with patch("src.api.is_postgres_enabled", return_value=True):
        DATA_STORE._reconcile_with_persistent_storage()

    # In-memory registry must now reflect authoritative persisted aggregates (500 cases)
    s_hydrated = DATA_STORE.registered_datasets["sample"]
    assert s_hydrated["total_cases"] == 500
    assert s_hydrated["analysis_result"]["summary_kpis"]["total_cases"] == 500
    assert s_hydrated["dataset_label"] == "Benchmark Sample Dataset (500 cases)"


def test_startup_seeds_canonical_only_when_missing_or_invalid():
    """Scenario 6: ensure_sample_benchmark_initialized seeds canonical analysis only when missing, and skips when valid."""
    # Case A: When missing, seeds canonical analysis
    with _local_store_lock:
        _local_analyses.clear()
        _local_datasets.clear()

    with patch("src.api.analyze_uploaded_datasets", return_value=_make_mock_aggregates(500)) as mock_run:
        ensure_sample_benchmark_initialized()
        assert mock_run.call_count == 1

    an = AnalysisRepository.get_analysis("sample")
    assert an is not None
    assert an["aggregates"]["summary_kpis"]["total_cases"] == 500

    # Case B: When valid canonical analysis already exists, startup does NOT re-run expensive analysis
    with patch("src.api.analyze_uploaded_datasets") as mock_skip:
        ensure_sample_benchmark_initialized()
        mock_skip.assert_not_called()


def test_concurrent_initialization_does_not_overwrite_valid_analysis():
    """Scenario 7: Concurrent initialization cannot overwrite already-valid persisted analysis."""
    # Seed existing valid analysis with 500 cases
    DatasetRepository.save_dataset("sample", "Benchmark Sample Dataset (500 cases)", "system", status="published")
    AnalysisRepository.save_analysis("sample", aggregates=_make_mock_aggregates(500))

    # A concurrent thread/worker attempts initialize_canonical_sample_if_absent with a 60-case placeholder
    res = DatasetRepository.initialize_canonical_sample_if_absent(
        name="Benchmark Sample Dataset (60 cases)",
        aggregates=_make_mock_aggregates(60)
    )

    # Repository must preserve existing 500-case analysis
    assert res["analysis"]["aggregates"]["summary_kpis"]["total_cases"] == 500

    an_stored = AnalysisRepository.get_analysis("sample")
    assert an_stored["aggregates"]["summary_kpis"]["total_cases"] == 500


# ==============================================================================
# 4. Active State Transitions and Switching (Scenarios 8, 9)
# ==============================================================================

def test_clearing_active_state_followed_by_sample_run_activates_for_user():
    """Scenario 8: Clearing active state followed by sample run activates sample for that user."""
    sample_fn = _get_api_route("/api/v1/analyze/sample", method="POST")
    get_active_fn = _get_api_route("/api/v1/datasets/active", method="GET")
    clear_active_fn = _get_api_route("/api/v1/datasets/active", method="DELETE")

    user = UserContext(user_id="analyst_cycle", role=Role.ANALYST, auth_method="jwt")

    # 1. Establish canonical benchmark
    with patch("src.api.analyze_uploaded_datasets", return_value=_make_mock_aggregates(500)):
        sample_fn(request=_make_mock_request(), limit=500, user=user)

    # 2. Analyst clears their active state
    del_res = clear_active_fn(user=user)
    assert del_res["status"] == "success"

    active_after_clear = get_active_fn(user=user)
    assert active_after_clear["status"] == "empty"
    assert active_after_clear["dataset_id"] is None

    # 3. Analyst re-runs sample analysis
    with patch("src.api.analyze_uploaded_datasets", return_value=_make_mock_aggregates(500)):
        sample_fn(request=_make_mock_request(), limit=500, user=user)

    # 4. Active state is restored to sample
    active_after_sample = get_active_fn(user=user)
    assert active_after_sample["status"] == "success"
    assert active_after_sample["dataset_id"] == "sample"
    assert active_after_sample["analysis_result"] is not None


def test_switching_from_upload_to_sample_clears_active_id_and_sets_is_sample_per_user():
    """Scenario 9: Switching from draft upload to sample sets active_dataset_id to None and is_sample to True without affecting other users."""
    activate_fn = _get_api_route("/api/v1/datasets/active", method="POST")
    sample_fn = _get_api_route("/api/v1/analyze/sample", method="POST")

    user_admin = UserContext(user_id="admin_uploader", role=Role.ADMIN, auth_method="jwt")
    user_other = UserContext(user_id="analyst_other", role=Role.ANALYST, auth_method="jwt")

    # Setup two upload draft datasets
    DatasetRepository.save_dataset("upload_admin_draft", "Upload Admin", user_admin.user_id, status="draft")
    AnalysisRepository.save_analysis("upload_admin_draft", aggregates=_make_mock_aggregates(100))
    UserActiveDatasetRepository.set_active(user_admin.user_id, "upload_admin_draft")

    DatasetRepository.save_dataset("upload_other_draft", "Upload Other", user_other.user_id, status="draft")
    AnalysisRepository.save_analysis("upload_other_draft", aggregates=_make_mock_aggregates(150))
    UserActiveDatasetRepository.set_active(user_other.user_id, "upload_other_draft")

    # Establish canonical benchmark
    DatasetRepository.save_dataset("sample", "Benchmark Sample Dataset", "system", status="published")
    AnalysisRepository.save_analysis("sample", aggregates=_make_mock_aggregates(500))

    # Admin switches active dataset to sample
    switch_res = activate_fn(request_body=SetActiveDatasetRequest(dataset_id="sample"), user=user_admin)
    assert switch_res["status"] == "success"
    assert switch_res["dataset_id"] == "sample"

    # Verify Admin active state strictly complies with DB check constraint (active_dataset_id IS NULL AND is_sample = TRUE)
    admin_rec = UserActiveDatasetRepository.get_active(user_admin.user_id)
    assert admin_rec is not None
    assert admin_rec.active_dataset_id is None
    assert admin_rec.is_sample is True
    assert admin_rec.explicitly_cleared is False

    # Verify other user's active draft is completely unaffected
    other_rec = UserActiveDatasetRepository.get_active(user_other.user_id)
    assert other_rec is not None
    assert other_rec.active_dataset_id == "upload_other_draft"
    assert other_rec.is_sample is False


# ==============================================================================
# 5. Security Guards and Ownership Immutability (Scenarios 10, 11)
# ==============================================================================

def test_sample_publish_and_unpublish_return_http_400():
    """Scenario 10: Publishing or unpublishing dataset 'sample' returns HTTP 400 Bad Request."""
    publish_fn = _get_api_route("/api/v1/datasets/{dataset_id}/publish", method="POST")
    unpublish_fn = _get_api_route("/api/v1/datasets/{dataset_id}/unpublish", method="POST")

    admin_user = UserContext(user_id="admin_sec", role=Role.ADMIN, auth_method="jwt")

    # Attempt to publish sample
    with pytest.raises(HTTPException) as exc_pub:
        publish_fn(dataset_id="sample", user=admin_user)
    assert exc_pub.value.status_code == 400
    assert "Cannot publish dataset 'sample'" in exc_pub.value.detail

    # Attempt to unpublish sample
    with pytest.raises(HTTPException) as exc_unpub:
        unpublish_fn(dataset_id="sample", user=admin_user)
    assert exc_unpub.value.status_code == 400
    assert "Cannot unpublish dataset 'sample'" in exc_unpub.value.detail


def test_sample_ownership_remains_system():
    """Scenario 11: Sample ownership remains 'system' after multiple users run sample analysis."""
    sample_fn = _get_api_route("/api/v1/analyze/sample", method="POST")
    get_dataset_fn = _get_api_route("/api/v1/datasets/{dataset_id}", method="GET")

    user_a = UserContext(user_id="analyst_alice", role=Role.ANALYST, auth_method="jwt")
    user_b = UserContext(user_id="analyst_bob", role=Role.ANALYST, auth_method="jwt")
    viewer = UserContext(user_id="viewer_carol", role=Role.VIEWER, auth_method="jwt")

    # User A runs canonical sample
    with patch("src.api.analyze_uploaded_datasets", return_value=_make_mock_aggregates(500)):
        sample_fn(request=_make_mock_request(), limit=500, user=user_a)

    ds_repo_a = DatasetRepository.get_dataset("sample")
    assert ds_repo_a["created_by"] == "system"

    # User B runs canonical sample
    with patch("src.api.analyze_uploaded_datasets", return_value=_make_mock_aggregates(500)):
        sample_fn(request=_make_mock_request(), limit=500, user=user_b)

    ds_repo_b = DatasetRepository.get_dataset("sample")
    assert ds_repo_b["created_by"] == "system"

    # In-memory registration also retains system ownership
    assert DATA_STORE.registered_datasets["sample"]["created_by"] == "system"

    # Viewer retrieves dataset metadata
    meta_resp = get_dataset_fn(dataset_id="sample", user=viewer)
    assert meta_resp["status"] == "success"
    assert meta_resp["dataset_id"] == "sample"
    assert meta_resp["updated_by"] == "system"
    assert meta_resp["is_published"] is True


# ==============================================================================
# 6. PostgreSQL Fail-Closed Error Propagation (Scenario 12)
# ==============================================================================

def test_postgres_error_propagates_fail_closed():
    """Scenario 12: PostgreSQL errors in _resolve_published_dataset_info propagate fail-closed without in-memory fallback."""
    # Pre-populate DATA_STORE with valid in-memory data
    DATA_STORE.registered_datasets["sample"] = {
        "dataset_id": "sample",
        "dataset_label": "In-Memory Sample",
        "analysis_result": _make_mock_aggregates(60),
        "is_published": True
    }
    DATA_STORE.published_dataset_id = "sample"

    # Case A: DatasetRepository.list_datasets raises a database connection failure
    with patch("src.api.is_postgres_enabled", return_value=True):
        with patch("src.repository.DatasetRepository.list_datasets", side_effect=RuntimeError("PostgreSQL connection refused")):
            with pytest.raises(RuntimeError) as exc_info:
                _resolve_published_dataset_info()
            assert "PostgreSQL connection refused" in str(exc_info.value)

    # Case B: When no published custom dataset exists, DatasetRepository.get_dataset raises a DB failure
    with patch("src.api.is_postgres_enabled", return_value=True):
        with patch("src.repository.DatasetRepository.list_datasets", return_value=[]):
            with patch("src.repository.DatasetRepository.get_dataset", side_effect=RuntimeError("PostgreSQL timeout reading sample")):
                with pytest.raises(RuntimeError) as exc_info2:
                    _resolve_published_dataset_info()
                assert "PostgreSQL timeout reading sample" in str(exc_info2.value)


# ==============================================================================
# 7. Canonical Aggregate Structural Validator Tests
# ==============================================================================

def test_validator_rejects_non_dict_and_empty():
    """Validator must safely reject non-dictionaries and empty dictionaries without throwing exceptions."""
    assert is_valid_canonical_aggregates(None) is False
    assert is_valid_canonical_aggregates({}) is False
    assert is_valid_canonical_aggregates([]) is False
    assert is_valid_canonical_aggregates("corrupt") is False
    assert is_valid_canonical_aggregates(123) is False
    assert is_valid_canonical_aggregates(True) is False


def test_validator_rejects_missing_or_malformed_summary_kpis():
    """Validator must require summary_kpis to be a valid non-empty dictionary."""
    base = _make_mock_aggregates(500)

    corrupt_1 = dict(base)
    del corrupt_1["summary_kpis"]
    assert is_valid_canonical_aggregates(corrupt_1) is False

    corrupt_2 = dict(base)
    corrupt_2["summary_kpis"] = None
    assert is_valid_canonical_aggregates(corrupt_2) is False

    corrupt_3 = dict(base)
    corrupt_3["summary_kpis"] = "not_a_dict"
    assert is_valid_canonical_aggregates(corrupt_3) is False

    corrupt_4 = dict(base)
    corrupt_4["summary_kpis"] = {}
    assert is_valid_canonical_aggregates(corrupt_4) is False


def test_validator_rejects_boolean_string_nan_inf_negative_total_cases():
    """Validator must strictly reject booleans, strings, NaN, infinity, zero, and negative total_cases."""
    base = _make_mock_aggregates(500)

    # Boolean values (in Python isinstance(True, int) is True, must be rejected)
    for b_val in [True, False]:
        c = dict(base)
        c["summary_kpis"] = dict(base["summary_kpis"], total_cases=b_val)
        assert is_valid_canonical_aggregates(c) is False

    # String values
    for s_val in ["500", "0", "cases", ""]:
        c = dict(base)
        c["summary_kpis"] = dict(base["summary_kpis"], total_cases=s_val)
        assert is_valid_canonical_aggregates(c) is False

    # Zero and negative
    for n_val in [0, -1, -500]:
        c = dict(base)
        c["summary_kpis"] = dict(base["summary_kpis"], total_cases=n_val)
        assert is_valid_canonical_aggregates(c) is False

    # NaN and Inf
    for f_val in [float("nan"), float("inf"), float("-inf")]:
        c = dict(base)
        c["summary_kpis"] = dict(base["summary_kpis"], total_cases=f_val)
        assert is_valid_canonical_aggregates(c) is False


def test_validator_handles_large_integers_without_overflow():
    """Validator must safely accept very large positive integers without math.isfinite() raising OverflowError."""
    base = _make_mock_aggregates(500)
    huge_int = 10 ** 500
    c = dict(base)
    c["summary_kpis"] = dict(base["summary_kpis"], total_cases=huge_int)
    assert is_valid_canonical_aggregates(c) is True


def test_validator_rejects_invalid_funnel_stages():
    """Validator must require funnel_stages to be a nonempty list of dicts with stage milestone keys."""
    base = _make_mock_aggregates(500)

    # Not a list
    c1 = dict(base, funnel_stages="not_a_list")
    assert is_valid_canonical_aggregates(c1) is False

    c2 = dict(base, funnel_stages=None)
    assert is_valid_canonical_aggregates(c2) is False

    # Empty list
    c3 = dict(base, funnel_stages=[])
    assert is_valid_canonical_aggregates(c3) is False

    # List of non-dicts
    c4 = dict(base, funnel_stages=["police_fir", "court"])
    assert is_valid_canonical_aggregates(c4) is False

    # List of dicts without any recognized stage identifier key
    c5 = dict(base, funnel_stages=[{"count": 500, "drop": 10}])
    assert is_valid_canonical_aggregates(c5) is False

    # Valid with alternate stage identifier keys
    for key in ["stage_id", "stage_name", "stage"]:
        c_ok = dict(base, funnel_stages=[{key: "police_fir", "display_count": 500}])
        assert is_valid_canonical_aggregates(c_ok) is True


def test_validator_rejects_invalid_bottlenecks():
    """Validator must require bottlenecks to be a dict and validate transitions/biggest_bottleneck when present."""
    base = _make_mock_aggregates(500)

    c1 = dict(base, bottlenecks="not_a_dict")
    assert is_valid_canonical_aggregates(c1) is False

    c2 = dict(base, bottlenecks={"transitions": "not_a_dict"})
    assert is_valid_canonical_aggregates(c2) is False

    c3 = dict(base, bottlenecks={"transitions": {"A -> B": "not_a_dict"}})
    assert is_valid_canonical_aggregates(c3) is False

    c4 = dict(base, bottlenecks={"biggest_bottleneck": "not_a_dict"})
    assert is_valid_canonical_aggregates(c4) is False

    # Valid empty bottlenecks dict
    c_ok = dict(base, bottlenecks={})
    assert is_valid_canonical_aggregates(c_ok) is True


def test_validator_accepts_minimal_valid_aggregates_without_optional_fields():
    """Validator must accept minimal valid aggregate dict without optional enrichments like events or district_leakage."""
    minimal = {
        "summary_kpis": {
            "total_cases": 25,
            "fir_rate_pct": 100.0,
            "verdict_rate_pct": 25.0
        },
        "funnel_stages": [
            {"stage_id": "police_fir", "display_count": 25}
        ],
        "bottlenecks": {}
    }
    assert is_valid_canonical_aggregates(minimal) is True


def test_validator_accepts_various_cohort_sizes():
    """Validator must validate cohort sizes 25, 60, 100, 500; size 500 is never a validity condition."""
    for count in [25, 60, 100, 500]:
        aggr = _make_mock_aggregates(count)
        assert is_valid_canonical_aggregates(aggr) is True


# ==============================================================================
# 8. Atomic Repair and Preservation Tests
# ==============================================================================

def test_startup_repairs_missing_null_and_empty_aggregates():
    """Startup must detect and repair missing, null, or empty persisted sample aggregates."""
    for invalid_payload in [None, {}, {"aggregates": None}, {"aggregates": {}}]:
        with _local_store_lock:
            _local_datasets.clear()
            _local_analyses.clear()
            if invalid_payload is not None:
                _local_analyses["sample"] = invalid_payload

        # Ensure benchmark initialized repairs it
        res = ensure_sample_benchmark_initialized()
        assert res["analysis"] is not None
        assert is_valid_canonical_aggregates(res["analysis"].get("aggregates")) is True
        assert DATA_STORE.registered_datasets["sample"]["analysis_result"] is not None
        assert is_valid_canonical_aggregates(DATA_STORE.registered_datasets["sample"]["analysis_result"]) is True


def test_startup_repairs_nonempty_malformed_aggregates():
    """Startup must detect nonempty malformed persisted aggregates (e.g. {'corrupt': True}) and repair them."""
    with _local_store_lock:
        _local_datasets.clear()
        _local_analyses["sample"] = {
            "dataset_id": "sample",
            "aggregates": {"corrupt": True, "garbage_key": 12345}
        }

    res = ensure_sample_benchmark_initialized()
    assert res["analysis"] is not None
    assert is_valid_canonical_aggregates(res["analysis"]["aggregates"]) is True
    assert "corrupt" not in res["analysis"]["aggregates"]
    assert DATA_STORE.registered_datasets["sample"]["analysis_result"]["summary_kpis"]["total_cases"] > 0


def test_startup_repairs_invalid_nested_structures():
    """Startup must repair aggregates with invalid nested structures like bad summary_kpis or bad funnel_stages."""
    malformed_cases = [
        {"summary_kpis": "bad_type"},
        {"summary_kpis": {"total_cases": "invalid_string"}},
        {"summary_kpis": {"total_cases": 500}, "funnel_stages": []},
        {"summary_kpis": {"total_cases": 500}, "funnel_stages": [{"stage": "fir"}], "bottlenecks": "bad"}
    ]
    for bad_aggr in malformed_cases:
        with _local_store_lock:
            _local_datasets.clear()
            _local_analyses["sample"] = {
                "dataset_id": "sample",
                "aggregates": bad_aggr
            }
        res = ensure_sample_benchmark_initialized()
        assert is_valid_canonical_aggregates(res["analysis"]["aggregates"]) is True


def test_startup_preserves_existing_valid_canonical_analysis():
    """Startup must preserve an existing valid canonical analysis and never overwrite it with default placeholder."""
    marker_aggregates = _make_mock_aggregates(500)
    marker_aggregates["summary_kpis"]["one_line_insight"] = "PRESERVED_MARKER_UNIQUE"
    now_iso = datetime.now(timezone.utc).isoformat()

    with _local_store_lock:
        _local_datasets["sample"] = {
            "id": "sample",
            "name": "Benchmark Sample Dataset (500 cases)",
            "status": "published",
            "created_by": "system",
            "created_at": now_iso,
            "published_by": "system",
            "published_at": now_iso,
            "expires_at": None
        }
        _local_analyses["sample"] = {
            "dataset_id": "sample",
            "aggregates": marker_aggregates,
            "created_at": now_iso
        }

    res = ensure_sample_benchmark_initialized()
    assert res["analysis"]["aggregates"]["summary_kpis"]["one_line_insight"] == "PRESERVED_MARKER_UNIQUE"
    assert DATA_STORE.registered_datasets["sample"]["analysis_result"]["summary_kpis"]["one_line_insight"] == "PRESERVED_MARKER_UNIQUE"


def test_startup_preserves_valid_non_500_case_analysis():
    """Startup must preserve a valid analysis even when cohort count is non-500 (e.g. 60 cases)."""
    marker_60 = _make_mock_aggregates(60)
    marker_60["summary_kpis"]["one_line_insight"] = "PRESERVED_60_CASE_BENCHMARK"
    now_iso = datetime.now(timezone.utc).isoformat()

    with _local_store_lock:
        _local_datasets["sample"] = {
            "id": "sample",
            "name": "Benchmark Sample Dataset (60 cases)",
            "status": "published",
            "created_by": "system",
            "created_at": now_iso,
            "published_by": "system",
            "published_at": now_iso,
            "expires_at": None
        }
        _local_analyses["sample"] = {
            "dataset_id": "sample",
            "aggregates": marker_60,
            "created_at": now_iso
        }

    res = ensure_sample_benchmark_initialized()
    assert res["analysis"]["aggregates"]["summary_kpis"]["total_cases"] == 60
    assert res["analysis"]["aggregates"]["summary_kpis"]["one_line_insight"] == "PRESERVED_60_CASE_BENCHMARK"


def test_concurrent_local_repair_does_not_overwrite_valid_winner():
    """Concurrent worker threads attempting repair on a corrupt sample repository must not clobber a valid winner."""
    # Seed corrupt initial state
    with _local_store_lock:
        _local_datasets.clear()
        _local_analyses["sample"] = {
            "dataset_id": "sample",
            "aggregates": {"corrupt": True}
        }

    results = []
    errors = []

    def _worker(worker_id: int):
        try:
            # Each worker attempts to initialize canonical sample with valid aggregates
            worker_aggr = _make_mock_aggregates(500)
            worker_aggr["summary_kpis"]["one_line_insight"] = f"WORKER_{worker_id}_ANALYSIS"
            res = DatasetRepository.initialize_canonical_sample_if_absent(
                name=f"Benchmark Sample Dataset ({worker_id})",
                aggregates=worker_aggr
            )
            results.append(res)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(errors) == 0
    assert len(results) == 10

    # Verify that the final stored analysis is valid
    final_an = AnalysisRepository.get_analysis("sample")
    assert is_valid_canonical_aggregates(final_an["aggregates"]) is True

    # All workers must read back the exact same valid winner
    winning_insight = results[0]["analysis"]["aggregates"]["summary_kpis"]["one_line_insight"]
    for r in results:
        assert r["analysis"]["aggregates"]["summary_kpis"]["one_line_insight"] == winning_insight


def test_mocked_postgres_repair_row_locking():
    """Mocked PostgreSQL transaction test: verifies row-locking (FOR UPDATE) and safe repair logic without external DB."""
    mock_cursor = MagicMock()
    now_ts = datetime.now(timezone.utc)

    corrupt_row = {
        "dataset_id": "sample",
        "aggregates": '{"corrupt": true}'
    }
    repaired_row = {
        "dataset_id": "sample",
        "aggregates": json.dumps(_make_mock_aggregates(500)),
        "linked_pairs": None,
        "timelines": None,
        "created_at": now_ts
    }
    ds_row = {
        "id": "sample",
        "name": "Benchmark Sample Dataset",
        "status": "published",
        "created_by": "system",
        "created_at": now_ts,
        "published_by": "system",
        "published_at": now_ts,
        "expires_at": None
    }

    mock_cursor.fetchone.side_effect = [corrupt_row, ds_row, repaired_row]

    valid_aggr = _make_mock_aggregates(500)
    with patch("src.repository.is_postgres_enabled", return_value=True):
        res = DatasetRepository.initialize_canonical_sample_if_absent(
            name="Benchmark Sample Dataset",
            aggregates=valid_aggr,
            cur=mock_cursor
        )

    # Verify FOR UPDATE was executed
    calls = [str(call) for call in mock_cursor.execute.call_args_list]
    assert any("FOR UPDATE" in c for c in calls)
    # Verify UPDATE was executed because aggregates were corrupt
    assert any("UPDATE public.analysis_results" in c for c in calls)
    assert res["analysis"]["aggregates"]["summary_kpis"]["total_cases"] == 500


# ==============================================================================
# 9. API Malformed Data Protection Tests
# ==============================================================================

def test_active_sample_retrieval_repairs_and_never_returns_malformed():
    """GET /api/v1/datasets/active must repair malformed sample data and never return corrupt JSON."""
    active_fn = _get_api_route("/api/v1/datasets/active", method="GET")
    analyst_user = UserContext(user_id="analyst_test", role=Role.ANALYST, auth_method="jwt")

    UserActiveDatasetRepository.set_sample(analyst_user.user_id)

    with _local_store_lock:
        _local_analyses["sample"] = {
            "dataset_id": "sample",
            "aggregates": {"corrupt": True}
        }

    resp = active_fn(user=analyst_user)
    assert resp["status"] == "success"
    assert resp["dataset_id"] == "sample"
    assert is_valid_canonical_aggregates(resp["analysis_result"]) is True
    assert "corrupt" not in resp["analysis_result"]


def test_active_sample_retrieval_fail_closed_empty_when_repair_impossible():
    """GET /api/v1/datasets/active returns empty response if sample is corrupt and repair produces invalid analysis."""
    active_fn = _get_api_route("/api/v1/datasets/active", method="GET")
    analyst_user = UserContext(user_id="analyst_test_fail", role=Role.ANALYST, auth_method="jwt")

    UserActiveDatasetRepository.set_sample(analyst_user.user_id)

    with _local_store_lock:
        _local_analyses["sample"] = {
            "dataset_id": "sample",
            "aggregates": {"corrupt": True}
        }

    with patch("src.api.ensure_sample_benchmark_initialized", return_value={"analysis": {"aggregates": {}}}):
        resp = active_fn(user=analyst_user)
        assert resp["status"] == "empty"
        assert resp["dataset_id"] is None
        assert resp["analysis_result"] is None


def test_direct_sample_retrieval_repairs_and_never_returns_malformed():
    """GET /api/v1/datasets/sample must repair malformed sample data and never return corrupt JSON."""
    get_dataset_fn = _get_api_route("/api/v1/datasets/{dataset_id}", method="GET")
    viewer_user = UserContext(user_id="viewer_test", role=Role.VIEWER, auth_method="jwt")

    DATA_STORE.registered_datasets["sample"] = {
        "dataset_id": "sample",
        "dataset_label": "Benchmark Sample Dataset",
        "analysis_result": {"corrupt": True},
        "is_published": True
    }

    resp = get_dataset_fn(dataset_id="sample", user=viewer_user)
    assert resp["status"] == "success"
    assert resp["dataset_id"] == "sample"
    assert is_valid_canonical_aggregates(resp["analysis_result"]) is True
    assert "corrupt" not in resp["analysis_result"]


def test_direct_sample_retrieval_raises_500_when_repair_fails():
    """GET /api/v1/datasets/sample must raise HTTP 500 if sample is corrupt and repair cannot produce valid data."""
    get_dataset_fn = _get_api_route("/api/v1/datasets/{dataset_id}", method="GET")
    viewer_user = UserContext(user_id="viewer_test_500", role=Role.VIEWER, auth_method="jwt")

    DATA_STORE.registered_datasets["sample"] = {
        "dataset_id": "sample",
        "dataset_label": "Benchmark Sample Dataset",
        "analysis_result": {"corrupt": True},
        "is_published": True
    }

    with patch("src.api.ensure_sample_benchmark_initialized", return_value={"analysis": {"aggregates": {}}}):
        with pytest.raises(HTTPException) as exc_info:
            get_dataset_fn(dataset_id="sample", user=viewer_user)
        assert exc_info.value.status_code == 500
        assert "Canonical sample benchmark aggregates are invalid" in exc_info.value.detail


def test_published_fallback_skips_malformed_sample():
    """_resolve_published_dataset_info skips corrupt sample aggregates rather than returning them as published."""
    with _local_store_lock:
        _local_datasets["sample"] = {
            "id": "sample",
            "name": "Benchmark Sample Dataset",
            "status": "published",
            "created_by": "system",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "published_by": "system",
            "published_at": datetime.now(timezone.utc).isoformat(),
            "expires_at": None
        }
        _local_analyses["sample"] = {
            "dataset_id": "sample",
            "aggregates": {"corrupt": True}
        }

    DATA_STORE.registered_datasets.clear()

    pub_info = _resolve_published_dataset_info()
    assert pub_info is None


def test_postgres_database_errors_propagate_fail_closed_in_active_endpoint():
    """Database exceptions in active sample retrieval propagate fail-closed when PostgreSQL is enabled."""
    active_fn = _get_api_route("/api/v1/datasets/active", method="GET")
    analyst_user = UserContext(user_id="analyst_pg_err", role=Role.ANALYST, auth_method="jwt")

    UserActiveDatasetRepository.set_sample(analyst_user.user_id)

    with patch("src.api.is_postgres_enabled", return_value=True):
        with patch("src.repository.AnalysisRepository.get_analysis", side_effect=RuntimeError("PostgreSQL connection dropped")):
            with pytest.raises(RuntimeError) as exc_info:
                active_fn(user=analyst_user)
            assert "PostgreSQL connection dropped" in str(exc_info.value)


def test_reconcile_with_persistent_storage_propagates_exception_when_postgres_enabled():
    """Phase 2.2B-2B.5B.2-C1: _reconcile_with_persistent_storage propagates database exceptions when PostgreSQL is enabled."""
    with patch("src.api.is_postgres_enabled", return_value=True):
        with patch("src.repository.DatasetRepository.list_datasets", side_effect=RuntimeError("PostgreSQL connection timeout during reconciliation")):
            with pytest.raises(RuntimeError) as exc_info:
                DATA_STORE._reconcile_with_persistent_storage()
            assert "PostgreSQL connection timeout during reconciliation" in str(exc_info.value)


def test_reconcile_with_persistent_storage_suppresses_when_postgres_disabled():
    """Phase 2.2B-2B.5B.2-C1: _reconcile_with_persistent_storage does not raise when PostgreSQL is disabled."""
    # When PostgreSQL is disabled, _reconcile_with_persistent_storage returns early without error
    with patch("src.api.is_postgres_enabled", return_value=False):
        # Even if list_datasets would fail, it is never called and no error is raised
        with patch("src.repository.DatasetRepository.list_datasets", side_effect=RuntimeError("Should not be called")):
            DATA_STORE._reconcile_with_persistent_storage()


def test_reconcile_with_persistent_storage_success_behavior_remains_unchanged():
    """Phase 2.2B-2B.5B.2-C1: Successful reconciliation populates in-memory registry as expected."""
    DatasetRepository.save_dataset("sample", "Benchmark Sample Dataset (500 cases)", "system", status="published")
    AnalysisRepository.save_analysis("sample", aggregates=_make_mock_aggregates(500))

    with patch("src.api.is_postgres_enabled", return_value=True):
        DATA_STORE._reconcile_with_persistent_storage()

    assert "sample" in DATA_STORE.registered_datasets
    assert DATA_STORE.registered_datasets["sample"]["total_cases"] == 500

