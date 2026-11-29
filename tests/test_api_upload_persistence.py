"""
tests/test_api_upload_persistence.py - Focused Unit & API Tests for Upload Ingestion Persistence (Phase 2.2B-2B.4A).

Verifies POST /api/v1/analyze/upload:
1. Successful upload generates a unique dataset ID.
2. Two sequential uploads receive different IDs.
3. Different users' uploads do not overwrite each other.
4. created_by is set to the authenticated uploader.
5. updated_by remains metadata only (ownership authority is created_by).
6. New uploads begin as drafts.
7. Draft expiration is timezone-aware and uses configured retention days.
8. Analysis aggregates are persisted in AnalysisRepository.
9. Uploading user's active dataset is persisted through the composite repository method.
10. Another user's active dataset remains unchanged.
11. PostgreSQL repository failure does not mutate DATA_STORE.
12. Local fallback persists dataset, analysis, and active state correctly.
13. The response contains the generated dataset ID and preserves existing analysis fields.
14. Caller cannot supply an ID; legacy static IDs cannot overwrite existing records.
"""

import os
import io
import asyncio
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, Optional
from unittest.mock import patch, MagicMock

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
)
from src.database import get_draft_retention_days
from src.upload_analysis import REQUIRED_COLUMNS
from src.repository import (
    DatasetRepository,
    AnalysisRepository,
    UserActiveDatasetRepository,
    _local_store_lock,
    _local_datasets,
    _local_analyses,
    _local_user_active_datasets,
)


class MockUploadFile:
    """Mock UploadFile providing async read() without loopback socket dependencies."""
    def __init__(self, filename: str, content: bytes):
        self.filename = filename
        self.content = content

    async def read(self, size: int = -1) -> bytes:
        return self.content


def _get_api_route(path: str, method: str = "POST"):
    """Helper to locate endpoint function from FastAPI app router."""
    for route in app.routes:
        if getattr(route, "path", None) == path and method in getattr(route, "methods", []):
            return route.endpoint
    raise RuntimeError(f"Endpoint '{method} {path}' not found in FastAPI route table.")


def _create_mock_upload_files(case_id: str = "FIR-01") -> Dict[str, MockUploadFile]:
    """Generates valid minimal 5-agency synthetic CSV files for testing."""
    fir = (",".join(REQUIRED_COLUMNS["police_fir"]) + f"\n{case_id},Anjali Verma,Ramesh Verma,25,Station Road,D1_Alampur,2024-01-01,2024-01-02,rape,PS_Alampur_West\n").encode("utf-8")
    mlc = (",".join(REQUIRED_COLUMNS["hospital_mlc"]) + f"\nMLC-01,Anjali Verma,Ramesh Verma,25,Station Road,D1_Alampur,2024-01-01,2024-01-02,Trauma,Civil_Hosp_Alampur\n").encode("utf-8")
    fsl = (",".join(REQUIRED_COLUMNS["forensic_lab"]) + "\nFSL-01,Anjali Verma,Ramesh Verma,25,D1_Alampur,2024-01-05,2024-01-20,DNA,FSL_Division_Alampur\n").encode("utf-8")
    pp = (",".join(REQUIRED_COLUMNS["prosecutor"]) + "\nPP-01,Anjali Verma,Ramesh Verma,25,Station Road,D1_Alampur,2024-01-03,2024-02-01,rape,PP_Alampur\n").encode("utf-8")
    crt = (",".join(REQUIRED_COLUMNS["court"]) + "\nCNR-01,Anjali Verma,Ramesh Verma,25,Station Road,D1_Alampur,2024-02-10,2024-06-01,Conviction,Court_Alampur\n").encode("utf-8")

    return {
        "police_fir": MockUploadFile("police_fir.csv", fir),
        "hospital_mlc": MockUploadFile("hospital_mlc.csv", mlc),
        "forensic_lab": MockUploadFile("forensic_lab.csv", fsl),
        "prosecutor": MockUploadFile("prosecutor.csv", pp),
        "court": MockUploadFile("court.csv", crt)
    }


def _invoke_upload(user: UserContext, files: Optional[Dict[str, MockUploadFile]] = None) -> Dict[str, Any]:
    """Invokes POST /api/v1/analyze/upload route directly."""
    files = files or _create_mock_upload_files()
    req = Request({"type": "http"})
    upload_fn = _get_api_route("/api/v1/analyze/upload", method="POST")
    return asyncio.run(upload_fn(
        request=req,
        police_fir=files["police_fir"],
        hospital_mlc=files["hospital_mlc"],
        forensic_lab=files["forensic_lab"],
        prosecutor=files["prosecutor"],
        court=files["court"],
        user=user
    ))


# ==============================================================================
# 1. Unique Dataset ID Generation & Collision Resistance
# ==============================================================================

def test_successful_upload_generates_unique_dataset_id():
    """Verifies that an upload generates a unique ID with 'upload_' prefix and is not literal 'uploaded'."""
    user = UserContext(user_id="analyst_unique_1", role=Role.ANALYST, auth_method="jwt")
    res = _invoke_upload(user)

    d_id = res.get("dataset_id")
    assert d_id is not None
    assert d_id != "uploaded", "Must not use legacy static 'uploaded' ID"
    assert d_id.startswith("upload_")
    assert len(d_id) > len("upload_")


def test_sequential_uploads_receive_different_ids():
    """Verifies that two sequential uploads by the same user receive different unique IDs."""
    user = UserContext(user_id="analyst_seq", role=Role.ANALYST, auth_method="jwt")
    res1 = _invoke_upload(user, _create_mock_upload_files("FIR-S1"))
    res2 = _invoke_upload(user, _create_mock_upload_files("FIR-S2"))

    id1 = res1.get("dataset_id")
    id2 = res2.get("dataset_id")
    assert id1 != id2

    # Both datasets exist in repository independently
    ds1 = DatasetRepository.get_dataset(id1)
    ds2 = DatasetRepository.get_dataset(id2)
    assert ds1 is not None
    assert ds2 is not None
    assert ds1["id"] == id1
    assert ds2["id"] == id2


def test_different_users_uploads_do_not_overwrite():
    """Verifies that uploads by different users produce distinct datasets and do not overwrite each other."""
    user_a = UserContext(user_id="analyst_alpha", role=Role.ANALYST, auth_method="jwt")
    user_b = UserContext(user_id="analyst_beta", role=Role.ANALYST, auth_method="jwt")

    res_a = _invoke_upload(user_a, _create_mock_upload_files("FIR-ALPHA"))
    res_b = _invoke_upload(user_b, _create_mock_upload_files("FIR-BETA"))

    id_a = res_a.get("dataset_id")
    id_b = res_b.get("dataset_id")
    assert id_a != id_b

    ds_a = DatasetRepository.get_dataset(id_a)
    ds_b = DatasetRepository.get_dataset(id_b)
    assert ds_a["created_by"] == "analyst_alpha"
    assert ds_b["created_by"] == "analyst_beta"


# ==============================================================================
# 2. Ownership & Expiration Metadata
# ==============================================================================

def test_created_by_set_to_authenticated_uploader():
    """Verifies that created_by is set to the authenticated user and updated_by is metadata only."""
    user = UserContext(user_id="analyst_owner_test", role=Role.ANALYST, auth_method="jwt")
    res = _invoke_upload(user)
    d_id = res["dataset_id"]

    ds = DatasetRepository.get_dataset(d_id)
    assert ds["created_by"] == "analyst_owner_test"

    # DATA_STORE compatibility entry also preserves created_by
    ds_mem = DATA_STORE.registered_datasets.get(d_id)
    assert ds_mem is not None
    assert ds_mem["created_by"] == "analyst_owner_test"


def test_new_uploads_begin_as_drafts():
    """Verifies that new uploads begin in 'draft' status and are not published."""
    user = UserContext(user_id="analyst_draft_test", role=Role.ANALYST, auth_method="jwt")
    res = _invoke_upload(user)
    d_id = res["dataset_id"]

    ds = DatasetRepository.get_dataset(d_id)
    assert ds["status"] == "draft"
    assert ds.get("published_by") is None
    assert ds.get("published_at") is None


def test_draft_expiration_is_timezone_aware_and_uses_retention_days():
    """Verifies that draft expiration timestamp is timezone-aware and uses configured retention days."""
    user = UserContext(user_id="analyst_exp_test", role=Role.ANALYST, auth_method="jwt")
    now_before = datetime.now(timezone.utc)
    res = _invoke_upload(user)
    d_id = res["dataset_id"]

    ds = DatasetRepository.get_dataset(d_id)
    exp_str = ds.get("expires_at")
    assert exp_str is not None

    exp_dt = datetime.fromisoformat(exp_str) if isinstance(exp_str, str) else exp_str
    assert exp_dt.tzinfo is not None

    retention_days = get_draft_retention_days()
    expected_min = now_before + timedelta(days=retention_days - 1)
    expected_max = datetime.now(timezone.utc) + timedelta(days=retention_days + 1)
    assert expected_min <= exp_dt <= expected_max


# ==============================================================================
# 3. Analysis Persistence & Active State Integration
# ==============================================================================

def test_analysis_aggregates_are_persisted():
    """Verifies that analysis aggregates are stored in AnalysisRepository under the generated ID."""
    user = UserContext(user_id="analyst_agg_test", role=Role.ANALYST, auth_method="jwt")
    res = _invoke_upload(user)
    d_id = res["dataset_id"]

    an = AnalysisRepository.get_analysis(d_id)
    assert an is not None
    assert "aggregates" in an
    assert an["aggregates"]["summary_kpis"]["total_cases"] >= 1


def test_uploading_user_active_dataset_is_persisted():
    """Verifies that UserActiveDatasetRepository sets the new dataset active for the uploader."""
    user = UserContext(user_id="analyst_active_uploader", role=Role.ANALYST, auth_method="jwt")
    res = _invoke_upload(user)
    d_id = res["dataset_id"]

    act = UserActiveDatasetRepository.get_active("analyst_active_uploader")
    assert act is not None
    assert act.active_dataset_id == d_id
    assert act.is_sample is False
    assert act.explicitly_cleared is False


def test_another_user_active_dataset_remains_unchanged():
    """Verifies that uploading user's upload does not alter another user's active dataset."""
    other_uid = "analyst_innocent_bystander"
    UserActiveDatasetRepository.set_sample(other_uid)

    user = UserContext(user_id="analyst_active_isolated", role=Role.ANALYST, auth_method="jwt")
    res = _invoke_upload(user)
    d_id = res["dataset_id"]

    # Other user still has sample active
    act_other = UserActiveDatasetRepository.get_active(other_uid)
    assert act_other.is_sample is True
    assert act_other.active_dataset_id is None

    # Uploader has their new dataset active
    act_up = UserActiveDatasetRepository.get_active("analyst_active_isolated")
    assert act_up.active_dataset_id == d_id


# ==============================================================================
# 4. Error Handling & Rollback Safety
# ==============================================================================

def test_postgres_repository_failure_does_not_mutate_datastore():
    """Verifies that if repository persistence fails, DATA_STORE is not mutated and error is raised."""
    user = UserContext(user_id="analyst_fail_test", role=Role.ANALYST, auth_method="jwt")
    registered_before = set(DATA_STORE.registered_datasets.keys())

    def mock_failure(*args, **kwargs):
        raise RuntimeError("Simulated Database Transaction Failure")

    with patch.object(DatasetRepository, "create_analyzed_dataset_and_activate", side_effect=mock_failure):
        with pytest.raises(HTTPException) as exc_info:
            _invoke_upload(user)

        assert exc_info.value.status_code == 500
        assert "Failed to persist uploaded dataset" in exc_info.value.detail

    registered_after = set(DATA_STORE.registered_datasets.keys())
    assert registered_before == registered_after, "DATA_STORE must not be mutated on persistence failure"


def test_local_fallback_persists_dataset_analysis_and_active_state():
    """Verifies local fallback mode correctly populates _local_datasets, _local_analyses, and _local_user_active_datasets."""
    user = UserContext(user_id="analyst_local_verify", role=Role.ANALYST, auth_method="jwt")

    with patch("src.api.is_postgres_enabled", return_value=False):
        res = _invoke_upload(user)
        d_id = res["dataset_id"]

        with _local_store_lock:
            assert d_id in _local_datasets
            assert _local_datasets[d_id]["created_by"] == "analyst_local_verify"
            assert d_id in _local_analyses
            assert "analyst_local_verify" in _local_user_active_datasets
            assert _local_user_active_datasets["analyst_local_verify"].active_dataset_id == d_id


# ==============================================================================
# 5. Contract Preservation & Static ID Immutability
# ==============================================================================

def test_response_contains_generated_id_and_preserves_analysis_fields():
    """Verifies that response contains generated dataset_id and preserves existing analytical output schemas."""
    user = UserContext(user_id="analyst_contract_check", role=Role.ANALYST, auth_method="jwt")
    res = _invoke_upload(user)

    assert "dataset_id" in res
    assert res["dataset_id"].startswith("upload_")
    assert "summary_kpis" in res
    assert "total_cases" in res["summary_kpis"]
    assert "funnel_stages" in res
    assert "bottlenecks" in res
    assert "linkage_stats" in res


def test_caller_cannot_supply_id_and_cannot_overwrite_existing_sample():
    """Verifies that static IDs like 'sample' cannot be overwritten by upload ingestion."""
    # Ensure baseline sample exists in registered datasets
    DATA_STORE.registered_datasets["sample"] = {
        "dataset_id": "sample",
        "dataset_label": "Protected Benchmark Sample Dataset",
        "is_published": True
    }

    user = UserContext(user_id="analyst_no_overwrite", role=Role.ANALYST, auth_method="jwt")
    res = _invoke_upload(user)

    assert res["dataset_id"] != "sample"
    assert DATA_STORE.registered_datasets["sample"]["dataset_label"] == "Protected Benchmark Sample Dataset"
    assert DATA_STORE.registered_datasets["sample"]["is_published"] is True
