"""
tests/test_user_active_repo_unit.py - Isolated Unit Tests for UserActiveDatasetRepository & Fingerprint.

Phase 2.2B-1 Scope:
1. UserActiveDatasetRecord dataclass and serialization.
2. UserActiveDatasetRepository in-memory operations and state transitions.
3. Strict enforcement of chk_user_active_state_consistency constraint rules.
4. Deterministic compute_dataset_version_fingerprint calculation and cache invalidation triggers.
5. Strict fail-closed fallback rejection in production, staging, and hosted environments.
6. Database operational error handling (no silent RAM degradation).
7. Transaction cursor passing for atomic composite operations.
"""

import os
import pytest
from unittest.mock import patch, MagicMock
from datetime import datetime, timezone, timedelta

from src.repository import (
    UserActiveDatasetRecord,
    UserActiveDatasetRepository,
    DatasetRepository,
    AnalysisRepository,
    validate_user_active_state,
    compute_dataset_version_fingerprint,
    _local_user_active_datasets,
    _local_datasets,
    _local_analyses,
    _local_store_lock
)


@pytest.fixture(autouse=True)
def clean_in_memory_stores(monkeypatch):
    """Ensures test environment is explicitly set to test mode and in-memory stores are pristine."""
    monkeypatch.setenv("FASTAPI_ENV", "test")
    monkeypatch.delenv("CASELENS_ENV", raising=False)
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.delenv("NODE_ENV", raising=False)
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.delenv("RENDER_SERVICE_ID", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with _local_store_lock:
        _local_user_active_datasets.clear()
        _local_datasets.clear()
        _local_analyses.clear()

    yield

    with _local_store_lock:
        _local_user_active_datasets.clear()
        _local_datasets.clear()
        _local_analyses.clear()


# ==============================================================================
# 1. State Consistency & Constraint Rule Tests
# ==============================================================================

class TestStateConsistencyRules:
    def test_valid_state_branch_1_explicitly_cleared(self):
        """Branch 1: explicitly_cleared = TRUE AND active_dataset_id IS NULL AND is_sample = FALSE"""
        validate_user_active_state(
            user_id="user_123",
            active_dataset_id=None,
            is_sample=False,
            explicitly_cleared=True
        )

    def test_valid_state_branch_2_sample_selected(self):
        """Branch 2: explicitly_cleared = FALSE AND active_dataset_id IS NULL AND is_sample = TRUE"""
        validate_user_active_state(
            user_id="user_123",
            active_dataset_id=None,
            is_sample=True,
            explicitly_cleared=False
        )

    def test_valid_state_branch_3_custom_dataset_active(self):
        """Branch 3: explicitly_cleared = FALSE AND active_dataset_id IS NOT NULL AND is_sample = FALSE"""
        validate_user_active_state(
            user_id="user_123",
            active_dataset_id="ds_abc_456",
            is_sample=False,
            explicitly_cleared=False
        )

    def test_valid_state_branch_4_initial_unselected(self):
        """Branch 4: explicitly_cleared = FALSE AND active_dataset_id IS NULL AND is_sample = FALSE"""
        validate_user_active_state(
            user_id="user_123",
            active_dataset_id=None,
            is_sample=False,
            explicitly_cleared=False
        )

    def test_invalid_empty_user_id(self):
        """user_id must be non-empty string."""
        with pytest.raises(ValueError, match="user_id must be a non-empty string"):
            validate_user_active_state(
                user_id="",
                active_dataset_id=None,
                is_sample=False,
                explicitly_cleared=False
            )

        with pytest.raises(ValueError, match="user_id must be a non-empty string"):
            validate_user_active_state(
                user_id="   ",
                active_dataset_id=None,
                is_sample=False,
                explicitly_cleared=False
            )

    def test_invalid_active_id_with_explicitly_cleared(self):
        """Cannot have both active_dataset_id and explicitly_cleared=True."""
        with pytest.raises(ValueError, match="Violates chk_user_active_state_consistency"):
            validate_user_active_state(
                user_id="user_123",
                active_dataset_id="ds_1",
                is_sample=False,
                explicitly_cleared=True
            )

    def test_invalid_active_id_with_is_sample(self):
        """Cannot have both active_dataset_id and is_sample=True."""
        with pytest.raises(ValueError, match="Violates chk_user_active_state_consistency"):
            validate_user_active_state(
                user_id="user_123",
                active_dataset_id="ds_1",
                is_sample=True,
                explicitly_cleared=False
            )

    def test_invalid_sample_and_cleared_both_true(self):
        """Cannot have both is_sample=True and explicitly_cleared=True."""
        with pytest.raises(ValueError, match="Violates chk_user_active_state_consistency"):
            validate_user_active_state(
                user_id="user_123",
                active_dataset_id=None,
                is_sample=True,
                explicitly_cleared=True
            )


# ==============================================================================
# 2. Repository In-Memory State Transitions & Upsert Behavior
# ==============================================================================

class TestUserActiveDatasetRepositoryTransitions:
    def test_initial_state_for_unknown_user(self):
        """Unknown user has no active dataset record (returns None)."""
        rec = UserActiveDatasetRepository.get_active("unknown_user")
        assert rec is None

    def test_set_active_dataset(self):
        """Setting active dataset stores custom dataset ID with flags false."""
        DatasetRepository.save_dataset("ds_north_2026", name="North 2026", created_by="analyst_1")
        rec = UserActiveDatasetRepository.set_active("analyst_1", "ds_north_2026")
        assert rec.user_id == "analyst_1"
        assert rec.active_dataset_id == "ds_north_2026"
        assert rec.is_sample is False
        assert rec.explicitly_cleared is False
        assert isinstance(rec.updated_at, datetime)

        fetched = UserActiveDatasetRepository.get_active("analyst_1")
        assert fetched is not None
        assert fetched.active_dataset_id == "ds_north_2026"

    def test_switch_active_dataset(self):
        """Switching to another dataset updates the existing user record in place."""
        DatasetRepository.save_dataset("ds_1", name="Dataset 1", created_by="analyst_1")
        DatasetRepository.save_dataset("ds_2", name="Dataset 2", created_by="analyst_1")
        UserActiveDatasetRepository.set_active("analyst_1", "ds_1")
        rec = UserActiveDatasetRepository.set_active("analyst_1", "ds_2")
        assert rec.active_dataset_id == "ds_2"
        assert rec.is_sample is False
        assert rec.explicitly_cleared is False

        # Verify only 1 record exists for analyst_1
        with _local_store_lock:
            assert len(_local_user_active_datasets) == 1

    def test_set_sample_dataset(self):
        """Activating benchmark sample clears active_dataset_id and sets is_sample=True."""
        DatasetRepository.save_dataset("ds_1", name="Dataset 1", created_by="analyst_1")
        UserActiveDatasetRepository.set_active("analyst_1", "ds_1")
        rec = UserActiveDatasetRepository.set_sample("analyst_1")
        assert rec.user_id == "analyst_1"
        assert rec.active_dataset_id is None
        assert rec.is_sample is True
        assert rec.explicitly_cleared is False

    def test_explicit_clear(self):
        """Explicit clearing sets explicitly_cleared=True and clears dataset ID & sample flag."""
        UserActiveDatasetRepository.set_sample("analyst_1")
        rec = UserActiveDatasetRepository.clear_active("analyst_1")
        assert rec.user_id == "analyst_1"
        assert rec.active_dataset_id is None
        assert rec.is_sample is False
        assert rec.explicitly_cleared is True

    def test_reset_to_initial(self):
        """Reset to initial state sets active_dataset_id=None, is_sample=False, explicitly_cleared=False."""
        UserActiveDatasetRepository.clear_active("analyst_1")
        rec = UserActiveDatasetRepository.reset_to_initial("analyst_1")
        assert rec.active_dataset_id is None
        assert rec.is_sample is False
        assert rec.explicitly_cleared is False

    def test_cross_user_isolation(self):
        """User A activating a dataset has zero effect on User B."""
        DatasetRepository.save_dataset("ds_secret_a", name="Secret A", created_by="user_a")
        UserActiveDatasetRepository.set_active("user_a", "ds_secret_a")
        UserActiveDatasetRepository.set_sample("user_b")

        rec_a = UserActiveDatasetRepository.get_active("user_a")
        rec_b = UserActiveDatasetRepository.get_active("user_b")

        assert rec_a.active_dataset_id == "ds_secret_a"
        assert rec_a.is_sample is False

        assert rec_b.active_dataset_id is None
        assert rec_b.is_sample is True

    def test_reject_nonexistent_dataset_in_fallback_mode(self):
        """In fallback mode, activating a dataset that does not exist in _local_datasets must raise ValueError."""
        with pytest.raises(ValueError, match="Dataset 'ds_nonexistent' does not exist"):
            UserActiveDatasetRepository.set_active("user_1", "ds_nonexistent")

    def test_delete_dataset_cascades_active_user_to_initial_state(self):
        """When an active dataset is deleted, matching active-dataset references transition to initial unselected state."""
        DatasetRepository.save_dataset("ds_target", name="Target Dataset", created_by="user_1")
        UserActiveDatasetRepository.set_active("user_1", "ds_target")

        act_before = UserActiveDatasetRepository.get_active("user_1")
        assert act_before.active_dataset_id == "ds_target"

        deleted = DatasetRepository.delete_dataset("ds_target")
        assert deleted is True

        act_after = UserActiveDatasetRepository.get_active("user_1")
        assert act_after is not None
        assert act_after.active_dataset_id is None
        assert act_after.is_sample is False
        assert act_after.explicitly_cleared is False

    def test_delete_dataset_preserves_other_users_active_selections(self):
        """Deleting dataset A transitions user A's state but preserves user B (dataset B) and user C (sample)."""
        DatasetRepository.save_dataset("ds_a", name="Dataset A", created_by="user_a")
        DatasetRepository.save_dataset("ds_b", name="Dataset B", created_by="user_b")

        UserActiveDatasetRepository.set_active("user_a", "ds_a")
        UserActiveDatasetRepository.set_active("user_b", "ds_b")
        UserActiveDatasetRepository.set_sample("user_c")

        DatasetRepository.delete_dataset("ds_a")

        act_a = UserActiveDatasetRepository.get_active("user_a")
        act_b = UserActiveDatasetRepository.get_active("user_b")
        act_c = UserActiveDatasetRepository.get_active("user_c")

        # user_a should be reset to initial unselected state
        assert act_a.active_dataset_id is None
        assert act_a.is_sample is False
        assert act_a.explicitly_cleared is False

        # user_b must be preserved
        assert act_b.active_dataset_id == "ds_b"
        assert act_b.is_sample is False
        assert act_b.explicitly_cleared is False

        # user_c must be preserved
        assert act_c.active_dataset_id is None
        assert act_c.is_sample is True
        assert act_c.explicitly_cleared is False

    def test_record_to_dict_serialization(self):
        """UserActiveDatasetRecord.to_dict formats all fields with ISO timestamp string."""
        now_ts = datetime.now(timezone.utc)
        rec = UserActiveDatasetRecord(
            user_id="user_test",
            active_dataset_id="ds_test",
            is_sample=False,
            explicitly_cleared=False,
            updated_at=now_ts
        )
        d = rec.to_dict()
        assert d["user_id"] == "user_test"
        assert d["active_dataset_id"] == "ds_test"
        assert d["is_sample"] is False
        assert d["explicitly_cleared"] is False
        assert d["updated_at"] == now_ts.isoformat()


# ==============================================================================
# 3. Fail-Closed Security & Environment Fallback Rejection
# ==============================================================================

class TestFallbackSafetyEnforcement:
    def test_fallback_blocked_in_production(self, monkeypatch):
        """In-memory fallback MUST raise RuntimeError when CASELENS_ENV=production."""
        monkeypatch.setenv("CASELENS_ENV", "production")
        with pytest.raises(RuntimeError, match="FATAL SECURITY VIOLATION"):
            UserActiveDatasetRepository.set_active("user_1", "ds_1")

    def test_fallback_blocked_in_staging(self, monkeypatch):
        """In-memory fallback MUST raise RuntimeError when CASELENS_ENV=staging."""
        monkeypatch.setenv("CASELENS_ENV", "staging")
        with pytest.raises(RuntimeError, match="FATAL SECURITY VIOLATION"):
            UserActiveDatasetRepository.get_active("user_1")

    def test_fallback_blocked_in_hosted_render(self, monkeypatch):
        """In-memory fallback MUST raise RuntimeError when RENDER=true."""
        monkeypatch.setenv("RENDER", "true")
        with pytest.raises(RuntimeError, match="FATAL SECURITY VIOLATION"):
            UserActiveDatasetRepository.set_sample("user_1")

    def test_fallback_blocked_in_render_service(self, monkeypatch):
        """In-memory fallback MUST raise RuntimeError when RENDER_SERVICE_ID is set."""
        monkeypatch.setenv("RENDER_SERVICE_ID", "srv-abc1234")
        with pytest.raises(RuntimeError, match="FATAL SECURITY VIOLATION"):
            UserActiveDatasetRepository.clear_active("user_1")

    def test_fallback_blocked_in_unverified_environment(self, monkeypatch):
        """In-memory fallback MUST raise RuntimeError when environment is unset/unrecognized."""
        monkeypatch.delenv("FASTAPI_ENV", raising=False)
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        with pytest.raises(RuntimeError, match="FATAL SECURITY VIOLATION"):
            UserActiveDatasetRepository.set_active("user_1", "ds_1")


# ==============================================================================
# 4. Deterministic Version Fingerprint & Cache Invalidation Rules
# ==============================================================================

class TestDatasetVersionFingerprint:
    def test_fingerprint_determinism(self):
        """Same metadata yields identical fingerprint every time."""
        ds_meta = {
            "id": "ds_123",
            "status": "draft",
            "created_at": "2026-11-20T10:00:00Z",
            "published_at": None
        }
        an_meta = {"created_at": "2026-11-20T10:05:00Z"}

        fp1 = compute_dataset_version_fingerprint(ds_meta, an_meta)
        fp2 = compute_dataset_version_fingerprint(ds_meta, an_meta)
        assert fp1 == fp2
        assert len(fp1) == 16

    def test_fingerprint_changes_on_publication(self):
        """Publication status and timestamp change MUST change fingerprint."""
        draft_meta = {
            "id": "ds_123",
            "status": "draft",
            "created_at": "2026-11-20T10:00:00Z",
            "published_at": None
        }
        published_meta = {
            "id": "ds_123",
            "status": "published",
            "created_at": "2026-11-20T10:00:00Z",
            "published_at": "2026-11-25T14:30:00Z"
        }
        an_meta = {"created_at": "2026-11-20T10:05:00Z"}

        fp_draft = compute_dataset_version_fingerprint(draft_meta, an_meta)
        fp_pub = compute_dataset_version_fingerprint(published_meta, an_meta)
        assert fp_draft != fp_pub

    def test_fingerprint_changes_on_unpublication(self):
        """Revoking publication MUST change fingerprint back/away from published fingerprint."""
        published_meta = {
            "id": "ds_123",
            "status": "published",
            "created_at": "2026-11-20T10:00:00Z",
            "published_at": "2026-11-25T14:30:00Z"
        }
        unpublished_meta = {
            "id": "ds_123",
            "status": "draft",
            "created_at": "2026-11-20T10:00:00Z",
            "published_at": None
        }
        an_meta = {"created_at": "2026-11-20T10:05:00Z"}

        fp_pub = compute_dataset_version_fingerprint(published_meta, an_meta)
        fp_unpub = compute_dataset_version_fingerprint(unpublished_meta, an_meta)
        assert fp_pub != fp_unpub

    def test_fingerprint_changes_on_reanalysis(self):
        """Re-running analysis with new created_at MUST change fingerprint."""
        ds_meta = {
            "id": "ds_123",
            "status": "published",
            "created_at": "2026-11-20T10:00:00Z",
            "published_at": "2026-11-25T14:30:00Z"
        }
        an_v1 = {"created_at": "2026-11-20T10:05:00Z"}
        an_v2 = {"created_at": "2026-11-25T18:00:00Z"}

        fp1 = compute_dataset_version_fingerprint(ds_meta, an_v1)
        fp2 = compute_dataset_version_fingerprint(ds_meta, an_v2)
        assert fp1 != fp2

    def test_fingerprint_ignores_name_and_expiration(self):
        """Display name and retention expiration do NOT change fingerprint (analytical invariant)."""
        meta1 = {
            "id": "ds_123",
            "name": "Original Name",
            "status": "draft",
            "created_at": "2026-11-20T10:00:00Z",
            "published_at": None,
            "expires_at": "2026-11-27T10:00:00Z"
        }
        meta2 = {
            "id": "ds_123",
            "name": "Renamed Dataset By Admin",
            "status": "draft",
            "created_at": "2026-11-20T10:00:00Z",
            "published_at": None,
            "expires_at": "2026-12-05T10:00:00Z"
        }
        an_meta = {"created_at": "2026-11-20T10:05:00Z"}

        fp1 = compute_dataset_version_fingerprint(meta1, an_meta)
        fp2 = compute_dataset_version_fingerprint(meta2, an_meta)
        assert fp1 == fp2, "Fingerprint must not thrash on name or expiration updates."

    def test_fingerprint_null_and_missing_metadata_consistency(self):
        """Missing keys, None values, and empty strings for optional timestamps produce identical fingerprints."""
        meta_missing = {
            "id": "ds_canon_1",
            "status": "draft",
            "created_at": "2026-11-20T10:00:00Z"
        }
        meta_none = {
            "id": "ds_canon_1",
            "status": "draft",
            "created_at": "2026-11-20T10:00:00Z",
            "published_at": None
        }
        meta_empty = {
            "id": "ds_canon_1",
            "status": "draft",
            "created_at": "2026-11-20T10:00:00Z",
            "published_at": ""
        }

        fp_missing = compute_dataset_version_fingerprint(meta_missing, None)
        fp_none = compute_dataset_version_fingerprint(meta_none, {})
        fp_empty = compute_dataset_version_fingerprint(meta_empty, {"created_at": None})
        fp_empty_str = compute_dataset_version_fingerprint(meta_empty, {"created_at": ""})

        assert fp_missing == fp_none == fp_empty == fp_empty_str
        assert len(fp_missing) == 16

    def test_fingerprint_delimiter_ambiguity_collision_resistance(self):
        """
        Proves that distinct field combinations that would collide under naive delimiter joining
        produce strictly distinct fingerprints under canonical JSON serialization.
        """
        # Scenario 1: delimiter '|' sliding across field boundaries
        # In naive pipe format: "ds_1|draft" + "draft" -> "ds_1|draft|draft|..."
        # vs "ds_1" + "draft|draft" -> "ds_1|draft|draft|..."
        combo_1 = {
            "id": "ds_1|draft",
            "status": "draft",
            "created_at": "2026-11-20T10:00:00Z",
            "published_at": None
        }
        combo_2 = {
            "id": "ds_1",
            "status": "draft|draft",
            "created_at": "2026-11-20T10:00:00Z",
            "published_at": None
        }
        fp_1 = compute_dataset_version_fingerprint(combo_1, None)
        fp_2 = compute_dataset_version_fingerprint(combo_2, None)
        assert fp_1 != fp_2, "Delimiter-containing values must not collide across fields."

        # Scenario 2: values containing JSON syntax characters (quotes, colons, commas, braces)
        special_meta_1 = {
            "id": 'ds_{"status": "published"}',
            "status": "draft",
            "created_at": "2026-11-20T10:00:00Z",
            "published_at": None
        }
        special_meta_2 = {
            "id": 'ds_clean',
            "status": "published",
            "created_at": "2026-11-20T10:00:00Z",
            "published_at": None
        }
        fp_s1 = compute_dataset_version_fingerprint(special_meta_1, None)
        fp_s2 = compute_dataset_version_fingerprint(special_meta_2, None)
        assert fp_s1 != fp_s2

    def test_fingerprint_invalidation_lifecycle(self):
        """Tests full lifecycle invalidation: draft -> published -> unpublished -> re-analyzed."""
        draft_meta = {
            "id": "ds_lifecycle",
            "status": "draft",
            "created_at": "2026-11-20T10:00:00Z",
            "published_at": None
        }
        an_v1 = {"created_at": "2026-11-20T10:05:00Z"}
        fp_draft = compute_dataset_version_fingerprint(draft_meta, an_v1)

        # 1. Publish dataset
        pub_meta = dict(draft_meta, status="published", published_at="2026-11-21T09:00:00Z")
        fp_pub = compute_dataset_version_fingerprint(pub_meta, an_v1)
        assert fp_pub != fp_draft

        # 2. Unpublish dataset
        unpub_meta = dict(draft_meta, status="draft", published_at=None)
        fp_unpub = compute_dataset_version_fingerprint(unpub_meta, an_v1)
        assert fp_unpub == fp_draft
        assert fp_unpub != fp_pub

        # 3. Re-analysis
        an_v2 = {"created_at": "2026-11-22T15:30:00Z"}
        fp_reanalyzed = compute_dataset_version_fingerprint(pub_meta, an_v2)
        assert fp_reanalyzed != fp_pub
        assert fp_reanalyzed != fp_draft


# ==============================================================================
# 5. Composite Transaction & Cursor Passing
# ==============================================================================

class TestCompositeTransactionCompatibility:
    def test_create_analyzed_dataset_and_activate_fallback(self):
        """Tests that create_analyzed_dataset_and_activate creates all 3 records atomically in fallback mode."""
        res = DatasetRepository.create_analyzed_dataset_and_activate(
            dataset_id="ds_atomic_1",
            name="Atomic Dataset Test",
            user_id="analyst_test",
            analysis_aggregates={"summary_kpis": {"total_cases": 150}}
        )

        assert res["status"] == "success"
        assert res["dataset_id"] == "ds_atomic_1"

        # Verify dataset metadata exists
        ds = DatasetRepository.get_dataset("ds_atomic_1")
        assert ds is not None
        assert ds["name"] == "Atomic Dataset Test"
        assert ds["created_by"] == "analyst_test"
        assert ds["status"] == "draft"

        # Verify analysis results exist
        an = AnalysisRepository.get_analysis("ds_atomic_1")
        assert an is not None
        assert an["aggregates"]["summary_kpis"]["total_cases"] == 150

        # Verify user active dataset was set
        act = UserActiveDatasetRepository.get_active("analyst_test")
        assert act is not None
        assert act.active_dataset_id == "ds_atomic_1"
        assert act.is_sample is False
        assert act.explicitly_cleared is False

    def test_cursor_passing_in_mocked_db_mode(self):
        """Tests that passing a shared cursor cur executes on that cursor without opening extra contexts."""
        mock_cur = MagicMock()
        mock_cur.fetchone.return_value = {
            "user_id": "analyst_mock",
            "active_dataset_id": "ds_mock",
            "is_sample": False,
            "explicitly_cleared": False,
            "updated_at": datetime.now(timezone.utc)
        }

        # Mock is_postgres_enabled to True to exercise SQL path
        with patch("src.repository.is_postgres_enabled", return_value=True):
            # Test UserActiveDatasetRepository.set_active with cur
            rec = UserActiveDatasetRepository.set_active(
                user_id="analyst_mock",
                active_dataset_id="ds_mock",
                cur=mock_cur
            )
            assert mock_cur.execute.called
            assert rec.active_dataset_id == "ds_mock"

            # Test DatasetRepository.save_dataset with cur
            ds_rec = DatasetRepository.save_dataset(
                dataset_id="ds_mock",
                name="Mock Dataset",
                created_by="analyst_mock",
                cur=mock_cur
            )
            assert ds_rec["id"] == "ds_mock"

            # Test AnalysisRepository.save_analysis with cur
            an_rec = AnalysisRepository.save_analysis(
                dataset_id="ds_mock",
                aggregates={"kpi": 1},
                cur=mock_cur
            )
            assert an_rec["dataset_id"] == "ds_mock"

    def test_database_operational_error_propagates_without_silent_fallback(self):
        """A database execution error in production mode MUST raise without falling back to memory."""
        mock_cur = MagicMock()
        mock_cur.execute.side_effect = RuntimeError("PostgreSQL Connection Terminated Abruptly")

        with patch("src.repository.is_postgres_enabled", return_value=True):
            with pytest.raises(RuntimeError, match="PostgreSQL Connection Terminated Abruptly"):
                UserActiveDatasetRepository.set_active("user_fail", "ds_fail", cur=mock_cur)

        # Confirm nothing was written to in-memory fallback store
        with _local_store_lock:
            assert "user_fail" not in _local_user_active_datasets
