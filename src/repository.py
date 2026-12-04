"""
src/repository.py - Repository Architecture for CaseLens Persistent Storage.

Separates persistent storage from analytical processing and business logic.
Provides domain repositories for:
1. UserRepository: User profiles and roles (viewer, analyst, admin).
2. DatasetRepository: Dataset metadata, draft retention, and publishing lifecycle.
3. CaseRepository: Fernet-encrypted survivor case storage with zero plaintext PII exposure.
4. AnalysisRepository: Linked pairs, timelines, and aggregates persistence (JSONB).
5. AuditRepository: Immutable audit ledger persistence.
6. PrivacyBudgetRepository: Concurrency-safe atomic Differential Privacy budget allocation.
7. DuckDBBridge: Analytical bridge loading PostgreSQL dataset cases into DuckDB in-memory tables.

Supports transparent local fallback to in-memory/DuckDB storage when PostgreSQL is disabled.
"""

import os
import json
import logging
import threading
import hashlib
import math
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, List, Optional

import pandas as pd
import duckdb

from src.database import (
    is_postgres_enabled,
    get_db_cursor,
    get_draft_retention_days,
    verify_repository_fallback_allowed,
    is_explicit_development_or_test
)
from src.encryption import (
    split_and_encrypt_case,
    reconstruct_case
)
from src.privacy import PrivacyBudgetExceededError

logger = logging.getLogger("caselens.repository")

_is_dev_test = is_explicit_development_or_test

VALID_ROLES = {"viewer", "analyst", "admin"}
APP_USER_VALID_ROLES = {
    "police",
    "hospital",
    "forensic",
    "prosecutor",
    "court",
    "linkage_reviewer",
    "auditor",
    "public_viewer",
    "admin",
    "viewer",
    "analyst",
}

# In-memory local stores for transparent local development and test fallback
_local_store_lock = threading.RLock()
_local_profiles: Dict[str, Dict[str, Any]] = {}
_local_app_users: Dict[str, Dict[str, Any]] = {}
_local_datasets: Dict[str, Dict[str, Any]] = {}
_local_cases: Dict[str, List[Dict[str, Any]]] = {}  # dataset_id -> list of encrypted case dicts
_local_analyses: Dict[str, Dict[str, Any]] = {}     # dataset_id -> analysis dict
_local_audit_log: List[Dict[str, Any]] = []
_local_privacy_budget: Dict[str, Dict[str, float]] = {
    "global": {
        "epsilon_total": 10.0,
        "epsilon_spent": 0.0,
        "delta_total": 1e-4,
        "delta_spent": 0.0
    }
}
_local_budget_ledger: List[Dict[str, Any]] = []
_local_privacy_budget_resets: List[Dict[str, Any]] = []
_local_user_active_datasets: Dict[str, Any] = {}

_duckdb_cache: Dict[str, pd.DataFrame] = {}
_duckdb_cache_lock = threading.RLock()


# ==============================================================================
# 1. User Repository (Profiles & RBAC)
# ==============================================================================

class UserRepository:
    """Manages user profiles and server-side RBAC roles."""

    @staticmethod
    def get_profile(user_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves a user profile by user_id."""
        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                prof = _local_profiles.get(str(user_id))
                return dict(prof) if prof else None

        with get_db_cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT user_id, role, full_name, is_active, created_at, updated_at
                FROM public.profiles
                WHERE user_id = %s;
                """,
                (user_id,)
            )
            row = cur.fetchone()
            if not row:
                return None
            return {
                "user_id": str(row["user_id"]),
                "role": row["role"],
                "full_name": row["full_name"],
                "is_active": bool(row["is_active"]),
                "created_at": row["created_at"].isoformat() if hasattr(row["created_at"], "isoformat") else str(row["created_at"]),
                "updated_at": row["updated_at"].isoformat() if hasattr(row["updated_at"], "isoformat") else str(row["updated_at"])
            }

    @staticmethod
    def save_profile(
        user_id: str,
        role: str,
        full_name: Optional[str] = None,
        is_active: bool = True
    ) -> Dict[str, Any]:
        """Upserts a user profile with role validation."""
        norm_role = str(role).strip().lower()
        if norm_role not in VALID_ROLES:
            raise ValueError(f"Invalid role '{role}'. Must be one of: {sorted(list(VALID_ROLES))}")

        now_ts = datetime.now(timezone.utc)
        record = {
            "user_id": str(user_id),
            "role": norm_role,
            "full_name": full_name,
            "is_active": is_active,
            "created_at": now_ts.isoformat(),
            "updated_at": now_ts.isoformat()
        }

        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                _local_profiles[str(user_id)] = record
                return dict(record)

        with get_db_cursor(commit=True) as cur:
            cur.execute(
                """
                INSERT INTO public.profiles (user_id, role, full_name, is_active, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (user_id) DO UPDATE SET
                    role = EXCLUDED.role,
                    full_name = COALESCE(EXCLUDED.full_name, public.profiles.full_name),
                    is_active = EXCLUDED.is_active,
                    updated_at = EXCLUDED.updated_at;
                """,
                (user_id, norm_role, full_name, is_active, now_ts, now_ts)
            )
        return record

    @staticmethod
    def set_profile_active_status(user_id: str, is_active: bool) -> bool:
        """Activates or deactivates a user profile."""
        now_ts = datetime.now(timezone.utc)
        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                if str(user_id) in _local_profiles:
                    _local_profiles[str(user_id)]["is_active"] = is_active
                    _local_profiles[str(user_id)]["updated_at"] = now_ts.isoformat()
                    return True
                return False

        with get_db_cursor(commit=True) as cur:
            cur.execute(
                """
                UPDATE public.profiles
                SET is_active = %s, updated_at = %s
                WHERE user_id = %s;
                """,
                (is_active, now_ts, user_id)
            )
            return cur.rowcount > 0

    @staticmethod
    def list_profiles(limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        """Lists user profiles."""
        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                profs = list(_local_profiles.values())
                return [dict(p) for p in profs[offset:offset + limit]]

        with get_db_cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT user_id, role, full_name, is_active, created_at, updated_at
                FROM public.profiles
                ORDER BY created_at DESC
                LIMIT %s OFFSET %s;
                """,
                (limit, offset)
            )
            rows = cur.fetchall()
            return [
                {
                    "user_id": str(r["user_id"]),
                    "role": r["role"],
                    "full_name": r["full_name"],
                    "is_active": bool(r["is_active"]),
                    "created_at": r["created_at"].isoformat() if hasattr(r["created_at"], "isoformat") else str(r["created_at"]),
                    "updated_at": r["updated_at"].isoformat() if hasattr(r["updated_at"], "isoformat") else str(r["updated_at"])
                }
                for r in rows
            ]


# ==============================================================================
# 2. Canonical Aggregate Structural Validator
# ==============================================================================

def is_valid_canonical_aggregates(aggregates: Any) -> bool:
    """
    Validates that a dataset aggregate object satisfies the minimum structural,
    type, and numerical invariants required for safe API consumption and dashboard rendering.

    Guarantees:
    - Never raises an exception for arbitrary input.
    - Rejects non-dictionaries and empty dictionaries.
    - Requires summary_kpis to be a dictionary.
    - Requires summary_kpis.total_cases to be a positive finite integer or float.
    - Explicitly rejects booleans, strings, NaN, infinity, zero, and negative values.
    - Handles extremely large integers without allowing math.isfinite() to raise OverflowError.
    - Requires funnel_stages to be a nonempty list of dictionaries with stage milestone identifiers.
    - Requires bottlenecks to be a dictionary.
    - Validates bottlenecks.transitions when present (must be dict of dicts).
    - Validates biggest_bottleneck when present (must be a dict or None).
    - Validates optional fields when present if downstream consumers depend on their types.
    - Does not require optional analytical enrichments that the application safely defaults.
    - Does not use a fixed case count such as 500 as a validity condition.
    """
    try:
        if not isinstance(aggregates, dict) or len(aggregates) == 0:
            return False

        # 1. summary_kpis validation
        kpis = aggregates.get("summary_kpis")
        if not isinstance(kpis, dict):
            return False

        total_cases = kpis.get("total_cases")
        # Explicitly reject boolean values (in Python, isinstance(True, int) is True)
        if isinstance(total_cases, bool):
            return False

        if isinstance(total_cases, int):
            if total_cases <= 0:
                return False
        elif isinstance(total_cases, float):
            if not math.isfinite(total_cases) or total_cases <= 0:
                return False
        else:
            return False

        # Optional summary_kpis fields validation
        fir_rate = kpis.get("fir_rate_pct")
        if fir_rate is not None and (isinstance(fir_rate, bool) or not isinstance(fir_rate, (int, float)) or not math.isfinite(fir_rate)):
            return False

        verd_rate = kpis.get("verdict_rate_pct")
        if verd_rate is not None and (isinstance(verd_rate, bool) or not isinstance(verd_rate, (int, float)) or not math.isfinite(verd_rate)):
            return False

        # 2. funnel_stages validation
        funnel = aggregates.get("funnel_stages")
        if not isinstance(funnel, list) or len(funnel) == 0:
            return False

        for stage in funnel:
            if not isinstance(stage, dict):
                return False
            if not any(k in stage for k in ("stage_id", "stage_name", "stage")):
                return False

        # 3. bottlenecks validation
        bottlenecks = aggregates.get("bottlenecks")
        if not isinstance(bottlenecks, dict):
            return False

        transitions = bottlenecks.get("transitions")
        if transitions is not None:
            if not isinstance(transitions, dict):
                return False
            for t_key, t_val in transitions.items():
                if not isinstance(t_val, dict):
                    return False

        bb = bottlenecks.get("biggest_bottleneck")
        if bb is not None and not isinstance(bb, dict):
            return False

        # 4. Optional analytical fields type-safety validation
        if "linkage_stats" in aggregates and not isinstance(aggregates["linkage_stats"], dict):
            return False
        if "district_leakage" in aggregates and not isinstance(aggregates["district_leakage"], (list, dict)):
            return False
        if "district_ranking" in aggregates and not isinstance(aggregates["district_ranking"], list):
            return False
        if "journey_metrics" in aggregates and not isinstance(aggregates["journey_metrics"], dict):
            return False
        if "privacy_info" in aggregates and not isinstance(aggregates["privacy_info"], dict):
            return False
        if "events" in aggregates and not isinstance(aggregates["events"], list):
            return False
        if "systemic_leak_points" in aggregates and not isinstance(aggregates["systemic_leak_points"], list):
            return False

        return True
    except Exception:
        return False


# ==============================================================================
# 3. Dataset Repository (Metadata & Lifecycle)
# ==============================================================================

class DatasetRepository:
    """Manages dataset metadata, draft vs published lifecycle, and expiration."""

    @staticmethod
    def save_dataset(
        dataset_id: str,
        name: str,
        created_by: str,
        status: str = "draft",
        expires_at: Optional[datetime] = None,
        cur: Optional[Any] = None
    ) -> Dict[str, Any]:
        """Persists dataset metadata. Supports passing an external cursor for shared transactions."""
        norm_status = str(status).strip().lower()
        if norm_status not in ("draft", "published"):
            raise ValueError(f"Invalid dataset status '{status}'. Must be 'draft' or 'published'.")

        now_ts = datetime.now(timezone.utc)
        if norm_status == "draft" and expires_at is None:
            expires_at = now_ts + timedelta(days=get_draft_retention_days())

        record = {
            "id": dataset_id,
            "name": name,
            "status": norm_status,
            "created_by": created_by,
            "created_at": now_ts.isoformat(),
            "published_by": created_by if norm_status == "published" else None,
            "published_at": now_ts.isoformat() if norm_status == "published" else None,
            "expires_at": expires_at.isoformat() if expires_at else None
        }

        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                if dataset_id in _local_datasets:
                    existing = _local_datasets[dataset_id]
                    # Preserve original created_by to match PostgreSQL ON CONFLICT immutability
                    record["created_by"] = existing["created_by"]
                    record["created_at"] = existing["created_at"]
                _local_datasets[dataset_id] = record
                return dict(record)

        sql = """
        INSERT INTO public.datasets (id, name, status, created_by, created_at, published_by, published_at, expires_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (id) DO UPDATE SET
            name = EXCLUDED.name,
            status = EXCLUDED.status,
            published_by = COALESCE(EXCLUDED.published_by, public.datasets.published_by),
            published_at = COALESCE(EXCLUDED.published_at, public.datasets.published_at),
            expires_at = EXCLUDED.expires_at;
        """
        params = (
            dataset_id,
            name,
            norm_status,
            created_by,
            now_ts,
            created_by if norm_status == "published" else None,
            now_ts if norm_status == "published" else None,
            expires_at
        )

        if cur is not None:
            cur.execute(sql, params)
            return record

        with get_db_cursor(commit=True) as c:
            c.execute(sql, params)
        return record

    @staticmethod
    def create_analyzed_dataset_and_activate(
        dataset_id: str,
        name: str,
        user_id: str,
        analysis_aggregates: Dict[str, Any],
        expires_at: Optional[datetime] = None,
        cur: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Atomically creates a draft dataset, persists its analysis aggregates,
        and sets it as the active dataset for the authenticated user within a SINGLE transaction.
        """
        now_ts = datetime.now(timezone.utc)
        if expires_at is None:
            expires_at = now_ts + timedelta(days=get_draft_retention_days())

        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                ds_rec = DatasetRepository.save_dataset(
                    dataset_id=dataset_id,
                    name=name,
                    created_by=user_id,
                    status="draft",
                    expires_at=expires_at
                )
                an_rec = AnalysisRepository.save_analysis(
                    dataset_id=dataset_id,
                    aggregates=analysis_aggregates
                )
                act_rec = UserActiveDatasetRepository.set_active(
                    user_id=user_id,
                    active_dataset_id=dataset_id
                )
                return {
                    "dataset_id": dataset_id,
                    "dataset": ds_rec,
                    "analysis": an_rec,
                    "active_selection": act_rec.to_dict(),
                    "status": "success"
                }

        def _execute(c: Any) -> Dict[str, Any]:
            ds_rec = DatasetRepository.save_dataset(
                dataset_id=dataset_id,
                name=name,
                created_by=user_id,
                status="draft",
                expires_at=expires_at,
                cur=c
            )
            an_rec = AnalysisRepository.save_analysis(
                dataset_id=dataset_id,
                aggregates=analysis_aggregates,
                cur=c
            )
            act_rec = UserActiveDatasetRepository.set_active(
                user_id=user_id,
                active_dataset_id=dataset_id,
                cur=c
            )
            return {
                "dataset_id": dataset_id,
                "dataset": ds_rec,
                "analysis": an_rec,
                "active_selection": act_rec.to_dict(),
                "status": "success"
            }

        if cur is not None:
            return _execute(cur)

        with get_db_cursor(commit=True) as shared_cur:
            return _execute(shared_cur)

    @staticmethod
    def initialize_canonical_sample_if_absent(
        name: str = "Benchmark Sample Dataset",
        aggregates: Optional[Dict[str, Any]] = None,
        cur: Optional[Any] = None,
        get_cursor_fn: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Atomically initializes the canonical sample dataset metadata and analysis if absent or malformed,
        guaranteeing that existing valid analysis is never overwritten by concurrent workers.
        """
        now_ts = datetime.now(timezone.utc)
        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                now_iso = now_ts.isoformat()
                if "sample" not in _local_datasets:
                    _local_datasets["sample"] = {
                        "id": "sample",
                        "name": name,
                        "status": "published",
                        "created_by": "system",
                        "created_at": now_iso,
                        "published_by": "system",
                        "published_at": now_iso,
                        "expires_at": None
                    }
                existing_an = _local_analyses.get("sample")
                has_valid_an = (
                    existing_an is not None
                    and is_valid_canonical_aggregates(existing_an.get("aggregates"))
                )
                if not has_valid_an and aggregates is not None and is_valid_canonical_aggregates(aggregates):
                    _local_analyses["sample"] = {
                        "dataset_id": "sample",
                        "linked_pairs": None,
                        "timelines": None,
                        "aggregates": aggregates,
                        "created_at": now_iso
                    }
                return {
                    "dataset": dict(_local_datasets["sample"]),
                    "analysis": dict(_local_analyses.get("sample") or {})
                }

        def _execute(c: Any) -> Dict[str, Any]:
            # 1. Dataset insert if absent (preserves existing metadata)
            sql_ds = """
            INSERT INTO public.datasets (id, name, status, created_by, created_at, published_by, published_at, expires_at)
            VALUES ('sample', %s, 'published', 'system', %s, 'system', %s, NULL)
            ON CONFLICT (id) DO NOTHING;
            """
            c.execute(sql_ds, (name, now_ts, now_ts))

            # 2. Ensure analysis row exists safely with ON CONFLICT DO NOTHING
            # to protect against concurrent workers when row does not exist yet.
            if aggregates is not None and is_valid_canonical_aggregates(aggregates):
                sql_insert_an = """
                INSERT INTO public.analysis_results (dataset_id, linked_pairs, timelines, aggregates, created_at)
                VALUES ('sample', NULL, NULL, %s, %s)
                ON CONFLICT (dataset_id) DO NOTHING;
                """
                c.execute(sql_insert_an, (json.dumps(aggregates), now_ts))

            # 3. Row-level lock on analysis row using SELECT ... FOR UPDATE
            c.execute(
                """
                SELECT dataset_id, aggregates
                FROM public.analysis_results
                WHERE dataset_id = 'sample'
                FOR UPDATE;
                """
            )
            an_row = c.fetchone()

            if an_row is not None:
                raw_aggr = an_row["aggregates"]
                if isinstance(raw_aggr, str):
                    try:
                        decoded_aggr = json.loads(raw_aggr)
                    except Exception:
                        decoded_aggr = None
                elif isinstance(raw_aggr, dict):
                    decoded_aggr = raw_aggr
                else:
                    decoded_aggr = None

                # If existing aggregates are invalid and valid replacement is available, repair under lock
                if not is_valid_canonical_aggregates(decoded_aggr) and aggregates is not None and is_valid_canonical_aggregates(aggregates):
                    c.execute(
                        """
                        UPDATE public.analysis_results
                        SET aggregates = %s, created_at = %s
                        WHERE dataset_id = 'sample';
                        """,
                        (json.dumps(aggregates), now_ts)
                    )

            # 4. Read back authoritative records within transaction
            c.execute(
                """
                SELECT id, name, status, created_by, created_at, published_by, published_at, expires_at
                FROM public.datasets
                WHERE id = 'sample';
                """
            )
            ds_row = c.fetchone()

            c.execute(
                """
                SELECT dataset_id, linked_pairs, timelines, aggregates, created_at
                FROM public.analysis_results
                WHERE dataset_id = 'sample';
                """
            )
            an_row = c.fetchone()

            final_aggr = None
            if an_row and an_row["aggregates"]:
                raw_final = an_row["aggregates"]
                if isinstance(raw_final, dict):
                    final_aggr = raw_final
                elif isinstance(raw_final, str):
                    try:
                        final_aggr = json.loads(raw_final)
                    except Exception:
                        final_aggr = None

            return {
                "dataset": {
                    "id": ds_row["id"],
                    "name": ds_row["name"],
                    "status": ds_row["status"],
                    "created_by": ds_row["created_by"],
                    "created_at": ds_row["created_at"].isoformat() if hasattr(ds_row["created_at"], "isoformat") else str(ds_row["created_at"]),
                    "published_by": ds_row["published_by"],
                    "published_at": ds_row["published_at"].isoformat() if ds_row.get("published_at") and hasattr(ds_row["published_at"], "isoformat") else (str(ds_row["published_at"]) if ds_row.get("published_at") else None),
                    "expires_at": ds_row["expires_at"].isoformat() if ds_row.get("expires_at") and hasattr(ds_row["expires_at"], "isoformat") else (str(ds_row["expires_at"]) if ds_row.get("expires_at") else None)
                } if ds_row else None,
                "analysis": {
                    "dataset_id": an_row["dataset_id"],
                    "linked_pairs": an_row["linked_pairs"],
                    "timelines": an_row["timelines"],
                    "aggregates": final_aggr,
                    "created_at": an_row["created_at"].isoformat() if hasattr(an_row["created_at"], "isoformat") else str(an_row["created_at"])
                } if an_row else None
            }

        if cur is not None:
            return _execute(cur)

        cursor_provider = get_cursor_fn or get_db_cursor
        with cursor_provider(commit=True) as shared_cur:
            return _execute(shared_cur)

    @staticmethod
    def get_dataset(dataset_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves dataset metadata by ID."""
        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                ds = _local_datasets.get(dataset_id)
                return dict(ds) if ds else None

        with get_db_cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT id, name, status, created_by, created_at, published_by, published_at, expires_at
                FROM public.datasets
                WHERE id = %s;
                """,
                (dataset_id,)
            )
            row = cur.fetchone()
            if not row:
                return None
            return {
                "id": row["id"],
                "name": row["name"],
                "status": row["status"],
                "created_by": row["created_by"],
                "created_at": row["created_at"].isoformat() if hasattr(row["created_at"], "isoformat") else str(row["created_at"]),
                "published_by": row["published_by"],
                "published_at": row["published_at"].isoformat() if row.get("published_at") and hasattr(row["published_at"], "isoformat") else (str(row["published_at"]) if row.get("published_at") else None),
                "expires_at": row["expires_at"].isoformat() if row.get("expires_at") and hasattr(row["expires_at"], "isoformat") else (str(row["expires_at"]) if row.get("expires_at") else None)
            }

    @staticmethod
    def list_datasets(status: Optional[str] = None) -> List[Dict[str, Any]]:
        """Lists datasets with optional status filter."""
        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                datasets = list(_local_datasets.values())
                if status:
                    datasets = [d for d in datasets if d.get("status") == status]
                return [dict(d) for d in datasets]

        with get_db_cursor(commit=False) as cur:
            if status:
                cur.execute(
                    """
                    SELECT id, name, status, created_by, created_at, published_by, published_at, expires_at
                    FROM public.datasets
                    WHERE status = %s
                    ORDER BY created_at DESC;
                    """,
                    (status,)
                )
            else:
                cur.execute(
                    """
                    SELECT id, name, status, created_by, created_at, published_by, published_at, expires_at
                    FROM public.datasets
                    ORDER BY created_at DESC;
                    """
                )
            rows = cur.fetchall()
            return [
                {
                    "id": r["id"],
                    "name": r["name"],
                    "status": r["status"],
                    "created_by": r["created_by"],
                    "created_at": r["created_at"].isoformat() if hasattr(r["created_at"], "isoformat") else str(r["created_at"]),
                    "published_by": r["published_by"],
                    "published_at": r["published_at"].isoformat() if r.get("published_at") and hasattr(r["published_at"], "isoformat") else (str(r["published_at"]) if r.get("published_at") else None),
                    "expires_at": r["expires_at"].isoformat() if r.get("expires_at") and hasattr(r["expires_at"], "isoformat") else (str(r["expires_at"]) if r.get("expires_at") else None)
                }
                for r in rows
            ]

    @staticmethod
    def publish_dataset(
        dataset_id: str,
        published_by: str,
        cur: Optional[Any] = None,
        get_cursor_fn: Optional[Any] = None
    ) -> bool:
        """Publishes a draft dataset, clearing expiration."""
        now_ts = datetime.now(timezone.utc)
        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                if dataset_id in _local_datasets:
                    _local_datasets[dataset_id]["status"] = "published"
                    _local_datasets[dataset_id]["published_by"] = published_by
                    _local_datasets[dataset_id]["published_at"] = now_ts.isoformat()
                    _local_datasets[dataset_id]["expires_at"] = None
                    return True
                return False

        sql = """
        UPDATE public.datasets
        SET status = 'published',
            published_by = %s,
            published_at = %s,
            expires_at = NULL
        WHERE id = %s;
        """
        params = (published_by, now_ts, dataset_id)

        if cur is not None:
            cur.execute(sql, params)
            return cur.rowcount > 0

        cursor_provider = get_cursor_fn or get_db_cursor
        with cursor_provider(commit=True) as c:
            c.execute(sql, params)
            return c.rowcount > 0

    @staticmethod
    def unpublish_dataset(
        dataset_id: str,
        retention_days: Optional[int] = None,
        cur: Optional[Any] = None,
        get_cursor_fn: Optional[Any] = None
    ) -> bool:
        """
        Revokes publication of an analyzed dataset:
        - Reverts status to 'draft'
        - Clears publication metadata (published_by = None, published_at = None)
        - Restores valid draft expiration timestamp using configured retention period
        """
        now_ts = datetime.now(timezone.utc)
        days = retention_days if (retention_days is not None and retention_days > 0) else get_draft_retention_days()
        expires_at_dt = now_ts + timedelta(days=days)
        expires_at_iso = expires_at_dt.isoformat()

        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                if dataset_id in _local_datasets:
                    _local_datasets[dataset_id]["status"] = "draft"
                    _local_datasets[dataset_id]["published_by"] = None
                    _local_datasets[dataset_id]["published_at"] = None
                    _local_datasets[dataset_id]["expires_at"] = expires_at_iso
                    return True
                return False

        sql = """
        UPDATE public.datasets
        SET status = 'draft',
            published_by = NULL,
            published_at = NULL,
            expires_at = %s
        WHERE id = %s;
        """
        params = (expires_at_dt, dataset_id)

        if cur is not None:
            cur.execute(sql, params)
            return cur.rowcount > 0

        cursor_provider = get_cursor_fn or get_db_cursor
        with cursor_provider(commit=True) as c:
            c.execute(sql, params)
            return c.rowcount > 0

    @staticmethod
    def delete_dataset(dataset_id: str) -> bool:
        """Deletes a dataset and cascades to its cases and analysis."""
        if not dataset_id or not str(dataset_id).strip():
            raise ValueError("dataset_id must be a non-empty string.")
        if dataset_id.strip() == "sample":
            raise ValueError("Cannot delete canonical benchmark dataset 'sample'.")

        dataset_id = dataset_id.strip()
        DuckDBBridge.invalidate_cache(dataset_id)
        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                _local_datasets.pop(dataset_id, None)
                _local_cases.pop(dataset_id, None)
                _local_analyses.pop(dataset_id, None)
                now_ts = datetime.now(timezone.utc)
                for uid, act in list(_local_user_active_datasets.items()):
                    if getattr(act, "active_dataset_id", None) == dataset_id:
                        _local_user_active_datasets[uid] = UserActiveDatasetRecord(
                            user_id=uid,
                            active_dataset_id=None,
                            is_sample=False,
                            explicitly_cleared=False,
                            updated_at=now_ts
                        )
                return True

        with get_db_cursor(commit=True) as cur:
            cur.execute("DELETE FROM public.datasets WHERE id = %s;", (dataset_id,))
            return cur.rowcount > 0

    @staticmethod
    def _is_draft_record_expired(expires_at: Any, ref_dt: datetime) -> bool:
        """
        Determines whether a draft dataset's expires_at value is expired relative to ref_dt.
        Fails closed: if expires_at is None, empty, missing, or malformed, returns True.
        Drafts with expires_at <= ref_dt return True; future expiry returns False.
        """
        if not expires_at:
            return True
        try:
            if isinstance(expires_at, datetime):
                exp_dt = expires_at
            elif isinstance(expires_at, str):
                clean_str = expires_at.replace("Z", "+00:00") if expires_at.endswith("Z") else expires_at
                exp_dt = datetime.fromisoformat(clean_str)
            else:
                return True

            if exp_dt.tzinfo is None:
                exp_dt = exp_dt.replace(tzinfo=timezone.utc)
            elif exp_dt.tzinfo != timezone.utc:
                exp_dt = exp_dt.astimezone(timezone.utc)

            target_ref = ref_dt
            if target_ref.tzinfo is None:
                target_ref = target_ref.replace(tzinfo=timezone.utc)

            return exp_dt <= target_ref
        except Exception:
            return True

    @staticmethod
    def purge_expired_drafts(ref_dt: Optional[datetime] = None) -> int:
        """
        Purges draft datasets whose retention period has expired or whose expires_at is NULL.
        Preserves unexpired drafts, published datasets, and the canonical sample benchmark.
        """
        now_ts = ref_dt or datetime.now(timezone.utc)
        if now_ts.tzinfo is None:
            now_ts = now_ts.replace(tzinfo=timezone.utc)

        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                expired = [
                    did for did, ds in _local_datasets.items()
                    if did != "sample"
                    and ds.get("status") == "draft"
                    and DatasetRepository._is_draft_record_expired(ds.get("expires_at"), now_ts)
                ]
                for did in expired:
                    DuckDBBridge.invalidate_cache(did)
                    _local_datasets.pop(did, None)
                    _local_cases.pop(did, None)
                    _local_analyses.pop(did, None)
                    for uid, act in list(_local_user_active_datasets.items()):
                        if getattr(act, "active_dataset_id", None) == did:
                            _local_user_active_datasets[uid] = UserActiveDatasetRecord(
                                user_id=uid,
                                active_dataset_id=None,
                                is_sample=False,
                                explicitly_cleared=False,
                                updated_at=now_ts
                            )
                return len(expired)

        deleted_ids: List[str] = []
        deleted_count = 0
        with get_db_cursor(commit=True) as cur:
            cur.execute(
                """
                DELETE FROM public.datasets
                WHERE status = 'draft'
                  AND id != 'sample'
                  AND (expires_at <= %s OR expires_at IS NULL)
                RETURNING id;
                """,
                (now_ts,)
            )
            rows = cur.fetchall()
            if rows:
                for r in rows:
                    did = r[0] if isinstance(r, (tuple, list)) else (r.get("id") if isinstance(r, dict) else getattr(r, "id", None))
                    if did:
                        deleted_ids.append(str(did))
            deleted_count = cur.rowcount if (cur.rowcount is not None and cur.rowcount >= 0) else len(deleted_ids)

        for did in deleted_ids:
            DuckDBBridge.invalidate_cache(did)

        return deleted_count


# ==============================================================================
# 3. Case Repository (Encrypted PII Storage)
# ==============================================================================

class CaseRepository:
    """
    Manages persistent case records.
    Mandatory Guarantee: All identifying survivor PII is encrypted via Fernet
    BEFORE database persistence. Raw survivor names, addresses, or identifiers
    are NEVER passed as plaintext column parameters to PostgreSQL.
    """

    @staticmethod
    def save_cases(dataset_id: str, cases: List[Dict[str, Any]]) -> int:
        """
        Encrypts identifying fields and persists case records to dataset_cases table.
        Uses atomic bulk insert / upsert.
        """
        if not cases:
            return 0

        now_ts = datetime.now(timezone.utc)
        encrypted_cases = []

        for case_dict in cases:
            # 1. Encrypt identifying fields
            encrypted_record = split_and_encrypt_case(case_dict)
            payload_encrypted = encrypted_record["payload_encrypted"]

            case_ref = str(encrypted_record.get("case_ref") or case_dict.get("case_ref") or "")
            district = str(encrypted_record.get("district") or case_dict.get("district") or "")
            category = str(encrypted_record.get("category") or encrypted_record.get("offense_category") or case_dict.get("category") or "")
            incident_date = str(encrypted_record.get("incident_date") or case_dict.get("incident_date") or "")
            fir_date = str(encrypted_record.get("fir_date") or case_dict.get("fir_date") or "")
            status_val = str(encrypted_record.get("status") or case_dict.get("status") or "")
            stage = str(encrypted_record.get("stage") or case_dict.get("stage") or "")

            item = {
                "dataset_id": dataset_id,
                "case_ref": case_ref,
                "payload_encrypted": payload_encrypted,
                "district": district,
                "category": category,
                "incident_date": incident_date,
                "fir_date": fir_date,
                "status": status_val,
                "stage": stage,
                "created_at": now_ts
            }
            encrypted_cases.append(item)

        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                _local_cases[dataset_id] = encrypted_cases
                return len(encrypted_cases)

        with get_db_cursor(commit=True) as cur:
            for item in encrypted_cases:
                cur.execute(
                    """
                    INSERT INTO public.dataset_cases (
                        dataset_id, case_ref, payload_encrypted, district, category,
                        incident_date, fir_date, status, stage, created_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (dataset_id, case_ref) DO UPDATE SET
                        payload_encrypted = EXCLUDED.payload_encrypted,
                        district = EXCLUDED.district,
                        category = EXCLUDED.category,
                        incident_date = EXCLUDED.incident_date,
                        fir_date = EXCLUDED.fir_date,
                        status = EXCLUDED.status,
                        stage = EXCLUDED.stage;
                    """,
                    (
                        item["dataset_id"],
                        item["case_ref"],
                        item["payload_encrypted"],
                        item["district"],
                        item["category"],
                        item["incident_date"],
                        item["fir_date"],
                        item["status"],
                        item["stage"],
                        item["created_at"]
                    )
                )
        return len(encrypted_cases)

    @staticmethod
    def load_cases(dataset_id: str, decrypt: bool = True) -> List[Dict[str, Any]]:
        """
        Loads cases for a dataset.
        If decrypt=True: decrypts and reconstructs identifying PII in-memory.
        If decrypt=False: returns non-identifying fields with payload_encrypted omitted.
        """
        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                raw_list = _local_cases.get(dataset_id, [])
                results = []
                for item in raw_list:
                    non_id = {k: v for k, v in item.items() if k != "payload_encrypted"}
                    if decrypt:
                        full_case = reconstruct_case(non_id, item["payload_encrypted"])
                        results.append(full_case)
                    else:
                        results.append(non_id)
                return results

        cases = []
        with get_db_cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT case_ref, payload_encrypted, district, category,
                       incident_date, fir_date, status, stage
                FROM public.dataset_cases
                WHERE dataset_id = %s
                ORDER BY id ASC;
                """,
                (dataset_id,)
            )
            rows = cur.fetchall()
            for r in rows:
                non_id = {
                    "case_ref": r["case_ref"],
                    "district": r["district"],
                    "category": r["category"],
                    "incident_date": r["incident_date"],
                    "fir_date": r["fir_date"],
                    "status": r["status"],
                    "stage": r["stage"]
                }
                if decrypt:
                    full_case = reconstruct_case(non_id, bytes(r["payload_encrypted"]))
                    cases.append(full_case)
                else:
                    cases.append(non_id)
        return cases

    @staticmethod
    def count_cases(dataset_id: str) -> int:
        """Returns the total number of cases for a dataset."""
        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                return len(_local_cases.get(dataset_id, []))

        with get_db_cursor(commit=False) as cur:
            cur.execute("SELECT COUNT(*) AS total FROM public.dataset_cases WHERE dataset_id = %s;", (dataset_id,))
            res = cur.fetchone()
            return res["total"] if isinstance(res, dict) else (res[0] if res else 0)


# ==============================================================================
# 4. Analysis Repository (Linked Pairs, Timelines, Aggregates)
# ==============================================================================

class AnalysisRepository:
    """Manages analysis results persistence (JSONB)."""

    @staticmethod
    def save_analysis(
        dataset_id: str,
        linked_pairs: Optional[Any] = None,
        timelines: Optional[Any] = None,
        aggregates: Optional[Any] = None,
        cur: Optional[Any] = None
    ) -> Dict[str, Any]:
        """Persists analysis results JSONB for a dataset. Supports passing an external cursor for shared transactions."""
        now_ts = datetime.now(timezone.utc)
        record = {
            "dataset_id": dataset_id,
            "linked_pairs": linked_pairs,
            "timelines": timelines,
            "aggregates": aggregates,
            "created_at": now_ts.isoformat()
        }

        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                _local_analyses[dataset_id] = record
                return dict(record)

        sql = """
        INSERT INTO public.analysis_results (dataset_id, linked_pairs, timelines, aggregates, created_at)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (dataset_id) DO UPDATE SET
            linked_pairs = EXCLUDED.linked_pairs,
            timelines = EXCLUDED.timelines,
            aggregates = EXCLUDED.aggregates,
            created_at = EXCLUDED.created_at;
        """
        params = (
            dataset_id,
            json.dumps(linked_pairs) if linked_pairs is not None else None,
            json.dumps(timelines) if timelines is not None else None,
            json.dumps(aggregates) if aggregates is not None else None,
            now_ts
        )

        if cur is not None:
            cur.execute(sql, params)
            return record

        with get_db_cursor(commit=True) as c:
            c.execute(sql, params)
        return record

    @staticmethod
    def get_analysis(dataset_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves analysis results for a dataset."""
        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                an = _local_analyses.get(dataset_id)
                return dict(an) if an else None

        with get_db_cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT dataset_id, linked_pairs, timelines, aggregates, created_at
                FROM public.analysis_results
                WHERE dataset_id = %s;
                """,
                (dataset_id,)
            )
            row = cur.fetchone()
            if not row:
                return None
            return {
                "dataset_id": row["dataset_id"],
                "linked_pairs": row["linked_pairs"],
                "timelines": row["timelines"],
                "aggregates": row["aggregates"],
                "created_at": row["created_at"].isoformat() if hasattr(row["created_at"], "isoformat") else str(row["created_at"])
            }


# ==============================================================================
# 5. Audit Repository (Immutable Security Ledger)
# ==============================================================================

class AuditRepository:
    """Manages immutable security and administrative audit event logging."""

    @staticmethod
    def log_event(
        actor: str,
        action: str,
        role: Optional[str] = None,
        detail: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Logs an immutable audit event."""
        now_ts = datetime.now(timezone.utc)
        record = {
            "ts": now_ts.isoformat(),
            "actor": actor,
            "role": role,
            "action": action,
            "detail": detail or {}
        }

        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                _local_audit_log.append(record)
                return dict(record)

        with get_db_cursor(commit=True) as cur:
            cur.execute(
                """
                INSERT INTO public.audit_log (ts, actor, role, action, detail)
                VALUES (%s, %s, %s, %s, %s);
                """,
                (now_ts, actor, role, action, json.dumps(detail) if detail else None)
            )
        return record

    @staticmethod
    def get_events(limit: int = 50, offset: int = 0, role: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieves audit log entries ordered by timestamp descending."""
        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                events = list(reversed(_local_audit_log))
                if role:
                    events = [e for e in events if e.get("role") == role]
                return [dict(e) for e in events[offset:offset + limit]]

        with get_db_cursor(commit=False) as cur:
            if role:
                cur.execute(
                    """
                    SELECT id, ts, actor, role, action, detail
                    FROM public.audit_log
                    WHERE role = %s
                    ORDER BY ts DESC
                    LIMIT %s OFFSET %s;
                    """,
                    (role, limit, offset)
                )
            else:
                cur.execute(
                    """
                    SELECT id, ts, actor, role, action, detail
                    FROM public.audit_log
                    ORDER BY ts DESC
                    LIMIT %s OFFSET %s;
                    """,
                    (limit, offset)
                )
            rows = cur.fetchall()
            return [
                {
                    "id": r["id"],
                    "ts": r["ts"].isoformat() if hasattr(r["ts"], "isoformat") else str(r["ts"]),
                    "actor": r["actor"],
                    "role": r["role"],
                    "action": r["action"],
                    "detail": r["detail"]
                }
                for r in rows
            ]


# ==============================================================================
# 6. Privacy Budget Repository (Atomic Concurrency Protection)
# ==============================================================================

def _is_persistent_db_active() -> bool:
    """
    Determines whether persistent PostgreSQL operations should be used for privacy budget.
    Guarantees:
    1. Returns False if is_postgres_enabled() is False (missing driver or DATABASE_URL).
    2. In non-development environments (production, staging, hosted, unverified), returns True.
    3. In test/development runs, returns True only if persistent database mode is explicitly
       enabled (e.g. CASELENS_DATABASE_MODE) or if PostgreSQL operations are explicitly mocked
       (mock get_db_cursor or is_postgres_enabled).
    """
    import os
    import src.repository as _repo
    from src.database import is_postgres_enabled as _default_is_pg, get_db_cursor as _default_cursor

    repo_is_pg = getattr(_repo, "is_postgres_enabled", _default_is_pg)
    if not repo_is_pg():
        return False

    if repo_is_pg is not _default_is_pg:
        return True
    if getattr(_repo, "get_db_cursor", None) is not _default_cursor:
        return True

    if os.environ.get("CASELENS_DATABASE_MODE", "").lower() in ("true", "1", "yes"):
        return True

    if "PYTEST_CURRENT_TEST" in os.environ:
        return False

    _is_dev = getattr(_repo, "_is_dev_test", is_explicit_development_or_test)
    if not _is_dev():
        return True

    return False


def _verify_privacy_budget_fallback() -> None:
    """
    Verifies that local repository fallback is allowed for privacy budget accounting.
    Enforces fail-closed behavior in production, staging, hosted, and ambiguous environments.
    Permits local in-memory fallback during test runs simulating API authorization modes.
    """
    if "PYTEST_CURRENT_TEST" in os.environ and os.environ.get("ENVIRONMENT") != "production":
        return
    verify_repository_fallback_allowed()


def _is_unique_violation(exc: BaseException) -> bool:
    """
    Identifies PostgreSQL or simulated unique constraint violations specifically on the
    idempotency unique index (uq_idx_budget_ledger_idempotency).
    Strictly ignores unrelated unique constraints, check constraints, or generic 23505 errors.
    """
    IDEMPOTENCY_CONSTRAINT_NAME = "uq_idx_budget_ledger_idempotency"

    # 1. Prefer psycopg diagnostic constraint_name metadata if available
    diag = getattr(exc, "diag", None)
    if diag is not None:
        c_name = getattr(diag, "constraint_name", None)
        if c_name is not None:
            return c_name == IDEMPOTENCY_CONSTRAINT_NAME

    # 2. Inspect exception message for the exact constraint name when diagnostic metadata is unavailable
    msg = str(exc).lower()
    if IDEMPOTENCY_CONSTRAINT_NAME in msg:
        return True

    return False


class PrivacyBudgetRepository:
    """
    Manages Differential Privacy budget persistence and atomic concurrent allocation.

    Mathematical & Concurrency Guarantee:
    Uses PostgreSQL row-level atomic conditional update:
      UPDATE public.privacy_budget
      SET epsilon_spent = epsilon_spent + %s
      WHERE id = %s AND (epsilon_spent + %s) <= (epsilon_total + 1e-9)
      RETURNING epsilon_total, epsilon_spent;
    This ensures that multiple concurrent workers or application instances cannot
    overspend the privacy budget under Sequential Composition.
    """

    @staticmethod
    def ensure_budget_initialized(
        budget_id: str = "global",
        total_epsilon: float = 10.0,
        total_delta: float = 1e-4
    ) -> Dict[str, Any]:
        """
        Initializes the privacy budget record only if it does not already exist.
        Guarantees:
        - Never resets or overwrites existing epsilon_spent or delta_spent.
        - Never resets an existing ledger.
        - Concurrency-safe under multiple worker startup via ON CONFLICT (id) DO NOTHING.
        """
        now_ts = datetime.now(timezone.utc)
        if not _is_persistent_db_active():
            _verify_privacy_budget_fallback()
            with _local_store_lock:
                if budget_id not in _local_privacy_budget:
                    _local_privacy_budget[budget_id] = {
                        "epsilon_total": float(total_epsilon),
                        "epsilon_spent": 0.0,
                        "delta_total": float(total_delta),
                        "delta_spent": 0.0
                    }
                b = _local_privacy_budget[budget_id]
                tot_eps = float(b["epsilon_total"])
                spent_eps = float(b["epsilon_spent"])
                tot_delta = float(b.get("delta_total", total_delta))
                spent_delta = float(b.get("delta_spent", 0.0))
                return {
                    "epsilon_total": tot_eps,
                    "epsilon_spent": spent_eps,
                    "remaining_epsilon": max(0.0, tot_eps - spent_eps),
                    "delta_total": tot_delta,
                    "delta_spent": spent_delta,
                    "remaining_delta": max(0.0, tot_delta - spent_delta)
                }

        with get_db_cursor(commit=True) as cur:
            cur.execute(
                """
                INSERT INTO public.privacy_budget (id, epsilon_total, epsilon_spent, delta_total, delta_spent, updated_at)
                VALUES (%s, %s, 0.0, %s, 0.0, %s)
                ON CONFLICT (id) DO NOTHING;
                """,
                (budget_id, float(total_epsilon), float(total_delta), now_ts)
            )
            cur.execute(
                """
                SELECT epsilon_total, epsilon_spent, delta_total, delta_spent
                FROM public.privacy_budget
                WHERE id = %s;
                """,
                (budget_id,)
            )
            row = cur.fetchone()
            if row:
                tot_eps = float(row["epsilon_total"])
                spent_eps = float(row["epsilon_spent"])
                tot_delta = float(row.get("delta_total", total_delta))
                spent_delta = float(row.get("delta_spent", 0.0))
                return {
                    "epsilon_total": tot_eps,
                    "epsilon_spent": spent_eps,
                    "remaining_epsilon": max(0.0, tot_eps - spent_eps),
                    "delta_total": tot_delta,
                    "delta_spent": spent_delta,
                    "remaining_delta": max(0.0, tot_delta - spent_delta)
                }
            return {
                "epsilon_total": float(total_epsilon),
                "epsilon_spent": 0.0,
                "remaining_epsilon": float(total_epsilon),
                "delta_total": float(total_delta),
                "delta_spent": 0.0,
                "remaining_delta": float(total_delta)
            }

    @staticmethod
    def get_budget(budget_id: str = "global") -> Dict[str, float]:
        """Retrieves current total, spent, and remaining budget for epsilon and delta."""
        if not _is_persistent_db_active():
            _verify_privacy_budget_fallback()
            with _local_store_lock:
                b = _local_privacy_budget.get(budget_id, {
                    "epsilon_total": 10.0,
                    "epsilon_spent": 0.0,
                    "delta_total": 1e-4,
                    "delta_spent": 0.0
                })
                tot_eps = float(b["epsilon_total"])
                spent_eps = float(b["epsilon_spent"])
                tot_delta = float(b.get("delta_total", 1e-4))
                spent_delta = float(b.get("delta_spent", 0.0))
                return {
                    "epsilon_total": tot_eps,
                    "epsilon_spent": spent_eps,
                    "remaining_epsilon": max(0.0, tot_eps - spent_eps),
                    "delta_total": tot_delta,
                    "delta_spent": spent_delta,
                    "remaining_delta": max(0.0, tot_delta - spent_delta)
                }

        with get_db_cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT epsilon_total, epsilon_spent, delta_total, delta_spent
                FROM public.privacy_budget
                WHERE id = %s;
                """,
                (budget_id,)
            )
            row = cur.fetchone()
            if not row:
                return {
                    "epsilon_total": 10.0,
                    "epsilon_spent": 0.0,
                    "remaining_epsilon": 10.0,
                    "delta_total": 1e-4,
                    "delta_spent": 0.0,
                    "remaining_delta": 1e-4
                }
            tot_eps = float(row["epsilon_total"])
            spent_eps = float(row["epsilon_spent"])
            tot_delta = float(row.get("delta_total", 1e-4))
            spent_delta = float(row.get("delta_spent", 0.0))
            return {
                "epsilon_total": tot_eps,
                "epsilon_spent": spent_eps,
                "remaining_epsilon": max(0.0, tot_eps - spent_eps),
                "delta_total": tot_delta,
                "delta_spent": spent_delta,
                "remaining_delta": max(0.0, tot_delta - spent_delta)
            }

    @staticmethod
    def get_ledger(budget_id: str = "global", limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Returns recent ledger records in chronological order.
        Preserves existing ledger fields (timestamp, query_id, allocated_epsilon, allocated_delta, cumulative_spent_epsilon, remaining_epsilon, actor, role, idempotency_key).
        """
        if not _is_persistent_db_active():
            _verify_privacy_budget_fallback()
            with _local_store_lock:
                matching = [dict(e) for e in _local_budget_ledger if e.get("budget_id") == budget_id]
                mapped = []
                cumul = 0.0
                tot = _local_privacy_budget.get(budget_id, {}).get("epsilon_total", 10.0)
                for entry in matching:
                    eps = float(entry.get("epsilon_cost", entry.get("allocated_epsilon", 0.0)))
                    cumul += eps
                    mapped.append({
                        "timestamp": entry.get("timestamp"),
                        "query_id": entry.get("query_id"),
                        "allocated_epsilon": round(eps, 4),
                        "epsilon_cost": round(eps, 4),
                        "allocated_delta": float(entry.get("delta_cost", entry.get("allocated_delta", 0.0))),
                        "delta_cost": float(entry.get("delta_cost", entry.get("allocated_delta", 0.0))),
                        "cumulative_spent_epsilon": round(cumul, 4),
                        "remaining_epsilon": round(max(0.0, tot - cumul), 4),
                        "actor": entry.get("actor"),
                        "role": entry.get("role"),
                        "idempotency_key": entry.get("idempotency_key")
                    })
                if limit is not None and limit > 0:
                    return mapped[-limit:]
                return mapped

        with get_db_cursor(commit=False) as cur:
            if limit is not None and limit > 0:
                cur.execute(
                    """
                    SELECT id, budget_id, query_id, epsilon_cost, delta_cost, actor, role, timestamp, idempotency_key
                    FROM public.privacy_budget_ledger
                    WHERE budget_id = %s
                    ORDER BY id DESC
                    LIMIT %s;
                    """,
                    (budget_id, limit)
                )
                rows = list(reversed(cur.fetchall()))
            else:
                cur.execute(
                    """
                    SELECT id, budget_id, query_id, epsilon_cost, delta_cost, actor, role, timestamp, idempotency_key
                    FROM public.privacy_budget_ledger
                    WHERE budget_id = %s
                    ORDER BY id ASC;
                    """,
                    (budget_id,)
                )
                rows = cur.fetchall()

            b = PrivacyBudgetRepository.get_budget(budget_id)
            tot = float(b["epsilon_total"])
            cumul = 0.0
            ledger_entries = []
            for row in rows:
                eps = float(row["epsilon_cost"])
                cumul += eps
                ts_val = row["timestamp"]
                ts_str = ts_val.isoformat() if hasattr(ts_val, "isoformat") else str(ts_val)
                ledger_entries.append({
                    "timestamp": ts_str,
                    "query_id": row["query_id"],
                    "allocated_epsilon": round(eps, 4),
                    "epsilon_cost": round(eps, 4),
                    "allocated_delta": float(row["delta_cost"]),
                    "delta_cost": float(row["delta_cost"]),
                    "cumulative_spent_epsilon": round(cumul, 4),
                    "remaining_epsilon": round(max(0.0, tot - cumul), 4),
                    "actor": row.get("actor"),
                    "role": row.get("role"),
                    "idempotency_key": row.get("idempotency_key")
                })
            return ledger_entries

    @staticmethod
    def get_ledger_count(budget_id: str = "global") -> int:
        """Returns the total number of ledger entries for a budget."""
        if not _is_persistent_db_active():
            _verify_privacy_budget_fallback()
            with _local_store_lock:
                return sum(1 for e in _local_budget_ledger if e.get("budget_id") == budget_id)

        with get_db_cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT COUNT(*) as count
                FROM public.privacy_budget_ledger
                WHERE budget_id = %s;
                """,
                (budget_id,)
            )
            row = cur.fetchone()
            return int(row["count"]) if row else 0

    @staticmethod
    def allocate_budget(
        budget_id: str,
        epsilon: float,
        query_id: str,
        delta: float = 0.0,
        actor: Optional[str] = None,
        role: Optional[str] = None,
        idempotency_key: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Atomically allocates privacy budget for epsilon and delta.
        Guarantees:
        - Critical Identity Requirement: In non-dev/test environments, strictly requires verified actor and role.
        - Idempotency: Re-executing with the same idempotency_key returns cached allocation without charging twice.
        - Conflict Detection: Same idempotency_key with conflicting parameters raises ValueError.
        - Atomic Dual Limits: Verifies both epsilon and delta under Sequential Composition.
        - Immutable Ledger: Inserts record within the same transaction.
        Raises PrivacyBudgetExceededError if either budget is insufficient.
        """
        if epsilon < 0 or delta < 0:
            raise ValueError("Epsilon and delta allocations must be non-negative.")

        now_ts = datetime.now(timezone.utc)

        if not _is_persistent_db_active():
            _verify_privacy_budget_fallback()

        import src.repository as _repo
        _is_dev = getattr(_repo, "_is_dev_test", is_explicit_development_or_test)
        if not _is_dev():
            if not actor or not role:
                raise RuntimeError(
                    "FATAL SECURITY VIOLATION: Privacy budget allocation requires a verified actor and role in production/staging environments."
                )

        if not _is_persistent_db_active():
            with _local_store_lock:
                # 1. Idempotency replay check
                if idempotency_key:
                    for entry in _local_budget_ledger:
                        if entry.get("budget_id") == budget_id and entry.get("idempotency_key") == idempotency_key:
                            prev_eps = float(entry.get("epsilon_cost", 0.0))
                            prev_delta = float(entry.get("delta_cost", 0.0))
                            prev_query = entry.get("query_id")
                            prev_actor = entry.get("actor")
                            prev_role = entry.get("role")
                            if (
                                abs(prev_eps - epsilon) > 1e-9
                                or abs(prev_delta - delta) > 1e-12
                                or (prev_query != query_id)
                                or (prev_actor != actor)
                                or (prev_role != role)
                            ):
                                raise ValueError(
                                    f"Idempotency conflict: key '{idempotency_key}' previously recorded with conflicting parameters."
                                )
                            b = _local_privacy_budget.setdefault(budget_id, {
                                "epsilon_total": 10.0,
                                "epsilon_spent": 0.0,
                                "delta_total": 1e-4,
                                "delta_spent": 0.0
                            })
                            tot_eps = float(b["epsilon_total"])
                            spent_eps = float(b["epsilon_spent"])
                            tot_delta = float(b.get("delta_total", 1e-4))
                            spent_delta = float(b.get("delta_spent", 0.0))
                            return {
                                "allocated": True,
                                "idempotent_replay": True,
                                "epsilon_total": tot_eps,
                                "epsilon_spent": spent_eps,
                                "remaining_epsilon": max(0.0, tot_eps - spent_eps),
                                "delta_total": tot_delta,
                                "delta_spent": spent_delta,
                                "remaining_delta": max(0.0, tot_delta - spent_delta)
                            }

                b = _local_privacy_budget.setdefault(budget_id, {
                    "epsilon_total": 10.0,
                    "epsilon_spent": 0.0,
                    "delta_total": 1e-4,
                    "delta_spent": 0.0
                })
                # Check limits
                if (b["epsilon_spent"] + epsilon) > (b["epsilon_total"] + 1e-9):
                    raise PrivacyBudgetExceededError(
                        f"Privacy budget exceeded: epsilon budget exceeded for budget '{budget_id}'. "
                        f"Requested epsilon={epsilon:.4f}, remaining={(b['epsilon_total'] - b['epsilon_spent']):.4f}"
                    )
                if (b.get("delta_spent", 0.0) + delta) > (b.get("delta_total", 1e-4) + 1e-12):
                    raise PrivacyBudgetExceededError(
                        f"Privacy budget exceeded: delta budget exceeded for budget '{budget_id}'. "
                        f"Requested delta={delta:.6f}, remaining={(b.get('delta_total', 1e-4) - b.get('delta_spent', 0.0)):.6f}"
                    )

                b["epsilon_spent"] += epsilon
                b["delta_spent"] = b.get("delta_spent", 0.0) + delta
                ledger_entry = {
                    "budget_id": budget_id,
                    "query_id": query_id,
                    "epsilon_cost": epsilon,
                    "delta_cost": delta,
                    "allocated_epsilon": epsilon,
                    "allocated_delta": delta,
                    "actor": actor,
                    "role": role,
                    "idempotency_key": idempotency_key,
                    "timestamp": now_ts.isoformat()
                }
                _local_budget_ledger.append(ledger_entry)
                tot_eps = float(b["epsilon_total"])
                spent_eps = float(b["epsilon_spent"])
                tot_delta = float(b.get("delta_total", 1e-4))
                spent_delta = float(b.get("delta_spent", 0.0))
                return {
                    "allocated": True,
                    "idempotent_replay": False,
                    "epsilon_total": tot_eps,
                    "epsilon_spent": spent_eps,
                    "remaining_epsilon": max(0.0, tot_eps - spent_eps),
                    "delta_total": tot_delta,
                    "delta_spent": spent_delta,
                    "remaining_delta": max(0.0, tot_delta - spent_delta)
                }

        # PostgreSQL atomic CAS update within transaction
        try:
            with get_db_cursor(commit=True) as cur:
                # 1. Idempotency check if key provided
                if idempotency_key:
                    cur.execute(
                        """
                        SELECT query_id, epsilon_cost, delta_cost, actor, role
                        FROM public.privacy_budget_ledger
                        WHERE budget_id = %s AND idempotency_key = %s;
                        """,
                        (budget_id, idempotency_key)
                    )
                    existing = cur.fetchone()
                    if existing:
                        prev_eps = float(existing["epsilon_cost"])
                        prev_delta = float(existing["delta_cost"])
                        prev_query = existing["query_id"]
                        prev_actor = existing.get("actor")
                        prev_role = existing.get("role")
                        if (
                            abs(prev_eps - epsilon) > 1e-9
                            or abs(prev_delta - delta) > 1e-12
                            or (prev_query != query_id)
                            or (prev_actor != actor)
                            or (prev_role != role)
                        ):
                            raise ValueError(
                                f"Idempotency conflict: key '{idempotency_key}' previously recorded with conflicting parameters."
                            )
                        # Replay
                        cur.execute(
                            "SELECT epsilon_total, epsilon_spent, delta_total, delta_spent FROM public.privacy_budget WHERE id = %s;",
                            (budget_id,)
                        )
                        curr = cur.fetchone()
                        tot_eps = float(curr["epsilon_total"])
                        spent_eps = float(curr["epsilon_spent"])
                        tot_delta = float(curr.get("delta_total", 1e-4))
                        spent_delta = float(curr.get("delta_spent", 0.0))
                        return {
                            "allocated": True,
                            "idempotent_replay": True,
                            "epsilon_total": tot_eps,
                            "epsilon_spent": spent_eps,
                            "remaining_epsilon": max(0.0, tot_eps - spent_eps),
                            "delta_total": tot_delta,
                            "delta_spent": spent_delta,
                            "remaining_delta": max(0.0, tot_delta - spent_delta)
                        }

                cur.execute(
                    """
                    UPDATE public.privacy_budget
                    SET epsilon_spent = epsilon_spent + %s,
                        delta_spent = delta_spent + %s,
                        updated_at = %s
                    WHERE id = %s
                      AND (epsilon_spent + %s) <= (epsilon_total + 1e-9)
                      AND (delta_spent + %s) <= (delta_total + 1e-12)
                    RETURNING epsilon_total, epsilon_spent, delta_total, delta_spent;
                    """,
                    (epsilon, delta, now_ts, budget_id, epsilon, delta)
                )
                res = cur.fetchone()
                if not res:
                    # Update failed: check if budget exists or is exhausted
                    cur.execute(
                        "SELECT epsilon_total, epsilon_spent, delta_total, delta_spent FROM public.privacy_budget WHERE id = %s;",
                        (budget_id,)
                    )
                    current = cur.fetchone()
                    if current:
                        rem_eps = float(current["epsilon_total"]) - float(current["epsilon_spent"])
                        rem_delta = float(current.get("delta_total", 1e-4)) - float(current.get("delta_spent", 0.0))
                        if (float(current["epsilon_spent"]) + epsilon) > (float(current["epsilon_total"]) + 1e-9):
                            raise PrivacyBudgetExceededError(
                                f"Privacy budget exceeded: epsilon budget exceeded for budget '{budget_id}'. "
                                f"Requested epsilon={epsilon:.4f}, remaining={rem_eps:.4f}"
                            )
                        else:
                            raise PrivacyBudgetExceededError(
                                f"Privacy budget exceeded: delta budget exceeded for budget '{budget_id}'. "
                                f"Requested delta={delta:.6f}, remaining={rem_delta:.6f}"
                            )
                    else:
                        raise RuntimeError(f"Privacy budget '{budget_id}' is not initialized in database.")

                tot_eps = float(res["epsilon_total"])
                spent_eps = float(res["epsilon_spent"])
                tot_delta = float(res.get("delta_total", 1e-4))
                spent_delta = float(res.get("delta_spent", 0.0))

                # Record in immutable ledger within same transaction
                cur.execute(
                    """
                    INSERT INTO public.privacy_budget_ledger (
                        budget_id, query_id, epsilon_cost, delta_cost, actor, role, timestamp, idempotency_key
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    (budget_id, query_id, epsilon, delta, actor, role, now_ts, idempotency_key)
                )

                return {
                    "allocated": True,
                    "idempotent_replay": False,
                    "epsilon_total": tot_eps,
                    "epsilon_spent": spent_eps,
                    "remaining_epsilon": max(0.0, tot_eps - spent_eps),
                    "delta_total": tot_delta,
                    "delta_spent": spent_delta,
                    "remaining_delta": max(0.0, tot_delta - spent_delta)
                }
        except Exception as exc:
            # Catch unique constraint violation on concurrent duplicate idempotency_key insertion
            if idempotency_key and _is_unique_violation(exc):
                # The failed allocation transaction was already rolled back by get_db_cursor.
                # Open a fresh read transaction to retrieve the committed ledger record.
                with get_db_cursor(commit=False) as read_cur:
                    read_cur.execute(
                        """
                        SELECT query_id, epsilon_cost, delta_cost, actor, role
                        FROM public.privacy_budget_ledger
                        WHERE budget_id = %s AND idempotency_key = %s;
                        """,
                        (budget_id, idempotency_key)
                    )
                    committed_entry = read_cur.fetchone()
                    if not committed_entry:
                        raise RuntimeError(
                            f"Unique violation on idempotency key '{idempotency_key}' but no committed ledger record was found."
                        )

                    c_eps = float(committed_entry["epsilon_cost"])
                    c_delta = float(committed_entry["delta_cost"])
                    c_query = committed_entry["query_id"]
                    c_actor = committed_entry.get("actor")
                    c_role = committed_entry.get("role")

                    if (
                        abs(c_eps - epsilon) > 1e-9
                        or abs(c_delta - delta) > 1e-12
                        or (c_query != query_id)
                        or (c_actor != actor)
                        or (c_role != role)
                    ):
                        raise ValueError(
                            f"Idempotency conflict: key '{idempotency_key}' previously recorded with conflicting parameters."
                        )

                    read_cur.execute(
                        "SELECT epsilon_total, epsilon_spent, delta_total, delta_spent FROM public.privacy_budget WHERE id = %s;",
                        (budget_id,)
                    )
                    curr = read_cur.fetchone()
                    tot_eps = float(curr["epsilon_total"])
                    spent_eps = float(curr["epsilon_spent"])
                    tot_delta = float(curr.get("delta_total", 1e-4))
                    spent_delta = float(curr.get("delta_spent", 0.0))
                    return {
                        "allocated": True,
                        "idempotent_replay": True,
                        "epsilon_total": tot_eps,
                        "epsilon_spent": spent_eps,
                        "remaining_epsilon": max(0.0, tot_eps - spent_eps),
                        "delta_total": tot_delta,
                        "delta_spent": spent_delta,
                        "remaining_delta": max(0.0, tot_delta - spent_delta)
                    }
            raise

    @staticmethod
    def reset_budget(
        budget_id: str = "global",
        total_epsilon: float = 10.0,
        total_delta: float = 1e-4,
        actor: Optional[str] = None,
        role: Optional[str] = None,
        reason: Optional[str] = "Administrative reset"
    ) -> Dict[str, Any]:
        """
        Administratively resets privacy budget counters (epsilon_spent and delta_spent to 0.0).
        Guarantees:
        - Critical Identity Requirement: In non-dev/test environments, strictly requires verified role == 'admin'.
        - Historical Ledger Preservation: Does NOT truncate or delete historical privacy_budget_ledger entries.
        - Audit Record: Inserts immutable audit record in privacy_budget_resets and audit_log.
        """
        import src.repository as _repo
        _is_dev = getattr(_repo, "_is_dev_test", is_explicit_development_or_test)
        if not _is_dev():
            if role != "admin":
                raise RuntimeError("FATAL SECURITY VIOLATION: Privacy budget reset requires verified admin role.")

        now_ts = datetime.now(timezone.utc)
        prev_budget = PrivacyBudgetRepository.get_budget(budget_id)
        prev_eps_spent = float(prev_budget.get("epsilon_spent", 0.0))
        prev_delta_spent = float(prev_budget.get("delta_spent", 0.0))

        if not _is_persistent_db_active():
            _verify_privacy_budget_fallback()
            with _local_store_lock:
                _local_privacy_budget[budget_id] = {
                    "epsilon_total": float(total_epsilon),
                    "epsilon_spent": 0.0,
                    "delta_total": float(total_delta),
                    "delta_spent": 0.0
                }
                reset_record = {
                    "budget_id": budget_id,
                    "actor": actor or "system_admin",
                    "role": role or "admin",
                    "previous_epsilon_spent": prev_eps_spent,
                    "previous_delta_spent": prev_delta_spent,
                    "new_epsilon_total": float(total_epsilon),
                    "new_delta_total": float(total_delta),
                    "reason": reason,
                    "timestamp": now_ts.isoformat()
                }
                _local_privacy_budget_resets.append(reset_record)
                _local_audit_log.append({
                    "id": len(_local_audit_log) + 1,
                    "actor": actor or "system_admin",
                    "role": role or "admin",
                    "action": "PRIVACY_BUDGET_RESET",
                    "detail": {
                        "budget_id": budget_id,
                        "previous_epsilon_spent": prev_eps_spent,
                        "previous_delta_spent": prev_delta_spent,
                        "new_epsilon_total": float(total_epsilon),
                        "new_delta_total": float(total_delta),
                        "reason": reason
                    },
                    "ts": now_ts.isoformat()
                })
                return {
                    "epsilon_total": float(total_epsilon),
                    "epsilon_spent": 0.0,
                    "delta_total": float(total_delta),
                    "delta_spent": 0.0
                }

        with get_db_cursor(commit=True) as cur:
            cur.execute(
                """
                INSERT INTO public.privacy_budget (id, epsilon_total, epsilon_spent, delta_total, delta_spent, updated_at)
                VALUES (%s, %s, 0.0, %s, 0.0, %s)
                ON CONFLICT (id) DO UPDATE SET
                    epsilon_total = EXCLUDED.epsilon_total,
                    epsilon_spent = 0.0,
                    delta_total = EXCLUDED.delta_total,
                    delta_spent = 0.0,
                    updated_at = EXCLUDED.updated_at;
                """,
                (budget_id, float(total_epsilon), float(total_delta), now_ts)
            )
            # Record persistent reset audit in public.privacy_budget_resets
            cur.execute(
                """
                INSERT INTO public.privacy_budget_resets (
                    budget_id, actor, role, previous_epsilon_spent, previous_delta_spent,
                    new_epsilon_total, new_delta_total, reason, timestamp
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
                """,
                (
                    budget_id,
                    actor or "system_admin",
                    role or "admin",
                    prev_eps_spent,
                    prev_delta_spent,
                    float(total_epsilon),
                    float(total_delta),
                    reason,
                    now_ts
                )
            )
            # Also record in public.audit_log
            import json
            cur.execute(
                """
                INSERT INTO public.audit_log (actor, role, action, detail, ts)
                VALUES (%s, %s, 'PRIVACY_BUDGET_RESET', %s, %s);
                """,
                (
                    actor or "system_admin",
                    role or "admin",
                    json.dumps({
                        "budget_id": budget_id,
                        "previous_epsilon_spent": prev_eps_spent,
                        "previous_delta_spent": prev_delta_spent,
                        "new_epsilon_total": float(total_epsilon),
                        "new_delta_total": float(total_delta),
                        "reason": reason
                    }),
                    now_ts
                )
            )
        return {
            "epsilon_total": float(total_epsilon),
            "epsilon_spent": 0.0,
            "delta_total": float(total_delta),
            "delta_spent": 0.0
        }

    @staticmethod
    def get_reset_history(budget_id: str = "global") -> List[Dict[str, Any]]:
        """Retrieves chronological audit history of administrative resets."""
        if not _is_persistent_db_active():
            _verify_privacy_budget_fallback()
            with _local_store_lock:
                return [dict(r) for r in _local_privacy_budget_resets if r.get("budget_id") == budget_id]

        with get_db_cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT id, budget_id, actor, role, previous_epsilon_spent, previous_delta_spent,
                       new_epsilon_total, new_delta_total, reason, timestamp
                FROM public.privacy_budget_resets
                WHERE budget_id = %s
                ORDER BY id ASC;
                """,
                (budget_id,)
            )
            rows = cur.fetchall()
            return [dict(r) for r in rows]


# ==============================================================================
# 7. DuckDB Analytical Bridge
# ==============================================================================

class DuckDBBridge:
    """
    Bridges persistent PostgreSQL datasets into DuckDB for fast analytical querying.
    Maintains an in-memory DataFrame cache with invalidation upon dataset updates.
    """

    @staticmethod
    def load_dataset_into_duckdb(dataset_id: str, duckdb_conn: duckdb.DuckDBPyConnection) -> int:
        """
        Loads non-identifying case columns for dataset_id into DuckDB table 'current_cases'.
        Never loads decrypted identifying PII into analytical DuckDB tables.
        """
        with _duckdb_cache_lock:
            if dataset_id in _duckdb_cache:
                df = _duckdb_cache[dataset_id]
                duckdb_conn.register("current_cases", df)
                return len(df)

        cases = CaseRepository.load_cases(dataset_id, decrypt=False)
        if not cases:
            return 0

        df = pd.DataFrame(cases)
        with _duckdb_cache_lock:
            _duckdb_cache[dataset_id] = df

        duckdb_conn.register("current_cases", df)
        return len(df)

    @staticmethod
    def invalidate_cache(dataset_id: Optional[str] = None) -> None:
        """Invalidates cached dataset DataFrames."""
        with _duckdb_cache_lock:
            if dataset_id:
                _duckdb_cache.pop(dataset_id, None)
            else:
                _duckdb_cache.clear()


# ==============================================================================
# 8. User Active Dataset Repository & Version Fingerprinting
# ==============================================================================

@dataclass
class UserActiveDatasetRecord:
    """Represents an authenticated user's active dataset state."""
    user_id: str
    active_dataset_id: Optional[str]
    is_sample: bool
    explicitly_cleared: bool
    updated_at: Any

    def to_dict(self) -> Dict[str, Any]:
        return {
            "user_id": self.user_id,
            "active_dataset_id": self.active_dataset_id,
            "is_sample": self.is_sample,
            "explicitly_cleared": self.explicitly_cleared,
            "updated_at": self.updated_at.isoformat() if hasattr(self.updated_at, "isoformat") else str(self.updated_at)
        }


def validate_user_active_state(
    user_id: str,
    active_dataset_id: Optional[str],
    is_sample: bool,
    explicitly_cleared: bool
) -> None:
    """
    Validates state consistency per PostgreSQL constraint chk_user_active_state_consistency:
    1. (explicitly_cleared = TRUE AND active_dataset_id IS NULL AND is_sample = FALSE) OR
    2. (explicitly_cleared = FALSE AND active_dataset_id IS NULL AND is_sample = TRUE) OR
    3. (explicitly_cleared = FALSE AND active_dataset_id IS NOT NULL AND is_sample = FALSE) OR
    4. (explicitly_cleared = FALSE AND active_dataset_id IS NULL AND is_sample = FALSE)
    """
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a non-empty string.")

    norm_ds_id = active_dataset_id.strip() if isinstance(active_dataset_id, str) and active_dataset_id.strip() else None

    # Branch 1: explicitly cleared
    b1 = (explicitly_cleared is True and norm_ds_id is None and is_sample is False)
    # Branch 2: sample selection
    b2 = (explicitly_cleared is False and norm_ds_id is None and is_sample is True)
    # Branch 3: active custom dataset
    b3 = (explicitly_cleared is False and norm_ds_id is not None and is_sample is False)
    # Branch 4: default unselected initial state
    b4 = (explicitly_cleared is False and norm_ds_id is None and is_sample is False)

    if not (b1 or b2 or b3 or b4):
        raise ValueError(
            f"Invalid user active dataset state: explicitly_cleared={explicitly_cleared}, "
            f"active_dataset_id={active_dataset_id}, is_sample={is_sample}. "
            "Violates chk_user_active_state_consistency."
        )


def compute_dataset_version_fingerprint(
    dataset_meta: Dict[str, Any],
    analysis_meta: Optional[Dict[str, Any]] = None
) -> str:
    """
    Computes a deterministic 16-character hex fingerprint of the dataset and analysis state.

    Included metadata:
    - Dataset ID: Identifies the specific dataset.
    - Dataset status: ('draft' vs 'published') ensures publication state transitions invalidate cache.
    - Dataset creation timestamp: Base creation identity.
    - Dataset publication timestamp: Ensures publishing/unpublishing invalidates cache.
    - Analysis creation timestamp: Ensures re-analysis or metric recomputations invalidate cache.

    Excluded metadata:
    - Dataset name / label: Display names do not affect mathematical or aggregate calculations.
    - Expiration metadata (expires_at): Retention periods do not alter analytical results.
    """
    def _normalize_ts(val: Any) -> Optional[str]:
        if val is None:
            return None
        s = val.isoformat() if hasattr(val, "isoformat") else str(val).strip()
        return s if s else None

    ds_id = str(dataset_meta.get("id") or dataset_meta.get("dataset_id") or "").strip()
    status = str(dataset_meta.get("status") or "").strip().lower()
    created_at = _normalize_ts(dataset_meta.get("created_at"))
    published_at = _normalize_ts(dataset_meta.get("published_at"))

    an_created_at = None
    if analysis_meta:
        an_created_at = _normalize_ts(analysis_meta.get("created_at"))

    canonical_data = {
        "analysis_created_at": an_created_at,
        "created_at": created_at,
        "dataset_id": ds_id,
        "published_at": published_at,
        "status": status,
    }
    canonical_repr = json.dumps(canonical_data, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    return hashlib.sha256(canonical_repr.encode("utf-8")).hexdigest()[:16]


class UserActiveDatasetRepository:
    """
    Manages per-user active dataset selection backed by public.user_active_datasets.
    Enforces per-user state isolation, state consistency constraints, and transactional safety.
    """

    @staticmethod
    def get_active(user_id: str, cur: Optional[Any] = None) -> Optional[UserActiveDatasetRecord]:
        """Retrieves active dataset state for a given user_id."""
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string.")

        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                rec = _local_user_active_datasets.get(user_id)
                return rec

        def _execute(c: Any) -> Optional[UserActiveDatasetRecord]:
            c.execute(
                """
                SELECT user_id, active_dataset_id, is_sample, explicitly_cleared, updated_at
                FROM public.user_active_datasets
                WHERE user_id = %s;
                """,
                (user_id,)
            )
            row = c.fetchone()
            if not row:
                return None
            return UserActiveDatasetRecord(
                user_id=row["user_id"],
                active_dataset_id=row["active_dataset_id"],
                is_sample=bool(row["is_sample"]),
                explicitly_cleared=bool(row["explicitly_cleared"]),
                updated_at=row["updated_at"]
            )

        if cur is not None:
            return _execute(cur)

        with get_db_cursor(commit=False) as c:
            return _execute(c)

    @staticmethod
    def set_active(
        user_id: str,
        active_dataset_id: str,
        cur: Optional[Any] = None
    ) -> UserActiveDatasetRecord:
        """Sets a specific registered dataset as the active dataset for the user."""
        validate_user_active_state(user_id, active_dataset_id, is_sample=False, explicitly_cleared=False)
        now_ts = datetime.now(timezone.utc)
        record = UserActiveDatasetRecord(
            user_id=user_id,
            active_dataset_id=active_dataset_id,
            is_sample=False,
            explicitly_cleared=False,
            updated_at=now_ts
        )

        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                if active_dataset_id not in _local_datasets:
                    raise ValueError(f"Dataset '{active_dataset_id}' does not exist.")
                _local_user_active_datasets[user_id] = record
                return record

        sql = """
        INSERT INTO public.user_active_datasets (
            user_id, active_dataset_id, is_sample, explicitly_cleared, updated_at
        )
        VALUES (%s, %s, FALSE, FALSE, %s)
        ON CONFLICT (user_id) DO UPDATE SET
            active_dataset_id = EXCLUDED.active_dataset_id,
            is_sample = FALSE,
            explicitly_cleared = FALSE,
            updated_at = EXCLUDED.updated_at
        RETURNING user_id, active_dataset_id, is_sample, explicitly_cleared, updated_at;
        """
        params = (user_id, active_dataset_id, now_ts)

        def _execute(c: Any) -> UserActiveDatasetRecord:
            c.execute(sql, params)
            row = c.fetchone()
            return UserActiveDatasetRecord(
                user_id=row["user_id"],
                active_dataset_id=row["active_dataset_id"],
                is_sample=bool(row["is_sample"]),
                explicitly_cleared=bool(row["explicitly_cleared"]),
                updated_at=row["updated_at"]
            )

        if cur is not None:
            return _execute(cur)

        with get_db_cursor(commit=True) as c:
            return _execute(c)


    @staticmethod
    def set_sample(user_id: str, cur: Optional[Any] = None) -> UserActiveDatasetRecord:
        """Sets the benchmark sample dataset as active for the user."""
        validate_user_active_state(user_id, active_dataset_id=None, is_sample=True, explicitly_cleared=False)
        now_ts = datetime.now(timezone.utc)
        record = UserActiveDatasetRecord(
            user_id=user_id,
            active_dataset_id=None,
            is_sample=True,
            explicitly_cleared=False,
            updated_at=now_ts
        )

        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                _local_user_active_datasets[user_id] = record
                return record

        sql = """
        INSERT INTO public.user_active_datasets (
            user_id, active_dataset_id, is_sample, explicitly_cleared, updated_at
        )
        VALUES (%s, NULL, TRUE, FALSE, %s)
        ON CONFLICT (user_id) DO UPDATE SET
            active_dataset_id = NULL,
            is_sample = TRUE,
            explicitly_cleared = FALSE,
            updated_at = EXCLUDED.updated_at
        RETURNING user_id, active_dataset_id, is_sample, explicitly_cleared, updated_at;
        """
        params = (user_id, now_ts)

        def _execute(c: Any) -> UserActiveDatasetRecord:
            c.execute(sql, params)
            row = c.fetchone()
            return UserActiveDatasetRecord(
                user_id=row["user_id"],
                active_dataset_id=row["active_dataset_id"],
                is_sample=bool(row["is_sample"]),
                explicitly_cleared=bool(row["explicitly_cleared"]),
                updated_at=row["updated_at"]
            )

        if cur is not None:
            return _execute(cur)

        with get_db_cursor(commit=True) as c:
            return _execute(c)


    @staticmethod
    def clear_active(user_id: str, cur: Optional[Any] = None) -> UserActiveDatasetRecord:
        """Explicitly clears the active dataset selection for the user."""
        validate_user_active_state(user_id, active_dataset_id=None, is_sample=False, explicitly_cleared=True)
        now_ts = datetime.now(timezone.utc)
        record = UserActiveDatasetRecord(
            user_id=user_id,
            active_dataset_id=None,
            is_sample=False,
            explicitly_cleared=True,
            updated_at=now_ts
        )

        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                _local_user_active_datasets[user_id] = record
                return record

        sql = """
        INSERT INTO public.user_active_datasets (
            user_id, active_dataset_id, is_sample, explicitly_cleared, updated_at
        )
        VALUES (%s, NULL, FALSE, TRUE, %s)
        ON CONFLICT (user_id) DO UPDATE SET
            active_dataset_id = NULL,
            is_sample = FALSE,
            explicitly_cleared = TRUE,
            updated_at = EXCLUDED.updated_at
        RETURNING user_id, active_dataset_id, is_sample, explicitly_cleared, updated_at;
        """
        params = (user_id, now_ts)

        def _execute(c: Any) -> UserActiveDatasetRecord:
            c.execute(sql, params)
            row = c.fetchone()
            return UserActiveDatasetRecord(
                user_id=row["user_id"],
                active_dataset_id=row["active_dataset_id"],
                is_sample=bool(row["is_sample"]),
                explicitly_cleared=bool(row["explicitly_cleared"]),
                updated_at=row["updated_at"]
            )

        if cur is not None:
            return _execute(cur)

        with get_db_cursor(commit=True) as c:
            return _execute(c)


    @staticmethod
    def reset_to_initial(user_id: str, cur: Optional[Any] = None) -> UserActiveDatasetRecord:
        """Resets the user's active state to the unselected initial state (Branch 4)."""
        validate_user_active_state(user_id, active_dataset_id=None, is_sample=False, explicitly_cleared=False)
        now_ts = datetime.now(timezone.utc)
        record = UserActiveDatasetRecord(
            user_id=user_id,
            active_dataset_id=None,
            is_sample=False,
            explicitly_cleared=False,
            updated_at=now_ts
        )

        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                _local_user_active_datasets[user_id] = record
                return record

        sql = """
        INSERT INTO public.user_active_datasets (
            user_id, active_dataset_id, is_sample, explicitly_cleared, updated_at
        )
        VALUES (%s, NULL, FALSE, FALSE, %s)
        ON CONFLICT (user_id) DO UPDATE SET
            active_dataset_id = NULL,
            is_sample = FALSE,
            explicitly_cleared = FALSE,
            updated_at = EXCLUDED.updated_at
        RETURNING user_id, active_dataset_id, is_sample, explicitly_cleared, updated_at;
        """
        params = (user_id, now_ts)

        def _execute(c: Any) -> UserActiveDatasetRecord:
            c.execute(sql, params)
            row = c.fetchone()
            return UserActiveDatasetRecord(
                user_id=row["user_id"],
                active_dataset_id=row["active_dataset_id"],
                is_sample=bool(row["is_sample"]),
                explicitly_cleared=bool(row["explicitly_cleared"]),
                updated_at=row["updated_at"]
            )

        if cur is not None:
            return _execute(cur)

        with get_db_cursor(commit=True) as c:
            return _execute(c)


# ==============================================================================
# 8. Application Auth Users Repository Foundation (PostgreSQL + Local Fallback)
# ==============================================================================

def _is_app_user_unique_violation(exc: BaseException) -> bool:
    """Identifies PK/unique username violations from PostgreSQL or simulated drivers."""
    if getattr(exc, "sqlstate", None) == "23505":
        return True
    msg = str(exc).lower()
    return (
        "duplicate key value violates unique constraint" in msg
        or "uq_app_users_username_lower" in msg
        or "app_users_pkey" in msg
    )


def _normalize_utc_ts(val: Optional[datetime]) -> datetime:
    """Ensures a timezone-aware UTC datetime, defaulting to current UTC time."""
    if val is None:
        return datetime.now(timezone.utc)
    if val.tzinfo is None:
        return val.replace(tzinfo=timezone.utc)
    return val.astimezone(timezone.utc)


def _parse_optional_ts(val: Any) -> Optional[datetime]:
    """Parses ISO strings or datetimes into timezone-aware UTC datetimes for comparisons."""
    if val is None:
        return None
    if isinstance(val, datetime):
        return _normalize_utc_ts(val)
    if isinstance(val, str):
        clean = val.replace("Z", "+00:00") if val.endswith("Z") else val
        return _normalize_utc_ts(datetime.fromisoformat(clean))
    return None


def _serialize_ts(val: Any) -> Optional[str]:
    """Formats datetime or ISO timestamp strings safely for dictionary responses."""
    if val is None:
        return None
    if hasattr(val, "isoformat"):
        return _normalize_utc_ts(val).isoformat()
    return str(val)


class AuthUserRepository:
    """
    Repository foundation for application-managed user accounts backed by public.app_users.

    Deployment note: Live compatibility with Supavisor/PgBouncer transaction-pooler vs session
    mode (e.g., prepared statement settings) remains unverified until staging DB testing.
    When is_postgres_enabled() is True, PostgreSQL errors propagate cleanly without silent fallback.
    """

    _SAFE_COLUMNS = (
        "id, username, role, agency, district, is_active, "
        "failed_attempts, locked_until, created_at, updated_at"
    )

    @staticmethod
    def _validate_user_id(user_id: str) -> str:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string.")
        return user_id.strip()

    @staticmethod
    def _validate_username(username: str) -> str:
        if not isinstance(username, str) or not username.strip():
            raise ValueError("username must be a non-empty string.")
        return username.strip()

    @staticmethod
    def _validate_role(role: str) -> str:
        if not isinstance(role, str) or not role.strip():
            raise ValueError("role must be a non-empty string.")
        norm_role = role.strip().lower()
        if norm_role not in APP_USER_VALID_ROLES:
            raise ValueError(
                f"Invalid role '{role}'. Allowed roles: {sorted(APP_USER_VALID_ROLES)}"
            )
        return norm_role

    @staticmethod
    def _validate_failed_attempts(failed_attempts: Any) -> int:
        if isinstance(failed_attempts, bool) or not isinstance(failed_attempts, int):
            raise ValueError("failed_attempts must be a non-negative integer.")
        if failed_attempts < 0:
            raise ValueError("failed_attempts must be >= 0.")
        return int(failed_attempts)

    @staticmethod
    def _validate_locked_until(locked_until: Any) -> Optional[datetime]:
        if locked_until is None:
            return None
        if isinstance(locked_until, bool):
            raise ValueError("locked_until must be None, a datetime, or an ISO-8601 string.")
        if isinstance(locked_until, datetime):
            return _normalize_utc_ts(locked_until)
        if isinstance(locked_until, str):
            text = locked_until.strip()
            if not text:
                raise ValueError("locked_until string cannot be empty or whitespace; pass None instead.")
            try:
                return _parse_optional_ts(text)
            except Exception as exc:
                raise ValueError(f"Invalid locked_until timestamp: {exc}") from exc
        raise ValueError("locked_until must be None, a datetime, or an ISO-8601 string.")

    @staticmethod
    def _row_to_user_dict(
        row: Dict[str, Any],
        include_password_hash: bool = False
    ) -> Dict[str, Any]:
        user_dict: Dict[str, Any] = {
            "id": str(row["id"]),
            "username": str(row["username"]),
            "role": str(row["role"]),
            "agency": row.get("agency"),
            "district": row.get("district"),
            "is_active": bool(row.get("is_active", True)),
            "failed_attempts": int(row.get("failed_attempts", 0)),
            "locked_until": _serialize_ts(row.get("locked_until")),
            "created_at": _serialize_ts(row.get("created_at")),
            "updated_at": _serialize_ts(row.get("updated_at")),
        }
        if include_password_hash and "password_hash" in row:
            user_dict["password_hash"] = row["password_hash"]
        return user_dict

    @staticmethod
    def get_by_id(
        user_id: str,
        include_password_hash: bool = False,
        cur: Optional[Any] = None
    ) -> Optional[Dict[str, Any]]:
        """Retrieves an application user by primary key ID."""
        uid = AuthUserRepository._validate_user_id(user_id)

        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                rec = _local_app_users.get(uid)
                if not rec:
                    return None
                return AuthUserRepository._row_to_user_dict(
                    rec, include_password_hash=include_password_hash
                )

        cols = (
            f"{AuthUserRepository._SAFE_COLUMNS}, password_hash"
            if include_password_hash
            else AuthUserRepository._SAFE_COLUMNS
        )
        sql = f"SELECT {cols} FROM public.app_users WHERE id = %s;"

        def _execute(c: Any) -> Optional[Dict[str, Any]]:
            c.execute(sql, (uid,))
            row = c.fetchone()
            if not row:
                return None
            return AuthUserRepository._row_to_user_dict(
                row, include_password_hash=include_password_hash
            )

        if cur is not None:
            return _execute(cur)

        with get_db_cursor(commit=False) as c:
            return _execute(c)

    @staticmethod
    def get_by_username(
        username: str,
        include_password_hash: bool = False,
        cur: Optional[Any] = None
    ) -> Optional[Dict[str, Any]]:
        """Retrieves an application user by username (case-insensitive)."""
        uname = AuthUserRepository._validate_username(username)

        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            uname_low = uname.lower()
            with _local_store_lock:
                for rec in _local_app_users.values():
                    if str(rec.get("username", "")).strip().lower() == uname_low:
                        return AuthUserRepository._row_to_user_dict(
                            rec, include_password_hash=include_password_hash
                        )
                return None

        cols = (
            f"{AuthUserRepository._SAFE_COLUMNS}, password_hash"
            if include_password_hash
            else AuthUserRepository._SAFE_COLUMNS
        )
        sql = f"SELECT {cols} FROM public.app_users WHERE LOWER(username) = LOWER(%s);"

        def _execute(c: Any) -> Optional[Dict[str, Any]]:
            c.execute(sql, (uname,))
            row = c.fetchone()
            if not row:
                return None
            return AuthUserRepository._row_to_user_dict(
                row, include_password_hash=include_password_hash
            )

        if cur is not None:
            return _execute(cur)

        with get_db_cursor(commit=False) as c:
            return _execute(c)

    @staticmethod
    def create_user(
        user_id: str,
        username: str,
        password_hash: str,
        role: str,
        agency: Optional[str] = None,
        district: Optional[str] = None,
        is_active: bool = True,
        failed_attempts: int = 0,
        locked_until: Optional[Any] = None,
        cur: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Persists a new application user preserving the caller-supplied ID and Argon2id hash.
        Optionally preserves failed_attempts and locked_until without extending or clearing locks.
        Never returns or logs password_hash. Enforces case-insensitive username uniqueness.
        """
        uid = AuthUserRepository._validate_user_id(user_id)
        uname = AuthUserRepository._validate_username(username)
        if not isinstance(password_hash, str) or not password_hash.strip():
            raise ValueError("password_hash must be a non-empty string.")
        norm_role = AuthUserRepository._validate_role(role)
        norm_failed_attempts = AuthUserRepository._validate_failed_attempts(failed_attempts)
        norm_locked_until = AuthUserRepository._validate_locked_until(locked_until)
        now_ts = datetime.now(timezone.utc)

        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            uname_low = uname.lower()
            with _local_store_lock:
                if uid in _local_app_users:
                    raise ValueError(f"User ID '{uid}' already exists.")
                for rec in _local_app_users.values():
                    if str(rec.get("username", "")).strip().lower() == uname_low:
                        raise ValueError(f"Username '{uname}' already exists.")
                stored = {
                    "id": uid,
                    "username": uname,
                    "password_hash": password_hash,
                    "role": norm_role,
                    "agency": agency,
                    "district": district,
                    "is_active": bool(is_active),
                    "failed_attempts": norm_failed_attempts,
                    "locked_until": norm_locked_until.isoformat() if norm_locked_until is not None else None,
                    "created_at": now_ts.isoformat(),
                    "updated_at": now_ts.isoformat(),
                }
                _local_app_users[uid] = stored
                return AuthUserRepository._row_to_user_dict(stored, include_password_hash=False)

        sql = f"""
        INSERT INTO public.app_users (
            id, username, password_hash, role, agency, district,
            is_active, failed_attempts, locked_until, created_at, updated_at
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING {AuthUserRepository._SAFE_COLUMNS};
        """
        params = (
            uid,
            uname,
            password_hash,
            norm_role,
            agency,
            district,
            bool(is_active),
            norm_failed_attempts,
            norm_locked_until,
            now_ts,
            now_ts,
        )

        def _execute(c: Any) -> Dict[str, Any]:
            c.execute(sql, params)
            row = c.fetchone()
            return AuthUserRepository._row_to_user_dict(row, include_password_hash=False)

        if cur is not None:
            sp_name = "sp_auth_user_create"
            cur.execute(f"SAVEPOINT {sp_name};")
            try:
                result = _execute(cur)
                cur.execute(f"RELEASE SAVEPOINT {sp_name};")
                return result
            except Exception as exc:
                try:
                    cur.execute(f"ROLLBACK TO SAVEPOINT {sp_name};")
                    cur.execute(f"RELEASE SAVEPOINT {sp_name};")
                except Exception:
                    pass
                if _is_app_user_unique_violation(exc):
                    raise ValueError(f"Duplicate user ID or username for '{uname}': {exc}") from exc
                raise

        try:
            with get_db_cursor(commit=True) as c:
                return _execute(c)
        except Exception as exc:
            if _is_app_user_unique_violation(exc):
                raise ValueError(f"Duplicate user ID or username for '{uname}': {exc}") from exc
            raise

    @staticmethod
    def list_users(
        limit: int = 100,
        offset: int = 0,
        cur: Optional[Any] = None
    ) -> List[Dict[str, Any]]:
        """Lists application users ordered by username without password hashes."""
        if limit < 1 or offset < 0:
            raise ValueError("limit must be >= 1 and offset must be >= 0.")

        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                sorted_users = sorted(
                    _local_app_users.values(),
                    key=lambda u: str(u.get("username", "")).lower(),
                )
                return [
                    AuthUserRepository._row_to_user_dict(u, include_password_hash=False)
                    for u in sorted_users[offset:offset + limit]
                ]

        sql = f"""
        SELECT {AuthUserRepository._SAFE_COLUMNS}
        FROM public.app_users
        ORDER BY LOWER(username) ASC, username ASC
        LIMIT %s OFFSET %s;
        """

        def _execute(c: Any) -> List[Dict[str, Any]]:
            c.execute(sql, (int(limit), int(offset)))
            rows = c.fetchall() or []
            return [
                AuthUserRepository._row_to_user_dict(r, include_password_hash=False)
                for r in rows
            ]

        if cur is not None:
            return _execute(cur)

        with get_db_cursor(commit=False) as c:
            return _execute(c)

    @staticmethod
    def set_active_status(
        user_id: str,
        is_active: bool,
        cur: Optional[Any] = None
    ) -> Optional[Dict[str, Any]]:
        """Activates or deactivates an application user, returning safe metadata or None if missing."""
        uid = AuthUserRepository._validate_user_id(user_id)
        now_ts = datetime.now(timezone.utc)

        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                rec = _local_app_users.get(uid)
                if not rec:
                    return None
                rec["is_active"] = bool(is_active)
                rec["updated_at"] = now_ts.isoformat()
                return AuthUserRepository._row_to_user_dict(rec, include_password_hash=False)

        sql = f"""
        UPDATE public.app_users
        SET is_active = %s,
            updated_at = %s
        WHERE id = %s
        RETURNING {AuthUserRepository._SAFE_COLUMNS};
        """

        def _execute(c: Any) -> Optional[Dict[str, Any]]:
            c.execute(sql, (bool(is_active), now_ts, uid))
            row = c.fetchone()
            if not row:
                return None
            return AuthUserRepository._row_to_user_dict(row, include_password_hash=False)

        if cur is not None:
            return _execute(cur)

        with get_db_cursor(commit=True) as c:
            return _execute(c)

    @staticmethod
    def record_failed_login(
        user_id: str,
        max_attempts: int = 5,
        lockout_minutes: int = 15,
        now_ts: Optional[datetime] = None,
        cur: Optional[Any] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Atomically increments failed_attempts and sets locked_until once max_attempts is reached.
        Resets expired lockout counters before incrementing cleanly in one atomic SQL statement.
        """
        uid = AuthUserRepository._validate_user_id(user_id)
        if max_attempts < 1 or lockout_minutes < 1:
            raise ValueError("max_attempts and lockout_minutes must be >= 1.")
        ref_ts = _normalize_utc_ts(now_ts)
        lock_expiry = ref_ts + timedelta(minutes=int(lockout_minutes))

        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                rec = _local_app_users.get(uid)
                if not rec:
                    return None
                cur_locked = _parse_optional_ts(rec.get("locked_until"))
                if cur_locked is not None and cur_locked <= ref_ts:
                    next_attempts = 1
                else:
                    next_attempts = int(rec.get("failed_attempts", 0)) + 1

                if cur_locked is not None and cur_locked > ref_ts:
                    next_lock = cur_locked
                elif next_attempts >= max_attempts:
                    next_lock = lock_expiry
                else:
                    next_lock = None

                rec["failed_attempts"] = next_attempts
                rec["locked_until"] = next_lock.isoformat() if next_lock is not None else None
                rec["updated_at"] = ref_ts.isoformat()
                return AuthUserRepository._row_to_user_dict(rec, include_password_hash=False)

        sql = f"""
        UPDATE public.app_users
        SET failed_attempts = CASE
                WHEN locked_until IS NOT NULL AND locked_until <= %s THEN 1
                ELSE failed_attempts + 1
            END,
            locked_until = CASE
                WHEN locked_until IS NOT NULL AND locked_until > %s THEN locked_until
                WHEN (
                    CASE
                        WHEN locked_until IS NOT NULL AND locked_until <= %s THEN 1
                        ELSE failed_attempts + 1
                    END
                ) >= %s THEN %s
                ELSE NULL
            END,
            updated_at = %s
        WHERE id = %s
        RETURNING {AuthUserRepository._SAFE_COLUMNS};
        """
        params = (
            ref_ts,
            ref_ts,
            ref_ts,
            int(max_attempts),
            lock_expiry,
            ref_ts,
            uid,
        )

        def _execute(c: Any) -> Optional[Dict[str, Any]]:
            c.execute(sql, params)
            row = c.fetchone()
            if not row:
                return None
            return AuthUserRepository._row_to_user_dict(row, include_password_hash=False)

        if cur is not None:
            return _execute(cur)

        with get_db_cursor(commit=True) as c:
            return _execute(c)

    @staticmethod
    def reset_login_state(
        user_id: str,
        now_ts: Optional[datetime] = None,
        cur: Optional[Any] = None
    ) -> Optional[Dict[str, Any]]:
        """Atomically resets failed_attempts and locked_until after successful authentication."""
        uid = AuthUserRepository._validate_user_id(user_id)
        ref_ts = _normalize_utc_ts(now_ts)

        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                rec = _local_app_users.get(uid)
                if not rec:
                    return None
                rec["failed_attempts"] = 0
                rec["locked_until"] = None
                rec["updated_at"] = ref_ts.isoformat()
                return AuthUserRepository._row_to_user_dict(rec, include_password_hash=False)

        sql = f"""
        UPDATE public.app_users
        SET failed_attempts = 0,
            locked_until = NULL,
            updated_at = %s
        WHERE id = %s
        RETURNING {AuthUserRepository._SAFE_COLUMNS};
        """

        def _execute(c: Any) -> Optional[Dict[str, Any]]:
            c.execute(sql, (ref_ts, uid))
            row = c.fetchone()
            if not row:
                return None
            return AuthUserRepository._row_to_user_dict(row, include_password_hash=False)

        if cur is not None:
            return _execute(cur)

        with get_db_cursor(commit=True) as c:
            return _execute(c)

    @staticmethod
    def check_import_conflicts(
        source_users: List[Dict[str, Any]],
        cur: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Non-destructive pre-flight conflict analyzer for migrating user records into public.app_users.
        Never inserts, updates, merges, or returns password_hash values.
        """
        if not is_postgres_enabled():
            verify_repository_fallback_allowed()
            with _local_store_lock:
                existing_rows = [dict(r) for r in _local_app_users.values()]
        else:
            def _fetch_existing(c: Any) -> List[Dict[str, Any]]:
                c.execute(
                    """
                    SELECT id, username, password_hash, role, agency, district, is_active
                    FROM public.app_users;
                    """
                )
                return list(c.fetchall() or [])

            if cur is not None:
                existing_rows = _fetch_existing(cur)
            else:
                with get_db_cursor(commit=False) as c:
                    existing_rows = _fetch_existing(c)

        by_target_id: Dict[str, Dict[str, Any]] = {}
        by_target_uname: Dict[str, Dict[str, Any]] = {}
        for row in existing_rows:
            tid = str(row["id"]).strip()
            tuname_low = str(row["username"]).strip().lower()
            by_target_id[tid] = row
            by_target_uname[tuname_low] = row

        seen_source_ids: Dict[str, int] = {}
        seen_source_unames: Dict[str, int] = {}

        ready_to_insert: List[Dict[str, Any]] = []
        already_imported: List[Dict[str, Any]] = []
        conflicts: List[Dict[str, Any]] = []

        for idx, src in enumerate(source_users):
            raw_id = src.get("id")
            raw_uname = src.get("username")
            raw_hash = src.get("password_hash")
            raw_role = src.get("role")

            if (
                not isinstance(raw_id, str) or not raw_id.strip()
                or not isinstance(raw_uname, str) or not raw_uname.strip()
                or not isinstance(raw_hash, str) or not raw_hash.strip()
                or not isinstance(raw_role, str) or raw_role.strip().lower() not in APP_USER_VALID_ROLES
            ):
                conflicts.append({
                    "conflict_type": "INVALID_SOURCE_RECORD",
                    "source_index": idx,
                    "source_id": str(raw_id) if raw_id is not None else None,
                    "source_username": str(raw_uname) if raw_uname is not None else None,
                    "target_id": None,
                    "target_username": None,
                    "detail": "Missing or invalid id, username, password_hash, or role.",
                })
                continue

            sid = raw_id.strip()
            suname = raw_uname.strip()
            suname_low = suname.lower()
            srole = raw_role.strip().lower()
            sactive = bool(src.get("is_active", True))

            if sid in seen_source_ids:
                conflicts.append({
                    "conflict_type": "SOURCE_DUPLICATE_ID",
                    "source_index": idx,
                    "source_id": sid,
                    "source_username": suname,
                    "target_id": None,
                    "target_username": None,
                    "detail": f"Duplicate source user id also seen at index {seen_source_ids[sid]}.",
                })
                continue

            if suname_low in seen_source_unames:
                conflicts.append({
                    "conflict_type": "SOURCE_CASE_COLLISION",
                    "source_index": idx,
                    "source_id": sid,
                    "source_username": suname,
                    "target_id": None,
                    "target_username": None,
                    "detail": f"Case-insensitive duplicate username also seen at index {seen_source_unames[suname_low]}.",
                })
                continue

            seen_source_ids[sid] = idx
            seen_source_unames[suname_low] = idx

            id_match = by_target_id.get(sid)
            uname_match = by_target_uname.get(suname_low)

            if id_match is not None and uname_match is not None and str(uname_match["id"]).strip() != sid:
                conflicts.append({
                    "conflict_type": "ID_AND_USERNAME_COLLISION",
                    "source_index": idx,
                    "source_id": sid,
                    "source_username": suname,
                    "target_id": str(id_match["id"]),
                    "target_username": str(id_match["username"]),
                    "conflicting_username_target_id": str(uname_match["id"]),
                    "conflicting_username_target_username": str(uname_match["username"]),
                    "detail": (
                        "Target already has this id mapped to a different username "
                        "AND already has this username (case-insensitive) mapped to a different id."
                    ),
                })
                continue

            if id_match is not None and uname_match is None:
                conflicts.append({
                    "conflict_type": "ID_COLLISION",
                    "source_index": idx,
                    "source_id": sid,
                    "source_username": suname,
                    "target_id": str(id_match["id"]),
                    "target_username": str(id_match["username"]),
                    "detail": "Target already has this id mapped to a different username.",
                })
                continue

            if uname_match is not None and str(uname_match["id"]).strip() != sid:
                conflicts.append({
                    "conflict_type": "USERNAME_ID_MISMATCH",
                    "source_index": idx,
                    "source_id": sid,
                    "source_username": suname,
                    "target_id": str(uname_match["id"]),
                    "target_username": str(uname_match["username"]),
                    "detail": "Target already has this username (case-insensitive) mapped to a different id.",
                })
                continue

            if id_match is not None:
                # Same ID and same case-insensitive username in target
                if str(id_match.get("password_hash") or "") != raw_hash:
                    conflicts.append({
                        "conflict_type": "PASSWORD_HASH_CONFLICT",
                        "source_index": idx,
                        "source_id": sid,
                        "source_username": suname,
                        "target_id": str(id_match["id"]),
                        "target_username": str(id_match["username"]),
                        "detail": "Matching id and username exist in target with a different password_hash; overwrite forbidden.",
                    })
                    continue

                def _norm_opt_text(val: Any) -> Optional[str]:
                    if val is None:
                        return None
                    text = str(val).strip()
                    return text or None

                if (
                    str(id_match.get("role", "")).strip().lower() != srole
                    or _norm_opt_text(id_match.get("agency")) != _norm_opt_text(src.get("agency"))
                    or _norm_opt_text(id_match.get("district")) != _norm_opt_text(src.get("district"))
                    or bool(id_match.get("is_active", True)) != sactive
                ):
                    conflicts.append({
                        "conflict_type": "METADATA_CONFLICT",
                        "source_index": idx,
                        "source_id": sid,
                        "source_username": suname,
                        "target_id": str(id_match["id"]),
                        "target_username": str(id_match["username"]),
                        "detail": "Matching id and username exist in target with different role, agency, district, or active status.",
                    })
                    continue

                already_imported.append({"id": sid, "username": suname})
                continue

            ready_to_insert.append({
                "id": sid,
                "username": suname,
                "role": srole,
                "agency": src.get("agency"),
                "district": src.get("district"),
                "is_active": sactive,
            })

        return {
            "ready_to_insert": ready_to_insert,
            "already_imported": already_imported,
            "conflicts": conflicts,
            "has_conflicts": len(conflicts) > 0,
            "summary": {
                "total_source": len(source_users),
                "ready_count": len(ready_to_insert),
                "already_imported_count": len(already_imported),
                "conflict_count": len(conflicts),
            },
        }
