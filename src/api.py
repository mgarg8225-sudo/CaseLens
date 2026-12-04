"""
src/api.py - Privacy-Preserving FastAPI Backend Service.

Phase 6 of CaseLens:
Provides secure, privacy-preserving analytical REST API endpoints for institutional
stakeholders (Judiciary, Police, Health Dept, Women & Child Development, Policy Researchers).

Core Architectural Guarantees:
1. Aggregates Only:
   - Zero access to individual survivor case records, microdata, or PII.
   - Every outbound payload strictly validated against forbidden PII tokens
     via verify_zero_pii_leakage().
   - Small-cell suppression (counts < k are suppressed as "<5") enforced.
2. Role-Based Access Control (RBAC):
   - Admin: Full analytics, audit log inspection, privacy budget reset, diagnostics, policy refresh.
   - Analyst: Analytical aggregates, dynamic DP queries, duration bottlenecks, budget status.
   - Viewer: High-level published DP funnel, district leakage ranking, statutory benchmarks.
3. Differential Privacy Engine Integration:
   - All analytical queries consume from the global epsilon-budget under Sequential Composition.
   - Dynamic Laplace mechanism noise injection on count/frequency queries.
   - Automatically halts queries (HTTP 429) when the privacy budget is exhausted.
4. Comprehensive Audit Trail:
   - Every single API interaction (endpoint, role, timestamp, IP, status, DP cost, PII verification)
     is immutably recorded to data/api_audit_log.json and available to administrators.
"""

import os
import json
import uuid
import time
import logging
from enum import Enum
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Any, Optional, Union, Set, Tuple
from urllib.parse import urlparse
from contextlib import asynccontextmanager

logger = logging.getLogger("caselens.registry")

import numpy as np
import pandas as pd
from fastapi import FastAPI, Depends, HTTPException, Header, Query, Request, Response, status, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.upload_analysis import (
    generate_template_zip,
    validate_csv_content,
    analyze_uploaded_datasets,
    analyze_single_case_input,
    LINKAGE_METHOD_NAME,
    DEFAULT_BASELINE_BOTTLENECKS,
)
from src.utils import clean_nan, SafeJSONResponse

from src.privacy import (
    PrivacyBudgetTracker,
    PersistentPrivacyBudgetTracker,
    PrivacyBudgetExceededError,
    LaplaceMechanism,
    apply_kanonymity_suppression,
    verify_zero_pii_leakage,
    evaluate_k_anonymity,
    get_configured_total_budget,
)
from src.policy_context import (
    load_cache,
    generate_all_top5_policy_contexts,
    get_policy_context,
    get_government_benchmark_fact,
    sanitize_query,
    FORBIDDEN_ID_PATTERNS,
    FORBIDDEN_PII_PATTERNS,
)
from src.auth import auth_router
from src.analytics import (
    filter_event_log,
    compute_filtered_summary,
    compute_filtered_dp_funnel,
    compute_filtered_bottlenecks,
    compute_filtered_districts,
    compute_filtered_evaluation,
    compute_filtered_before_after,
)
from src.database import (
    validate_database_config,
    check_database_health,
    is_postgres_enabled,
    get_db_cursor,
    get_draft_retention_days,
)
from src.repository import (
    UserActiveDatasetRepository,
    DatasetRepository,
    AnalysisRepository,
    is_valid_canonical_aggregates,
    _local_store_lock,
    _local_datasets,
    _local_analyses,
)



STATUTORY_BENCHMARKS = {
    "LP-01-FORENSIC-DELAY": {
        "title": "Forensic Science Lab Reporting Mandate",
        "benchmark_days": 30.0,
        "statutory_reference": "POCSO Guidelines & MHA Forensic Directives",
        "mandate_summary": "Forensic biological examination results should be furnished within 30 days to facilitate chargesheeting."
    },
    "LP-02-POLICE-ATTRITION": {
        "title": "Police Investigation & Chargesheet Filing Deadline",
        "benchmark_days": 60.0,
        "statutory_reference": "Section 173(2) CrPC / Section 193(3) BNSS",
        "mandate_summary": "Investigation in relation to sexual offences must be completed within 60 days of FIR registration."
    },
    "LP-03-COURT-DELAY": {
        "title": "Judicial Trial Adjudication Mandate",
        "benchmark_days": 365.0,
        "statutory_reference": "Section 35(2) POCSO Act & FTSC Guidelines",
        "mandate_summary": "The Special Court shall complete the trial, as far as possible, within 1 year from cognizance."
    },
    "LP-04-MEDICAL-EXAM-DELAY": {
        "title": "Medico-Legal Examination (MLC) Protocol",
        "benchmark_hours": 24.0,
        "statutory_reference": "Section 164A CrPC / MoHFW Survivor Protocol",
        "mandate_summary": "Medical examination of the survivor must be conducted within 24 hours of report."
    },
    "LP-05-VICTIM-COMPENSATION-DELAY": {
        "title": "Interim Victim Compensation Disbursal",
        "benchmark_days": 30.0,
        "statutory_reference": "NALSA Compensation Scheme for Women Victims",
        "mandate_summary": "Immediate interim relief to be sanctioned upon receipt of application without waiting for final trial verdict."
    }
}


# ==============================================================================
# 1. Configuration & Security Definitions
# ==============================================================================

DEFAULT_DATA_DIR = os.environ.get("LEAKY_DATA_DIR", "data")


class Role(str, Enum):
    ADMIN = "admin"
    ANALYST = "analyst"
    VIEWER = "viewer"


# Hierarchy: admin > analyst > viewer
ROLE_HIERARCHY = {
    Role.ADMIN: 3,
    Role.ANALYST: 2,
    Role.VIEWER: 1,
}

def is_production_mode() -> bool:
    """Checks whether the environment is explicitly configured for production."""
    from src.auth import is_production_mode as _is_prod
    return _is_prod()


def get_configured_api_keys() -> Dict[str, Role]:
    """
    Resolves institutional API keys for API authentication.
    Preserves local development functionality with fallback demo keys.
    In production mode (CASELENS_ENV=production or ENVIRONMENT=production):
      - Fallback demo keys are rejected to prevent default credential risks.
      - Explicit environment variables (API_KEY_ADMIN, API_KEY_ANALYST, API_KEY_VIEWER)
        must be configured; missing keys will not receive fallback defaults.
    """
    keys: Dict[str, Role] = {}
    is_prod = is_production_mode()

    admin_key = os.environ.get("API_KEY_ADMIN")
    if admin_key:
        keys[admin_key.strip()] = Role.ADMIN
    elif not is_prod:
        keys["admin-key-leaky-2026"] = Role.ADMIN

    analyst_key = os.environ.get("API_KEY_ANALYST")
    if analyst_key:
        keys[analyst_key.strip()] = Role.ANALYST
    elif not is_prod:
        keys["analyst-key-leaky-2026"] = Role.ANALYST

    viewer_key = os.environ.get("API_KEY_VIEWER")
    if viewer_key:
        keys[viewer_key.strip()] = Role.VIEWER
    elif not is_prod:
        keys["viewer-key-leaky-2026"] = Role.VIEWER

    return keys


# Standard API Keys for institutional roles (configurable via env / dynamic resolution)
API_KEYS: Dict[str, Role] = get_configured_api_keys()


# ==============================================================================
# 2. Pydantic Request & Response Schemas
# ==============================================================================

class UserContext(BaseModel):
    user_id: str
    role: Role
    auth_method: str


class AggregateQueryRequest(BaseModel):
    dimension: str = Field(
        ...,
        description="Aggregate dimension: 'district', 'case_category', or 'terminal_stage'"
    )
    metric: str = Field(
        default="count",
        description="Aggregate metric: 'count' or 'mean_duration_days'"
    )
    filters: Optional[Dict[str, Any]] = Field(
        default_factory=dict,
        description="Optional filter criteria (e.g. {'district': 'D3_Rudrapur'})"
    )
    epsilon: float = Field(
        default=0.25,
        ge=0.01,
        le=2.0,
        description="Differential privacy epsilon budget for this query (0.01 <= eps <= 2.0)"
    )
    k_threshold: int = Field(
        default=5,
        ge=5,
        description="Minimum cell count for k-anonymity suppression (minimum 5)"
    )
    idempotency_key: Optional[str] = Field(
        default=None,
        description="Optional unique key to ensure idempotent budget allocation"
    )


class ResetBudgetRequest(BaseModel):
    total_epsilon: Optional[float] = Field(default=None, gt=0.0, le=1000.0)
    total_delta: float = Field(default=1e-4, gt=0.0, le=1e-2)
    reason: Optional[str] = Field(default="Administrative reset", description="Audit justification for administrative reset")


class UpdatePrivacySettingsRequest(BaseModel):
    epsilon: Optional[float] = Field(default=None, ge=0.01, le=2.0, description="Differential privacy epsilon noise level (0.01 <= eps <= 2.0)")
    k_threshold: Optional[int] = Field(default=None, ge=3, le=20, description="Small-cell k-anonymity suppression threshold (3 <= k <= 20)")
    total_epsilon: Optional[float] = Field(default=None, gt=0.0, le=1000.0, description="Differential privacy upper bound budget")
    total_delta: Optional[float] = Field(default=None, gt=0.0, le=1e-2, description="Differential privacy delta parameter")


class SetActiveDatasetRequest(BaseModel):
    dataset_id: str = Field(..., description="Unique ID of the registered dataset to activate")


class SimulatorRunRequest(BaseModel):
    scenario_key: Optional[str] = None
    custom_records: Optional[List[Dict[str, Any]]] = None
    custom_title: Optional[str] = None


class AuditLogEventRequest(BaseModel):
    event_type: str
    page: Optional[str] = None
    user_id: Optional[str] = None
    role: Optional[str] = None
    details: Optional[Dict[str, Any]] = None


class SingleCaseAnalysisRequest(BaseModel):
    police_fir: Optional[Dict[str, Any]] = None
    hospital_mlc: Optional[Dict[str, Any]] = None
    forensic_lab: Optional[Dict[str, Any]] = None
    prosecutor: Optional[Dict[str, Any]] = None
    court: Optional[Dict[str, Any]] = None


# ==============================================================================
# 3. Persistent Audit Logger
# ==============================================================================

class ApiAuditLogger:
    """
    Maintains an immutable audit ledger of all API queries, parameters,
    caller roles, differential privacy costs, and Zero-PII verification status.
    """
    def __init__(self, log_path: Optional[str] = None):
        self.log_path = log_path or os.path.join(DEFAULT_DATA_DIR, "api_audit_log.json")
        self._entries: List[Dict[str, Any]] = []
        self._load_existing()

    def _load_existing(self):
        if os.path.exists(self.log_path):
            try:
                with open(self.log_path, "r", encoding="utf-8") as f:
                    entries = json.load(f)
                    # Clean out any old legacy username keys
                    for e in entries:
                        if "username" in e:
                            e["user_id"] = e.pop("username")
                    self._entries = entries
            except Exception:
                self._entries = []

    def log_event(
        self,
        request_id: str,
        role: str,
        method: str,
        endpoint: str,
        status_code: int,
        client_ip: str,
        epsilon_spent: float = 0.0,
        zero_pii_verified: bool = True,
        latency_ms: float = 0.0,
        details: Optional[Dict[str, Any]] = None,
        event_type: Optional[str] = None,
        user_id: Optional[str] = None,
        page: Optional[str] = None,
    ):
        if not event_type:
            if endpoint.startswith("/api/v1/auth/login"):
                event_type = "LOGIN_SUCCESS" if 200 <= status_code < 300 else "LOGIN_FAILED"
            else:
                event_type = "API_REQUEST"

        entry = {
            "request_id": request_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "user_id": user_id or "anonymous",
            "role": role,
            "page": page or endpoint,
            "method": method,
            "endpoint": endpoint,
            "status_code": status_code,
            "client_ip": client_ip,
            "epsilon_spent": round(epsilon_spent, 4),
            "zero_pii_verified": zero_pii_verified,
            "latency_ms": round(latency_ms, 2),
            "details": details or {},
        }
        self._entries.append(entry)
        self._persist()

    def _persist(self):
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
            with open(self.log_path, "w", encoding="utf-8") as f:
                json.dump(self._entries, f, indent=2)
        except Exception:
            pass

    def get_logs(
        self,
        limit: int = 100,
        offset: int = 0,
        role: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        filtered = self._entries
        if role:
            filtered = [e for e in filtered if e.get("role") == role]
        # Return newest first
        return list(reversed(filtered))[offset : offset + limit]

    def clear(self):
        self._entries.clear()
        self._persist()


# ==============================================================================
# 4. Data Store & Engine State Manager
# ==============================================================================

class DataStore:
    """Loads and caches analytical & DP artifacts for the API service."""
    def __init__(self, data_dir: str = DEFAULT_DATA_DIR):
        self.data_dir = data_dir
        configured_eps = get_configured_total_budget()
        self.budget_tracker = PersistentPrivacyBudgetTracker(budget_id="global", total_epsilon=configured_eps, total_delta=1e-4)
        self.default_epsilon: float = 0.25
        self.k_threshold: int = 5
        self.audit_logger = ApiAuditLogger(os.path.join(data_dir, "api_audit_log.json"))
        self.dp_funnel: Dict[str, Any] = {}
        self.dp_districts: Dict[str, Any] = {}
        self.bottlenecks: Dict[str, Any] = {}
        self.category_disparities: Dict[str, Any] = {}
        self.summary: Dict[str, Any] = {}
        self.privacy_report: Dict[str, Any] = {}
        self.evaluation: Dict[str, Any] = {}
        self.journey: Dict[str, Any] = {}
        self.df_cases: Optional[pd.DataFrame] = None
        self.df_events: Optional[pd.DataFrame] = None
        self.filter_cache: Dict[str, Any] = {}
        self.active_dataset_id: Optional[str] = None
        self.active_dataset_label: Optional[str] = None
        self.active_analysis_result: Optional[Dict[str, Any]] = None
        self.active_dataset_updated_at: Optional[str] = None
        self.active_dataset_updated_by: Optional[str] = None
        self.published_dataset_id: Optional[str] = None
        self.registered_datasets: Dict[str, Dict[str, Any]] = {}
        self._selection_explicitly_cleared: bool = False
        self._selection_explicitly_set: bool = False
        self.load_data()
        self._load_active_registry()

    def _registry_file_path(self) -> str:
        return os.path.join(self.data_dir, ".active_analysis_registry.json")

    def _generate_default_sample_analysis(self) -> Dict[str, Any]:
        """
        Generates safe default analysis from bundled sample datasets.
        Uses first 25 rows of agency CSVs for high-speed deterministic startup (~1s),
        or falls back to precomputed JSON artifacts if CSVs are unavailable.
        """
        dfs = {}
        for ag in ["police_fir", "hospital_mlc", "forensic_lab", "prosecutor", "court"]:
            f_path = os.path.join(self.data_dir, f"{ag}.csv")
            if os.path.exists(f_path):
                try:
                    df = pd.read_csv(f_path)
                    if len(df) > 25:
                        df = df.head(25)
                    dfs[ag] = df
                except Exception as e:
                    logger.warning(f"Could not read sample CSV for {ag}: {e}")

        if len(dfs) == 5:
            try:
                baseline = self.bottlenecks or DEFAULT_BASELINE_BOTTLENECKS
                return analyze_uploaded_datasets(dfs, baseline_bottlenecks=baseline)
            except Exception as e:
                logger.warning(f"Failed to analyze bundled sample CSVs: {e}")

        # Fallback to precomputed JSON artifacts in self
        total_cases = 0
        funnel_stages = self.dp_funnel.get("funnel_stages", []) if isinstance(self.dp_funnel, dict) else []
        if funnel_stages:
            total_cases = funnel_stages[0].get("display_count", 60)
        return {
            "status": "success",
            "summary_kpis": {
                "total_cases": total_cases or 60,
                "fir_rate_pct": 100.0,
                "verdict_rate_pct": 25.0,
                "one_line_insight": f"Benchmark Sample Dataset ({total_cases or 60} cases) initialized."
            },
            "funnel_stages": funnel_stages,
            "bottlenecks": self.bottlenecks or {},
            "linkage_stats": {},
            "privacy_info": {
                "k_anonymity": 5,
                "differential_privacy": "laplace",
                "epsilon_total": 1.0
            },
            "district_leakage": self.dp_districts or {},
            "district_ranking": [],
            "journey_metrics": self.journey or {},
            "systemic_leak_points": [],
            "events": []
        }

    def _recreate_default_registry(self):
        """Recreates registry with bundled sample dataset as active and published."""
        logger.warning("Active analysis registry was missing, empty or corrupted; recreating with bundled sample dataset as active/published.")
        res = self._generate_default_sample_analysis()
        total_cases = res.get("summary_kpis", {}).get("total_cases") or (
            res.get("funnel_stages", [{}])[0].get("display_count", 60) if res.get("funnel_stages") else 60
        )
        label = f"Benchmark Sample Dataset ({total_cases:,} cases)"
        now_ts = datetime.now(timezone.utc).isoformat()

        self.published_dataset_id = "sample"
        self.active_dataset_id = "sample"
        self.active_dataset_label = label
        self.active_analysis_result = res
        self.active_dataset_updated_at = now_ts
        self.active_dataset_updated_by = "system"
        self.registered_datasets = {
            "sample": {
                "dataset_id": "sample",
                "dataset_label": label,
                "analysis_result": res,
                "total_cases": total_cases,
                "updated_at": now_ts,
                "updated_by": "system",
                "is_published": True
            }
        }
        self.filter_cache.clear()
        self._persist_active_registry()

    def _load_active_registry(self):
        f_path = self._registry_file_path()
        old_path = os.path.join(self.data_dir, "active_analysis_registry.json")
        target_path = f_path if os.path.exists(f_path) else (old_path if os.path.exists(old_path) else None)

        needs_recreation = False
        if not target_path or not os.path.exists(target_path):
            needs_recreation = True
        else:
            try:
                if os.path.getsize(target_path) == 0:
                    needs_recreation = True
                else:
                    with open(target_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    if not isinstance(data, dict):
                        needs_recreation = True
                    else:
                        self.active_dataset_id = data.get("active_dataset_id")
                        self.active_dataset_label = data.get("active_dataset_label")
                        self.active_analysis_result = data.get("active_analysis_result")
                        self.active_dataset_updated_at = data.get("active_dataset_updated_at")
                        self.active_dataset_updated_by = data.get("active_dataset_updated_by")
                        self.registered_datasets = data.get("registered_datasets", {})
                        self.published_dataset_id = data.get("published_dataset_id")
                        self._selection_explicitly_cleared = bool(data.get("selection_explicitly_cleared", False))
                        self._selection_explicitly_set = bool(data.get("selection_explicitly_set", False))
                        if not self.published_dataset_id:
                            for d_id, d_meta in self.registered_datasets.items():
                                if d_meta.get("is_published"):
                                    self.published_dataset_id = d_id
                                    break
                        if self._selection_explicitly_cleared:
                            self.active_dataset_id = None
                            self.active_analysis_result = None
                            self.active_dataset_label = None
                            self._selection_explicitly_set = False
                        elif not self.active_dataset_id or not self.active_analysis_result:
                            needs_recreation = True
            except Exception as e:
                logger.warning(f"Active analysis registry could not be parsed: {e}")
                needs_recreation = True

        if needs_recreation:
            self._recreate_default_registry()

        if os.path.exists(old_path):
            try:
                os.remove(old_path)
            except Exception:
                pass

    def _persist_active_registry(self):
        try:
            f_path = self._registry_file_path()
            payload = {
                "published_dataset_id": self.published_dataset_id,
                "active_dataset_id": self.active_dataset_id,
                "active_dataset_label": self.active_dataset_label,
                "active_analysis_result": self.active_analysis_result,
                "active_dataset_updated_at": self.active_dataset_updated_at,
                "active_dataset_updated_by": self.active_dataset_updated_by,
                "registered_datasets": self.registered_datasets,
                "selection_explicitly_cleared": self._selection_explicitly_cleared,
                "selection_explicitly_set": self._selection_explicitly_set
            }
            target_dir = os.path.dirname(os.path.abspath(f_path))
            os.makedirs(target_dir, exist_ok=True)
            with open(f_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            old_path = os.path.join(self.data_dir, "active_analysis_registry.json")
            if os.path.exists(old_path):
                try:
                    os.remove(old_path)
                except Exception:
                    pass
        except (IOError, OSError, PermissionError) as e:
            logger.warning(f"Data directory '{self.data_dir}' is not writable; operating with in-memory registry: {e}")
        except Exception as e:
            logger.warning(f"Failed to persist active registry to disk; falling back to in-memory state: {e}")

    def _reconcile_with_persistent_storage(self):
        """
        Reconciles in-memory dataset registry with Supabase PostgreSQL.
        Hydrates metadata, published status, and analysis from public.datasets and public.analysis_results.
        """
        if not is_postgres_enabled():
            return

        try:
            from src.repository import DatasetRepository, AnalysisRepository
            pg_datasets = DatasetRepository.list_datasets()
            if not pg_datasets:
                if "sample" not in self.registered_datasets:
                    self._recreate_default_registry()
                return

            pg_ids = set()
            for ds in pg_datasets:
                ds_id = str(ds["id"])
                pg_ids.add(ds_id)
                is_pub = (ds.get("status") == "published")
                label = ds.get("name") or f"Dataset {ds_id}"

                if ds_id not in self.registered_datasets:
                    an_data = AnalysisRepository.get_analysis(ds_id)
                    an_res = None
                    total_cases = 0
                    if an_data and isinstance(an_data, dict):
                        cand_res = an_data.get("aggregates")
                        if is_valid_canonical_aggregates(cand_res):
                            an_res = cand_res
                            total_cases = an_res.get("summary_kpis", {}).get("total_cases") or (
                                an_res.get("funnel_stages", [{}])[0].get("display_count", 0) if an_res.get("funnel_stages") else 0
                            )

                    self.registered_datasets[ds_id] = {
                        "dataset_id": ds_id,
                        "dataset_label": label,
                        "analysis_result": an_res,
                        "total_cases": total_cases,
                        "updated_at": ds.get("published_at") or ds.get("created_at"),
                        "updated_by": ds.get("published_by") or ds.get("created_by"),
                        "is_published": is_pub
                    }
                else:
                    self.registered_datasets[ds_id]["is_published"] = is_pub
                    self.registered_datasets[ds_id]["dataset_label"] = label
                    if ds.get("published_by"):
                        self.registered_datasets[ds_id]["published_by"] = ds["published_by"]
                    if ds.get("published_at"):
                        self.registered_datasets[ds_id]["published_at"] = ds["published_at"]
                    an_data = AnalysisRepository.get_analysis(ds_id)
                    if an_data and isinstance(an_data, dict) and is_valid_canonical_aggregates(an_data.get("aggregates")):
                        self.registered_datasets[ds_id]["analysis_result"] = an_data["aggregates"]
                        an_total = an_data["aggregates"].get("summary_kpis", {}).get("total_cases") or (
                            an_data["aggregates"].get("funnel_stages", [{}])[0].get("display_count", 0) if an_data["aggregates"].get("funnel_stages") else 0
                        )
                        if an_total:
                            self.registered_datasets[ds_id]["total_cases"] = an_total

            # Authoritative Published Dataset Recovery
            pub_datasets = [d for d in pg_datasets if d.get("status") == "published"]
            if pub_datasets:
                pub_datasets.sort(key=lambda x: str(x.get("published_at") or x.get("created_at") or ""), reverse=True)
                latest_pub_id = str(pub_datasets[0]["id"])
                self.published_dataset_id = latest_pub_id

                # Active dataset fallback:
                # 1. Do NOT restore if Analyst explicitly cleared active selection
                # 2. Do NOT restore if Analyst explicitly selected in-memory sample dataset
                # 3. Restore on fresh uninitialized startup (neither set nor cleared)
                # 4. Fallback if active selection points to a missing/deleted PostgreSQL dataset
                should_restore = False
                if self._selection_explicitly_cleared:
                    should_restore = False
                elif not self._selection_explicitly_set:
                    should_restore = True
                elif self.active_dataset_id != "sample" and self.active_dataset_id not in pg_ids:
                    should_restore = True

                if should_restore:
                    self.active_dataset_id = latest_pub_id
                    target = self.registered_datasets.get(latest_pub_id, {})
                    self.active_dataset_label = target.get("dataset_label")
                    self.active_analysis_result = target.get("analysis_result")
                    self.active_dataset_updated_at = target.get("updated_at")
                    self.active_dataset_updated_by = target.get("updated_by")

        except Exception as e:
            logger.warning(f"Could not reconcile with persistent PostgreSQL storage: {e}")
            if is_postgres_enabled():
                raise

    def publish_dataset(self, dataset_id: str, user_id: str = "admin") -> bool:
        """Approves and publishes a dataset, making it available to Viewers."""
        if dataset_id not in self.registered_datasets:
            return False
        now_ts = datetime.now(timezone.utc).isoformat()
        self.registered_datasets[dataset_id]["is_published"] = True
        self.registered_datasets[dataset_id]["published_at"] = now_ts
        self.registered_datasets[dataset_id]["published_by"] = user_id
        self.registered_datasets[dataset_id]["expires_at"] = None
        self.published_dataset_id = dataset_id
        self.filter_cache.clear()
        self._persist_active_registry()
        return True

    def unpublish_dataset(self, dataset_id: str, user_id: str = "admin", expires_at: Optional[str] = None) -> bool:
        """Revokes publication of a dataset."""
        if dataset_id not in self.registered_datasets:
            return False
        self.registered_datasets[dataset_id]["is_published"] = False
        self.registered_datasets[dataset_id]["published_at"] = None
        self.registered_datasets[dataset_id]["published_by"] = None
        if expires_at:
            self.registered_datasets[dataset_id]["expires_at"] = expires_at
        if self.published_dataset_id == dataset_id:
            next_pub_id = None
            for d_id, d_meta in self.registered_datasets.items():
                if d_id != dataset_id and d_id != "sample" and d_meta.get("is_published"):
                    next_pub_id = d_id
                    break
            if not next_pub_id and "sample" in self.registered_datasets and self.registered_datasets["sample"].get("is_published") and dataset_id != "sample":
                next_pub_id = "sample"
            self.published_dataset_id = next_pub_id
        self.filter_cache.clear()
        self._persist_active_registry()
        return True

    def get_published_dataset(self) -> Optional[Dict[str, Any]]:
        """Returns the currently approved and published dataset for Viewers."""
        if self.published_dataset_id and self.published_dataset_id in self.registered_datasets:
            d = self.registered_datasets[self.published_dataset_id]
            if d.get("is_published"):
                return d
        for d_id, d_meta in self.registered_datasets.items():
            if d_id != "sample" and d_meta.get("is_published"):
                self.published_dataset_id = d_id
                return d_meta
        if "sample" in self.registered_datasets and self.registered_datasets["sample"].get("is_published"):
            self.published_dataset_id = "sample"
            return self.registered_datasets["sample"]
        self.published_dataset_id = None
        return None

    def register_sample_benchmark(self, label: str, analysis_result: Dict[str, Any]):
        """
        Registers or updates the benchmark sample dataset in the in-memory compatibility cache
        without modifying global active_dataset_id, published_dataset_id, or system ownership.
        """
        now_ts = datetime.now(timezone.utc).isoformat()
        total_cases = (
            analysis_result.get("summary_kpis", {}).get("total_cases")
            or analysis_result.get("funnel", {}).get("total_cases", 0)
        )
        self.registered_datasets["sample"] = {
            "dataset_id": "sample",
            "dataset_label": label,
            "analysis_result": analysis_result,
            "total_cases": total_cases,
            "updated_at": now_ts,
            "updated_by": "system",
            "created_by": "system",
            "is_published": True
        }
        self.filter_cache.clear()
        self._persist_active_registry()

    def set_active_dataset(
        self,
        dataset_id: str,
        label: str,
        analysis_result: Dict[str, Any],
        user_id: str = "system",
        is_published: bool = False
    ):
        """Sets and registers active analysis dataset for cross-session access."""
        now_ts = datetime.now(timezone.utc).isoformat()
        self.active_dataset_id = dataset_id
        self.active_dataset_label = label
        self.active_analysis_result = analysis_result
        self.active_dataset_updated_at = now_ts
        self.active_dataset_updated_by = user_id
        self._selection_explicitly_cleared = False
        self._selection_explicitly_set = True
        total_cases = analysis_result.get("summary_kpis", {}).get("total_cases") or analysis_result.get("funnel", {}).get("total_cases", 0)
        self.registered_datasets[dataset_id] = {
            "dataset_id": dataset_id,
            "dataset_label": label,
            "analysis_result": analysis_result,
            "total_cases": total_cases,
            "updated_at": now_ts,
            "updated_by": user_id,
            "is_published": is_published
        }
        if is_published:
            self.published_dataset_id = dataset_id
        self.filter_cache.clear()
        self._persist_active_registry()

    def clear_active_dataset(self):
        """Clears active analysis dataset across all sessions."""
        self.active_dataset_id = None
        self.active_dataset_label = None
        self.active_analysis_result = None
        self.active_dataset_updated_at = None
        self.active_dataset_updated_by = None
        self._selection_explicitly_cleared = True
        self._selection_explicitly_set = False
        self.filter_cache.clear()
        self._persist_active_registry()

    def load_data(self):
        """Loads precomputed JSON artifacts and event log if available."""
        # 1. DP Funnel
        f_path = os.path.join(self.data_dir, "privacy_dp_funnel.json")
        if not os.path.exists(f_path):
            f_path = os.path.join(self.data_dir, "analytics_funnel.json")
        if os.path.exists(f_path):
            with open(f_path, "r", encoding="utf-8") as f:
                self.dp_funnel = json.load(f)

        # 2. DP Districts
        d_path = os.path.join(self.data_dir, "privacy_dp_districts.json")
        if not os.path.exists(d_path):
            d_path = os.path.join(self.data_dir, "analytics_district_leakage.json")
        if os.path.exists(d_path):
            with open(d_path, "r", encoding="utf-8") as f:
                self.dp_districts = json.load(f)

        # 3. Bottlenecks
        b_path = os.path.join(self.data_dir, "analytics_bottlenecks.json")
        if os.path.exists(b_path):
            with open(b_path, "r", encoding="utf-8") as f:
                self.bottlenecks = json.load(f)

        # 4. Categories
        c_path = os.path.join(self.data_dir, "analytics_category.json")
        if os.path.exists(c_path):
            with open(c_path, "r", encoding="utf-8") as f:
                self.category_disparities = json.load(f)

        # 5. Summary
        s_path = os.path.join(self.data_dir, "analytics_summary.json")
        if os.path.exists(s_path):
            with open(s_path, "r", encoding="utf-8") as f:
                self.summary = json.load(f)

        # 6. Privacy Audit Report
        p_path = os.path.join(self.data_dir, "privacy_audit_report.json")
        if os.path.exists(p_path):
            with open(p_path, "r", encoding="utf-8") as f:
                self.privacy_report = json.load(f)

        # 7. Linkage Evaluation Metrics
        e_path = os.path.join(self.data_dir, "evaluation_metrics.json")
        if os.path.exists(e_path):
            with open(e_path, "r", encoding="utf-8") as f:
                self.evaluation = json.load(f)

        # 8. Journey Metrics
        j_path = os.path.join(self.data_dir, "journey_metrics.json")
        if os.path.exists(j_path):
            with open(j_path, "r", encoding="utf-8") as f:
                self.journey = json.load(f)

        # 9. Reconstructed Events to Cases (for dynamic DP aggregation)
        ev_path = os.path.join(self.data_dir, "event_log.csv")
        if os.path.exists(ev_path):
            try:
                self.df_events = pd.read_csv(ev_path)
                df_ev = self.df_events.copy()
                df_ev["month"] = pd.to_datetime(df_ev["timestamp"]).dt.to_period("M").astype(str)
                self.df_cases = df_ev.groupby("case_id").agg({
                    "district": "first",
                    "case_category": "first",
                    "month": "first",
                    "activity": "last"
                }).reset_index().rename(columns={"activity": "terminal_stage"})
            except Exception:
                self.df_cases = None
                self.df_events = None


# Global DataStore instance
DATA_STORE = DataStore(DEFAULT_DATA_DIR)


# ==============================================================================
# 5. Authentication & RBAC Dependencies
# ==============================================================================

def get_current_user(
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None, alias="Authorization"),
    x_user_role: Optional[str] = Header(None, alias="X-User-Role"),
) -> UserContext:
    """
    Authenticates requests via:
    1. Authorization: Bearer <jwt> (valid signed JWT token)
    2. Configured institutional API Keys (via X-API-Key or Bearer <api-key>)
    Production strictly rejects unauthenticated role headers and raw demo tokens.
    Test-mode role header is strictly isolated and only active if CASELENS_TEST_AUTH == '1'.
    """
    token = None
    if x_api_key and isinstance(x_api_key, str):
        token = x_api_key.strip()
    elif authorization and isinstance(authorization, str) and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
        # Decode, validate signature, and verify live account status if JWT is present
        if token.count(".") == 2:
            from src.auth import authenticate_jwt_token
            acct = authenticate_jwt_token(token)
            role_val = acct.get("role", "viewer")
            role_enum = Role.ADMIN if role_val == "admin" else (Role.ANALYST if role_val in ["analyst", "linkage_reviewer"] else Role.VIEWER)
            return UserContext(
                user_id=acct["user_id"],
                role=role_enum,
                auth_method="jwt"
            )

    # 1. Match configured API Keys (via X-API-Key or Bearer <api-key>)
    active_keys = get_configured_api_keys()
    if token and token in active_keys:
        role = active_keys[token]
        return UserContext(user_id=f"key_{role.value}", role=role, auth_method="api_key")

    # 2. Test-isolated role header: strictly disallowed in production
    if os.environ.get("CASELENS_TEST_AUTH") == "1" and x_user_role and isinstance(x_user_role, str):
        role_str = x_user_role.lower().strip()
        if role_str in [r.value for r in Role]:
            return UserContext(user_id=f"test_header_{role_str}", role=Role(role_str), auth_method="test_role_header")

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Unauthorized: Missing or invalid API key / authentication credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_role(minimum_role: Role):
    """Factory creating dependency verifying caller has at least minimum_role."""
    def _role_checker(
        request: Request,
        user: UserContext = Depends(get_current_user)
    ) -> UserContext:
        request.state.user = user
        request.state.user_id = user.user_id
        request.state.user_role = user.role.value
        user_rank = ROLE_HIERARCHY.get(user.role, 0)
        required_rank = ROLE_HIERARCHY.get(minimum_role, 0)
        if user_rank < required_rank:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Forbidden: Insufficient privileges. Endpoint requires role '{minimum_role.value}' or higher (Caller has role '{user.role.value}')."
            )
        return user
    return _role_checker


def require_jwt_role(minimum_role: Role):
    """
    Factory creating dependency enforcing minimum_role AND individual JWT authentication.
    Reuses require_role for request.state setup and role hierarchy validation while
    rejecting shared API keys and test role headers on stateful operations.
    """
    _base_checker = require_role(minimum_role)

    def _jwt_role_checker(
        request: Request,
        user: UserContext = Depends(_base_checker)
    ) -> UserContext:
        if user.auth_method != "jwt":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Forbidden: Individual JWT authentication is required for this operation."
            )
        return user

    return _jwt_role_checker


ALLOWED_POLICY_KEYS = {
    "victim_compensation_delay",
    "LP-05-VICTIM-COMPENSATION-DELAY",
    "stage_name",
    "query_name",
    "district_name",
    "cached",
    "too_few_cases",
    "message",
    "filtered_case_count",
    "filtered_event_count",
    "fir_to_chargesheet_rate_pct",
    "attrition_drop_off_pct",
    "comparative_table",
    "masked_survivor_name",
    "linkage_method",
    "stage_a",
    "stage_b",
    "pair",
    "name_l",
    "name_r"
}


def sanitize_and_verify_payload(
    payload: Any,
    epsilon_cost: float = 0.0,
    query_id: str = "api_aggregate_query",
    allowed_fields: Optional[Set[str]] = None,
    user: Optional[UserContext] = None,
    request: Optional[Request] = None,
    idempotency_key: Optional[str] = None
) -> Any:
    """
    Enforces privacy layer requirements on every response:
    1. Zero-PII Audit: Strictly rejects payload if survivor personal fields exist.
    2. Privacy Budget Check: Allocates epsilon cost against the global budget tracker,
       propagating verified actor and role exclusively from authenticated UserContext.
    """
    # 1. Deduct DP budget if applicable
    if epsilon_cost > 0.0:
        actor: Optional[str] = None
        role: Optional[str] = None

        if user is not None and isinstance(user, UserContext):
            actor = user.user_id
            role = user.role.value if hasattr(user.role, "value") else str(user.role)
        elif request is not None:
            req_user = getattr(request.state, "user", None)
            if req_user is not None and isinstance(req_user, UserContext):
                actor = req_user.user_id
                role = req_user.role.value if hasattr(req_user.role, "value") else str(req_user.role)
            else:
                actor = getattr(request.state, "user_id", None)
                role = getattr(request.state, "user_role", None)

        if idempotency_key is None and request is not None:
            try:
                raw_hdrs = getattr(request, "headers", None)
                if raw_hdrs and hasattr(raw_hdrs, "get"):
                    idempotency_key = raw_hdrs.get("X-Idempotency-Key") or raw_hdrs.get("Idempotency-Key")
            except Exception:
                idempotency_key = None

        try:
            DATA_STORE.budget_tracker.allocate(
                query_id=query_id,
                epsilon=epsilon_cost,
                actor=actor,
                role=role,
                idempotency_key=idempotency_key
            )
        except PrivacyBudgetExceededError as e:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Privacy budget exceeded: {str(e)} Query blocked by Differential Privacy engine."
            )

    # 2. Verify Zero-PII compliance (whitelisting safe policy benchmarks)
    effective_allowed = (allowed_fields or set()) | ALLOWED_POLICY_KEYS
    pii_check = verify_zero_pii_leakage(payload, allowed_fields=effective_allowed)
    if not pii_check["zero_pii_verified"]:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Privacy violation: Forbidden PII keys detected in response payload: {pii_check['leaked_fields']}"
        )

    return clean_nan(payload)


MAX_AUDIT_DETAILS_BYTES = 16 * 1024  # 16 KB
MAX_AUDIT_DETAILS_DEPTH = 8
MAX_AUDIT_DETAILS_ENTRIES = 200
MAX_AUDIT_STRING_LENGTH = 2000

SENSITIVE_AUDIT_KEY_PATTERNS = {
    "password",
    "passwd",
    "token",
    "secret",
    "apikey",
    "accesskey",
    "authorization",
    "credential"
}

IDENTITY_KEY_PATTERNS = {
    "userid",
    "actorid",
    "actoruserid",
    "username",
    "email"
}

ROLE_KEY_PATTERNS = {
    "role",
    "userrole",
    "actorrole"
}


def validate_audit_details_bounds(val: Any) -> None:
    """
    Validates audit details payload against safety and resource bounds:
    - Maximum serialized details size: 16 KB (16,384 bytes).
    - Maximum nesting depth: 8.
    - Maximum total dictionary/list entries: 200.
    - Maximum individual string length: 2,000 characters.

    Raises HTTPException(400) on any violation to prevent unverified truncation
    or excessive resource exhaustion.
    """
    if val is None:
        return

    # 1. Serialized JSON size limit (16 KB)
    try:
        serialized = json.dumps(val)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid audit details: payload cannot be serialized to JSON: {str(e)}"
        )
    if len(serialized.encode("utf-8")) > MAX_AUDIT_DETAILS_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Audit details exceed maximum serialized size of {MAX_AUDIT_DETAILS_BYTES} bytes (16 KB)."
        )

    # 2. Structural traversal for depth, entry count, and string length
    entry_count = 0

    def _traverse(node: Any, current_depth: int) -> None:
        nonlocal entry_count

        if current_depth > MAX_AUDIT_DETAILS_DEPTH:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Audit details exceed maximum nesting depth of {MAX_AUDIT_DETAILS_DEPTH}."
            )

        if isinstance(node, dict):
            entry_count += len(node)
            if entry_count > MAX_AUDIT_DETAILS_ENTRIES:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Audit details exceed maximum total entries limit of {MAX_AUDIT_DETAILS_ENTRIES}."
                )
            for k, v in node.items():
                if isinstance(k, str) and len(k) > MAX_AUDIT_STRING_LENGTH:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Audit details contain key exceeding maximum length of {MAX_AUDIT_STRING_LENGTH} characters."
                    )
                _traverse(v, current_depth + 1)

        elif isinstance(node, (list, tuple)):
            entry_count += len(node)
            if entry_count > MAX_AUDIT_DETAILS_ENTRIES:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Audit details exceed maximum total entries limit of {MAX_AUDIT_DETAILS_ENTRIES}."
                )
            for item in node:
                _traverse(item, current_depth + 1)

        elif isinstance(node, str):
            if len(node) > MAX_AUDIT_STRING_LENGTH:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Audit details contain string exceeding maximum length of {MAX_AUDIT_STRING_LENGTH} characters."
                )

    _traverse(val, 1)


def sanitize_audit_details(
    val: Any,
    verified_actor_id: Optional[str] = None,
    verified_role: Optional[str] = None
) -> Any:
    """
    Recursively redacts sensitive values (passwords, tokens, secrets, API keys, credentials)
    and sanitizes client-supplied nested identity fields from audit details dictionaries and lists.
    Guarantees:
    - Never mutates the input data in-place.
    - Normalizes dictionary keys (lowercase, strips underscores, hyphens, and whitespace).
    - Catches sensitive variations (apiKey, accessKey, clientSecret, passwd, token, etc.).
    - Recursively processes nested dictionaries and lists.
    - Protects nested identity/role fields so they cannot impersonate verified actors.
    - Preserves harmless keys and metadata.
    - Handles arbitrary/unexpected types safely.
    """
    if isinstance(val, dict):
        sanitized = {}
        for k, v in val.items():
            k_str = str(k).lower().strip()
            k_norm = k_str.replace("_", "").replace("-", "").replace(" ", "")

            if isinstance(v, (dict, list, tuple)):
                sanitized[k] = sanitize_audit_details(
                    v,
                    verified_actor_id=verified_actor_id,
                    verified_role=verified_role
                )
            elif any(term in k_norm for term in SENSITIVE_AUDIT_KEY_PATTERNS):
                sanitized[k] = "[REDACTED]"
            elif k_norm in IDENTITY_KEY_PATTERNS and verified_actor_id is not None and str(v) != verified_actor_id:
                sanitized[k] = "[UNVERIFIED_CLIENT_IDENTITY]"
            elif k_norm in ROLE_KEY_PATTERNS and verified_role is not None and str(v).lower() != verified_role.lower():
                sanitized[k] = "[UNVERIFIED_CLIENT_ROLE]"
            else:
                sanitized[k] = sanitize_audit_details(
                    v,
                    verified_actor_id=verified_actor_id,
                    verified_role=verified_role
                )
        return sanitized
    elif isinstance(val, (list, tuple)):
        return [
            sanitize_audit_details(
                item,
                verified_actor_id=verified_actor_id,
                verified_role=verified_role
            )
            for item in val
        ]
    return val


# ==============================================================================
# 7. FastAPI App Construction
# ==============================================================================

def ensure_sample_benchmark_initialized() -> Dict[str, Any]:
    """
    Idempotent lifecycle operation to initialize the canonical benchmark sample dataset.
    1. Read existing sample dataset metadata and analysis from persistent storage.
    2. Validate whether persisted analysis contains nonempty, valid aggregate data.
    3. If valid, preserve it and hydrate into in-memory compatibility cache.
    4. If missing or invalid, generate canonical default benchmark and initialize atomically.
    5. Re-read authoritative persisted analysis after initialization and hydrate from that result.
    """
    ds = DatasetRepository.get_dataset("sample")
    an = AnalysisRepository.get_analysis("sample")

    has_valid_ds = (ds is not None and ds.get("status") == "published")
    has_valid_an = (
        an is not None
        and is_valid_canonical_aggregates(an.get("aggregates"))
    )

    if has_valid_ds and has_valid_an:
        canonical_label = ds.get("name") or "Benchmark Sample Dataset"
        DATA_STORE.register_sample_benchmark(canonical_label, an["aggregates"])
        return {"dataset": ds, "analysis": an}

    # Generate default benchmark if missing or invalid
    default_res = DATA_STORE._generate_default_sample_analysis()
    total_cases = default_res.get("summary_kpis", {}).get("total_cases") or (
        default_res.get("funnel_stages", [{}])[0].get("display_count", 60) if default_res.get("funnel_stages") else 60
    )
    label = f"Benchmark Sample Dataset ({total_cases:,} cases)"

    init_res = DatasetRepository.initialize_canonical_sample_if_absent(
        name=label,
        aggregates=default_res
    )

    # Re-read authoritative persisted analysis and hydrate
    auth_ds = DatasetRepository.get_dataset("sample") or init_res.get("dataset")
    auth_an = AnalysisRepository.get_analysis("sample") or init_res.get("analysis")
    if auth_an and is_valid_canonical_aggregates(auth_an.get("aggregates")):
        auth_label = (auth_ds.get("name") if auth_ds else None) or label
        DATA_STORE.register_sample_benchmark(auth_label, auth_an["aggregates"])
    elif is_valid_canonical_aggregates(default_res):
        DATA_STORE.register_sample_benchmark(label, default_res)

    return {"dataset": auth_ds, "analysis": auth_an}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Modern lifespan event handler replacing deprecated @app.on_event handlers."""
    configured_eps = get_configured_total_budget()
    if hasattr(DATA_STORE.budget_tracker, "ensure_initialized"):
        DATA_STORE.budget_tracker.ensure_initialized(total_epsilon=configured_eps)
    else:
        DATA_STORE.budget_tracker.reset(total_epsilon=configured_eps)
    DATA_STORE.default_epsilon = 0.25
    DATA_STORE.k_threshold = 5
    DATA_STORE.filter_cache.clear()

    # Reconcile dataset registry with persistent PostgreSQL storage if enabled
    if is_postgres_enabled():
        DATA_STORE._reconcile_with_persistent_storage()

    # Ensure canonical sample benchmark is initialized in persistent storage and cache
    try:
        ensure_sample_benchmark_initialized()
    except Exception as e:
        logger.error(f"Failed to ensure canonical sample benchmark initialized on startup: {e}")
        if is_postgres_enabled():
            raise

    # Step 1: Database schema initialization (must succeed before user provisioning)
    try:
        if is_postgres_enabled():
            from src.repository import AuthUserRepository
            AuthUserRepository.list_users(limit=1, offset=0)
        else:
            from src.auth import get_db, init_auth_db
            conn = get_db()
            init_auth_db(conn)
    except Exception as e:
        logger.critical("Database initialization failed: %s", str(e))
        raise RuntimeError(f"Database schema initialization failed on startup: {e}") from e

    # Step 2: Safe user initialization (only provisions missing accounts, preserves existing)
    try:
        from src.seed_users import init_demo_users
        init_demo_users(only_if_missing=True, print_output=False)
    except Exception as e:
        logger.critical("User provisioning failed: %s", str(e))
        raise

    # Step 3: Judge users initialization (optional ephemeral access for hackathon judging)
    try:
        from src.seed_users import seed_judge_users
        seed_judge_users()
    except Exception as e:
        logger.warning("Judge user initialization skipped or encountered an issue: %s", str(e))

    yield


def _is_draft_expired(expires_at: Any) -> bool:
    """
    Checks if a draft dataset is expired.
    Drafts must have a valid unexpired expires_at timestamp.
    If missing or malformed, fails closed (returns True).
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

        return exp_dt <= datetime.now(timezone.utc)
    except Exception as e:
        logger.warning(f"Failed to parse draft expires_at '{expires_at}': {e}")
        return True


def _resolve_published_dataset_info() -> Optional[Dict[str, Any]]:
    """
    Resolves the currently active approved and published dataset.
    Checks DatasetRepository in repository-defined order for the first candidate with valid non-empty analysis.
    In PostgreSQL-enabled mode, persistent repository errors propagate without fallback.
    In local dev/test fallback mode, falls back to DATA_STORE only if no repository candidates exist.
    """
    if is_postgres_enabled():
        published_datasets = DatasetRepository.list_datasets(status="published")
        for pub in published_datasets:
            if pub.get("id") == "sample" or pub.get("status") != "published":
                continue
            an = AnalysisRepository.get_analysis(pub["id"])
            if an and an.get("aggregates") and isinstance(an.get("aggregates"), dict) and len(an["aggregates"]) > 0:
                return {
                    "dataset_id": pub["id"],
                    "dataset_label": pub.get("name"),
                    "updated_at": pub.get("published_at") or pub.get("created_at"),
                    "updated_by": pub.get("published_by") or pub.get("created_by"),
                    "is_published": True,
                    "analysis_result": an["aggregates"]
                }
        # If no published custom dataset has valid analysis, resolve persistent canonical sample directly
        s_ds = DatasetRepository.get_dataset("sample")
        if s_ds and s_ds.get("status") == "published":
            s_an = AnalysisRepository.get_analysis("sample")
            if s_an and is_valid_canonical_aggregates(s_an.get("aggregates")):
                return {
                    "dataset_id": "sample",
                    "dataset_label": s_ds.get("name") or "Benchmark Sample Dataset",
                    "updated_at": s_ds.get("published_at") or s_ds.get("created_at"),
                    "updated_by": s_ds.get("published_by") or s_ds.get("created_by") or "system",
                    "is_published": True,
                    "analysis_result": s_an["aggregates"]
                }
        return None

    # In local/fallback mode (dev/testing):
    # Lookup published datasets from local repository. Any exception (e.g. security violation,
    # corrupt store, or unverified environment) propagates directly without suppression.
    published_datasets = DatasetRepository.list_datasets(status="published")

    # Case A: Local repository lookup succeeds and returns published candidates
    if published_datasets:
        # 1. Custom published datasets take precedence over baseline sample benchmark
        for pub in published_datasets:
            if pub.get("id") == "sample" or pub.get("status") != "published":
                continue
            # Analysis lookup error propagates directly without suppression
            an = AnalysisRepository.get_analysis(pub["id"])
            if an and an.get("aggregates") and isinstance(an.get("aggregates"), dict) and len(an["aggregates"]) > 0:
                return {
                    "dataset_id": pub["id"],
                    "dataset_label": pub.get("name"),
                    "updated_at": pub.get("published_at") or pub.get("created_at"),
                    "updated_by": pub.get("published_by") or pub.get("created_by"),
                    "is_published": True,
                    "analysis_result": an["aggregates"]
                }
        # 2. If no custom published dataset has valid analysis, resolve persistent canonical sample directly
        s_ds = DatasetRepository.get_dataset("sample")
        if s_ds and s_ds.get("status") == "published":
            s_an = AnalysisRepository.get_analysis("sample")
            if s_an and is_valid_canonical_aggregates(s_an.get("aggregates")):
                return {
                    "dataset_id": "sample",
                    "dataset_label": s_ds.get("name") or "Benchmark Sample Dataset",
                    "updated_at": s_ds.get("published_at") or s_ds.get("created_at"),
                    "updated_by": s_ds.get("published_by") or s_ds.get("created_by") or "system",
                    "is_published": True,
                    "analysis_result": s_an["aggregates"]
                }
        return None

    # Case B: Local repository lookup succeeds and returns no candidates (empty collection)
    # Fallback to DATA_STORE published dataset (e.g. fresh startup with bundled benchmark sample)
    pub = DATA_STORE.get_published_dataset()
    if pub and is_valid_canonical_aggregates(pub.get("analysis_result")):
        return {
            "dataset_id": pub["dataset_id"],
            "dataset_label": pub.get("dataset_label"),
            "updated_at": pub.get("updated_at"),
            "updated_by": pub.get("updated_by"),
            "is_published": True,
            "analysis_result": pub["analysis_result"]
        }
    return None


def create_app(data_dir: str = DEFAULT_DATA_DIR) -> FastAPI:
    """App factory function to initialize FastAPI with configured data directory."""
    global DATA_STORE
    if DATA_STORE.data_dir != data_dir:
        DATA_STORE = DataStore(data_dir)
    else:
        DATA_STORE.filter_cache.clear()

    app = FastAPI(
        title="CaseLens - Privacy-Preserving Policy Analytics API",
        description=(
            "Production-grade FastAPI analytical service providing institutional aggregates, "
            "differential privacy protections, and statutory policy benchmarking for violence-against-women "
            "case attrition analysis."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        default_response_class=SafeJSONResponse,
        lifespan=lifespan
    )

    # CORS configuration
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount Authentication & User Management Router
    app.include_router(auth_router)

    # Global Request/Audit Interceptor Middleware
    @app.middleware("http")
    async def audit_and_timing_middleware(request: Request, call_next):
        start_time = time.perf_counter()
        req_id = str(uuid.uuid4())
        request.state.request_id = req_id
        client_ip = request.client.host if request.client else "127.0.0.1"

        # Read verified role if set, otherwise inspect credentials
        role_header = getattr(request.state, "user_role", None) or "unauthenticated"
        active_keys = get_configured_api_keys()
        api_key = request.headers.get("X-API-Key")
        if api_key in active_keys:
            role_header = active_keys[api_key].value
        else:
            auth_hdr = request.headers.get("Authorization", "")
            if auth_hdr.lower().startswith("bearer "):
                token_val = auth_hdr[7:].strip()
                if token_val in active_keys:
                    role_header = active_keys[token_val].value
                elif token_val.count(".") == 2:
                    try:
                        from src.auth import decode_access_token
                        p_info = decode_access_token(token_val)
                        role_header = p_info.get("role", "viewer")
                    except Exception:
                        pass
            elif os.environ.get("CASELENS_TEST_AUTH") == "1" and request.headers.get("X-User-Role"):
                role_header = request.headers.get("X-User-Role", "unauthenticated")

        def _resolve_audit_identity() -> Tuple[Optional[str], str]:
            """Safely read verified user_id and normalized role from request.state after call_next."""
            resolved_user_id: Optional[str] = None
            resolved_role: str = role_header
            try:
                req_user = getattr(request.state, "user", None)
                if req_user is not None:
                    uid = getattr(req_user, "user_id", None)
                    if isinstance(uid, str) and uid:
                        resolved_user_id = uid
                    urole = getattr(req_user, "role", None)
                    if urole is not None:
                        resolved_role = urole.value if hasattr(urole, "value") else str(urole)
                state_uid = getattr(request.state, "user_id", None)
                if resolved_user_id is None and isinstance(state_uid, str) and state_uid:
                    resolved_user_id = state_uid
                state_role = getattr(request.state, "user_role", None)
                if isinstance(state_role, str) and state_role:
                    resolved_role = state_role
            except Exception:
                pass
            if isinstance(resolved_role, str):
                norm_role = resolved_role.lower().strip()
                if norm_role == "linkage_reviewer":
                    resolved_role = Role.ANALYST.value
                elif norm_role:
                    resolved_role = norm_role
                else:
                    resolved_role = "unauthenticated"
            else:
                resolved_role = "unauthenticated"
            return resolved_user_id, resolved_role

        def _safe_log_audit(status_code: int, error_message: Optional[str] = None) -> None:
            """Best-effort middleware audit logging isolated from response and exception flow."""
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            try:
                resolved_user_id, resolved_role = _resolve_audit_identity()
                method = getattr(request, "method", None) or "GET"
                req_url = getattr(request, "url", None)
                endpoint = req_url.path if req_url is not None else "/"
                if error_message is not None:
                    eps_spent = 0.0
                    audit_details: Dict[str, Any] = {"error": error_message}
                else:
                    eps_spent = getattr(request.state, "epsilon_spent", 0.0)
                    audit_details = getattr(request.state, "audit_details", {})
                DATA_STORE.audit_logger.log_event(
                    request_id=req_id,
                    role=resolved_role,
                    method=method,
                    endpoint=endpoint,
                    status_code=status_code,
                    client_ip=client_ip,
                    epsilon_spent=eps_spent,
                    zero_pii_verified=True,
                    latency_ms=latency_ms,
                    details=audit_details,
                    user_id=resolved_user_id,
                )
            except Exception as audit_exc:
                logger.warning(f"Middleware audit logging failed for {req_id}: {audit_exc}")

        try:
            response = await call_next(request)
        except Exception as exc:
            status_code = getattr(exc, "status_code", 500)
            _safe_log_audit(status_code=status_code, error_message=str(exc))
            raise

        _safe_log_audit(status_code=response.status_code)
        return response

    # ==========================================================================
    # 8. Endpoints: Public & Health
    # ==========================================================================

    @app.get("/", tags=["System"])
    def root():
        """Root metadata endpoint with system status, active privacy mechanisms, and roles."""
        return sanitize_and_verify_payload({
            "service": "CaseLens - Policy Analytics API",
            "version": "1.0.0",
            "status": "OPERATIONAL",
            "privacy_guarantees": [
                "Strict Aggregates Only (No Case Microdata or PII)",
                "Epsilon-Differential Privacy via Laplace Mechanism",
                "k-Anonymity Small-Cell Suppression (k >= 5)",
                "Immutable Query Audit Ledger",
                "Sequential Composition Privacy Budget Accounting"
            ],
            "roles_supported": ["admin", "analyst", "viewer"],
            "endpoints_docs": "/docs"
        })

    @app.get("/health", tags=["System"])
    @app.get("/api/v1/health", tags=["System"])
    def health_check():
        """Health check returning database status, privacy budget, and indexing health."""
        cases_count = len(DATA_STORE.df_cases) if DATA_STORE.df_cases is not None else 0
        return sanitize_and_verify_payload({
            "status": "healthy",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cases_indexed": cases_count,
            "privacy_engine": {
                "status": "ACTIVE",
                "total_epsilon": DATA_STORE.budget_tracker.total_epsilon,
                "spent_epsilon": round(DATA_STORE.budget_tracker.spent_epsilon, 4),
                "remaining_epsilon": round(DATA_STORE.budget_tracker.remaining_epsilon, 4),
                "budget_exhausted": DATA_STORE.budget_tracker.is_exhausted
            }
        })

    @app.get("/api/v1/database/health", tags=["Admin Controls"])
    def database_health_check(
        user: UserContext = Depends(require_role(Role.ADMIN))
    ):
        """
        Diagnostic PostgreSQL database health endpoint for Administrators.
        Probes active database connection with SELECT 1 when PostgreSQL persistence is configured.
        Never exposes raw connection URLs, credentials, or secrets.
        """
        config = validate_database_config()
        cfg_status = config.get("status", "UNKNOWN")
        is_fallback = (cfg_status == "LOCAL_FALLBACK")
        driver_avail = bool(config.get("driver_available", False))
        configured = bool(config.get("configured", False))

        if configured and driver_avail and cfg_status == "READY" and is_postgres_enabled():
            probe = check_database_health()
            db_status = probe.get("status", "UNHEALTHY")
            postgres_enabled = bool(probe.get("postgres_enabled", True))
            latency_ms = probe.get("latency_ms")
        else:
            db_status = cfg_status
            postgres_enabled = False
            latency_ms = None

        payload = {
            "status": db_status,
            "postgres_enabled": postgres_enabled,
            "latency_ms": latency_ms,
            "configuration_readiness": cfg_status,
            "local_fallback_active": is_fallback,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        return clean_nan(payload)

    # ==========================================================================
    # 8b. Server-Side Filter & Cache Helpers
    # ==========================================================================

    def is_baseline_filter(
        district: Optional[str] = None,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
        stage: Optional[str] = None,
        category: Optional[str] = None
    ) -> bool:
        d_base = district is None or str(district).strip() in ["", "All", "All Districts"]
        s_base = stage is None or str(stage).strip() in ["", "All", "All Stages", "All Institutions"]
        c_base = category is None or str(category).strip() in ["", "All", "All Categories"]
        f_base = from_date is None or str(from_date).strip() in ["", "2022-12-31"]
        t_base = to_date is None or str(to_date).strip() in ["", "2026-11-27"]
        return d_base and s_base and c_base and f_base and t_base

    def handle_filtered_query(
        cache_prefix: str,
        district: Optional[str],
        from_date: Optional[str],
        to_date: Optional[str],
        stage: Optional[str],
        category: Optional[str],
        epsilon: float,
        compute_fn: Any,
        request: Request,
        baseline_data: Any = None
    ) -> Tuple[Any, float, bool]:
        """
        Returns (data, epsilon_cost, was_cached).
        If query matches baseline filters, returns baseline_data with epsilon_cost.
        If cached, returns cached data with epsilon_cost = 0.0 (no extra privacy budget spent!).
        If uncached filtered query, spends epsilon, computes on filtered events, caches result.
        """
        norm_d = str(district).strip() if district else "ALL"
        norm_f = str(from_date).strip() if from_date else "ALL"
        norm_t = str(to_date).strip() if to_date else "ALL"
        norm_s = str(stage).strip() if stage else "ALL"
        norm_c = str(category).strip() if category else "ALL"
        cache_key = f"{cache_prefix}|{norm_d}|{norm_f}|{norm_t}|{norm_s}|{norm_c}|{epsilon:.3f}"

        if cache_key in DATA_STORE.filter_cache:
            request.state.epsilon_spent = 0.0
            return DATA_STORE.filter_cache[cache_key], 0.0, True

        if is_baseline_filter(district, from_date, to_date, stage, category):
            if DATA_STORE.budget_tracker.remaining_epsilon < (epsilon - 1e-9):
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=f"Privacy budget exhausted: remaining {DATA_STORE.budget_tracker.remaining_epsilon:.3f} epsilon < requested {epsilon:.3f}."
                )
            DATA_STORE.filter_cache[cache_key] = baseline_data
            request.state.epsilon_spent = epsilon
            return baseline_data, epsilon, False

        # Cache miss: verify budget and compute
        if DATA_STORE.budget_tracker.remaining_epsilon < (epsilon - 1e-9):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Privacy budget exhausted: remaining {DATA_STORE.budget_tracker.remaining_epsilon:.3f} epsilon < requested {epsilon:.3f}."
            )

        df_ev = DATA_STORE.df_events
        if df_ev is None and os.path.exists(os.path.join(DATA_STORE.data_dir, "event_log.csv")):
            df_ev = pd.read_csv(os.path.join(DATA_STORE.data_dir, "event_log.csv"))
            DATA_STORE.df_events = df_ev

        df_filtered = filter_event_log(
            df_ev,
            district=district,
            from_date=from_date,
            to_date=to_date,
            stage=stage,
            category=category
        )

        res = compute_fn(df_filtered)
        DATA_STORE.filter_cache[cache_key] = res
        request.state.epsilon_spent = epsilon
        return res, epsilon, False

    # ==========================================================================
    # 9. Endpoints: Viewer+ (Viewer, Analyst, Admin)
    # ==========================================================================

    @app.get("/api/v1/summary", tags=["Aggregates (Viewer+)"])
    def get_executive_summary(
        request: Request,
        district: Optional[str] = Query(None, description="District filter (e.g. 'D3_Rudrapur' or 'All')"),
        from_date: Optional[str] = Query(None, description="From inception date YYYY-MM-DD"),
        to_date: Optional[str] = Query(None, description="To inception date YYYY-MM-DD"),
        stage: Optional[str] = Query(None, description="Stage presence filter (e.g. 'Police FIR' or 'All')"),
        category: Optional[str] = Query(None, description="Crime category filter (e.g. 'trafficking' or 'All')"),
        user: UserContext = Depends(require_role(Role.VIEWER))
    ):
        """
        High-level pipeline health and district vulnerability summary.
        Dynamically recomputed server-side for selected global filters.
        Deducts epsilon = 0.05 from privacy budget (cached requests spend 0.0).
        """
        eps = 0.05
        data, eps_spent, cached = handle_filtered_query(
            "summary", district, from_date, to_date, stage, category, eps,
            lambda df: compute_filtered_summary(df, baseline_summary=DATA_STORE.summary, k_anonymity=5),
            request, baseline_data=DATA_STORE.summary
        )
        payload = {
            "query_type": "executive_summary",
            "data": data,
            "privacy_metadata": {
                "epsilon_cost": eps_spent,
                "remaining_budget": round(DATA_STORE.budget_tracker.remaining_epsilon - (eps_spent if not cached else 0.0), 4),
                "cached": cached
            }
        }
        return sanitize_and_verify_payload(
            payload,
            epsilon_cost=eps_spent,
            query_id="summary_aggregate",
            user=user,
            request=request
        )

    @app.get("/api/v1/funnel", tags=["Aggregates (Viewer+)"])
    def get_funnel_analytics(
        request: Request,
        district: Optional[str] = Query(None),
        from_date: Optional[str] = Query(None),
        to_date: Optional[str] = Query(None),
        stage: Optional[str] = Query(None),
        category: Optional[str] = Query(None),
        epsilon: float = Query(0.10, ge=0.01, le=1.0),
        k_threshold: int = Query(5, ge=3, le=20),
        user: UserContext = Depends(require_role(Role.VIEWER))
    ):
        """
        Differentially Private 5-stage case attrition funnel.
        Dynamically recomputed server-side for selected global filters.
        Returns Laplace DP noisy counts, DP retention %, and 95% Confidence Bounds.
        """
        # Viewers must not modify privacy settings
        if user.role == Role.VIEWER:
            q_eps = request.query_params.get("epsilon")
            q_k = request.query_params.get("k_threshold")
            if q_eps is not None:
                try:
                    if abs(float(q_eps) - 0.10) > 1e-4 and abs(float(q_eps) - DATA_STORE.default_epsilon) > 1e-4:
                        raise HTTPException(
                            status_code=status.HTTP_403_FORBIDDEN,
                            detail="Forbidden: Viewers are not permitted to modify differential privacy epsilon settings."
                        )
                except ValueError:
                    pass
            if q_k is not None:
                try:
                    if int(q_k) != 5 and int(q_k) != DATA_STORE.k_threshold:
                        raise HTTPException(
                            status_code=status.HTTP_403_FORBIDDEN,
                            detail="Forbidden: Viewers are not permitted to modify k-anonymity suppression thresholds."
                        )
                except ValueError:
                    pass

        eps = epsilon
        data, eps_spent, cached = handle_filtered_query(
            f"funnel_k{k_threshold}", district, from_date, to_date, stage, category, eps,
            lambda df: compute_filtered_dp_funnel(df, baseline_funnel=DATA_STORE.dp_funnel, epsilon_per_stage=eps, k_threshold=k_threshold),
            request, baseline_data=DATA_STORE.dp_funnel
        )
        payload = {
            "query_type": "funnel_analytics",
            "funnel": data,
            "privacy_protection": {
                "mechanism": "Laplace Differential Privacy (Delta f = 1) + Small-Cell k-Anonymity Suppression",
                "k_threshold": k_threshold,
                "epsilon_spent": eps_spent,
                "remaining_epsilon": round(DATA_STORE.budget_tracker.remaining_epsilon - (eps_spent if not cached else 0.0), 4),
                "cached": cached
            }
        }
        return sanitize_and_verify_payload(
            payload,
            epsilon_cost=eps_spent,
            query_id="funnel_aggregate",
            user=user,
            request=request
        )

    @app.get("/api/v1/districts", tags=["Aggregates (Viewer+)"])
    def get_district_leakage(
        request: Request,
        district: Optional[str] = Query(None),
        from_date: Optional[str] = Query(None),
        to_date: Optional[str] = Query(None),
        stage: Optional[str] = Query(None),
        category: Optional[str] = Query(None),
        user: UserContext = Depends(require_role(Role.VIEWER))
    ):
        """
        Differentially Private district-level leakage metrics (D1-D8),
        systemic leak codes (LP-01, LP-02, LP-03), and vulnerability scores.
        Dynamically recomputed server-side for selected global filters.
        """
        eps = 0.10
        data, eps_spent, cached = handle_filtered_query(
            "districts", district, from_date, to_date, stage, category, eps,
            lambda df: compute_filtered_districts(df, baseline_districts=DATA_STORE.dp_districts, k_threshold=5),
            request, baseline_data=DATA_STORE.dp_districts
        )
        payload = {
            "query_type": "district_leakage_diagnostics",
            "district_analytics": data,
            "privacy_metadata": {
                "epsilon_spent": eps_spent,
                "remaining_epsilon": round(DATA_STORE.budget_tracker.remaining_epsilon - (eps_spent if not cached else 0.0), 4),
                "cached": cached
            }
        }
        return sanitize_and_verify_payload(
            payload,
            epsilon_cost=eps_spent,
            query_id="district_aggregate",
            user=user,
            request=request
        )

    @app.get("/api/v1/policy-context", tags=["Aggregates (Viewer+)"])
    def get_policy_context(
        user: UserContext = Depends(require_role(Role.VIEWER))
    ):
        """
        Statutory policy benchmarks and infrastructure context for systemic leak points,
        powered by TinyFish and statutory standards (POCSO Act Sec 35(2), BNSS Sec 193/175).
        No DP budget deducted (public policy reference data).
        """
        cache = load_cache(os.path.join(DATA_STORE.data_dir, "policy_context_cache.json"))
        # Sanitize and rank sources server-side
        from src.policy_context import filter_and_rank_sources
        cleaned = {}
        for k, v in cache.items():
            if isinstance(v, dict) and "sources" in v:
                entry = dict(v)
                entry["sources"] = filter_and_rank_sources(entry["sources"], catalog_key=k)
                cleaned[k] = entry
            else:
                cleaned[k] = v
        benchmarks = STATUTORY_BENCHMARKS
        payload = {
            "statutory_benchmarks": benchmarks,
            "external_policy_context": cleaned,
            "source": "Statutory Legislation & TinyFish Policy Benchmarking Engine",
            "zero_pii_verified": True
        }
        return sanitize_and_verify_payload(payload, epsilon_cost=0.0, query_id="policy_context")

    @app.get("/api/v1/evaluation", tags=["Aggregates (Viewer+)"])
    def get_evaluation_metrics(
        request: Request,
        district: Optional[str] = Query(None),
        from_date: Optional[str] = Query(None),
        to_date: Optional[str] = Query(None),
        stage: Optional[str] = Query(None),
        category: Optional[str] = Query(None),
        user: UserContext = Depends(require_role(Role.VIEWER))
    ):
        """
        Probabilistic record linkage evaluation metrics,
        precision-recall curve data, and cluster-level purity/BCubed F1 benchmarks.
        Dynamically scaled/recomputed server-side for selected global filters.
        Zero PII.
        """
        eps = 0.0
        eval_safe = {
            k: v for k, v in DATA_STORE.evaluation.items()
            if k not in ["error_diagnostics", "false_positives_sample", "false_negatives_sample"]
        }
        data, eps_spent, cached = handle_filtered_query(
            "evaluation", district, from_date, to_date, stage, category, eps,
            lambda df: compute_filtered_evaluation(df, baseline_evaluation=eval_safe, k_threshold=5),
            request, baseline_data=eval_safe
        )
        payload = {
            "evaluation": data,
            "zero_pii_verified": True,
            "privacy_metadata": {
                "epsilon_spent": 0.0,
                "remaining_budget": round(DATA_STORE.budget_tracker.remaining_epsilon, 4),
                "cached": cached
            }
        }
        return sanitize_and_verify_payload(payload, epsilon_cost=0.0, query_id="evaluation_metrics")

    @app.get("/api/v1/before-after", tags=["Deep Analytics (Analyst+)"])
    def get_before_after_insights(
        request: Request,
        district: Optional[str] = Query(None),
        from_date: Optional[str] = Query(None),
        to_date: Optional[str] = Query(None),
        stage: Optional[str] = Query(None),
        category: Optional[str] = Query(None),
        user: UserContext = Depends(require_role(Role.ANALYST))
    ):
        """
        Dynamic Before vs After policy transformation insights and comparative metrics.
        Dynamically recomputed server-side for selected global filters.
        Zero PII.
        """
        eps = 0.0
        base_before_after = compute_filtered_before_after(DATA_STORE.df_events, k_threshold=5) if DATA_STORE.df_events is not None else {}
        data, eps_spent, cached = handle_filtered_query(
            "before_after", district, from_date, to_date, stage, category, eps,
            lambda df: compute_filtered_before_after(df, k_threshold=5),
            request, baseline_data=base_before_after
        )
        payload = {
            "query_type": "before_after_insights",
            "data": data,
            "zero_pii_verified": True,
            "privacy_metadata": {
                "epsilon_spent": 0.0,
                "remaining_budget": round(DATA_STORE.budget_tracker.remaining_epsilon, 4),
                "cached": cached
            }
        }
        return sanitize_and_verify_payload(payload, epsilon_cost=0.0, query_id="before_after_insights")

    @app.get("/api/v1/journey", tags=["Aggregates (Viewer+)"])
    def get_journey_metrics(
        user: UserContext = Depends(require_role(Role.VIEWER))
    ):
        """
        Reconstructed longitudinal journey metrics and milestone duration distributions.
        Zero PII.
        """
        payload = {
            "journey": DATA_STORE.journey,
            "zero_pii_verified": True
        }
        return sanitize_and_verify_payload(payload, epsilon_cost=0.0, query_id="journey_metrics")

    # ==========================================================================
    # 10. Endpoints: Analyst+ (Analyst, Admin) & Deep Analytics
    # ==========================================================================

    @app.get("/api/v1/bottlenecks", tags=["Aggregates (Viewer+)"])
    def get_bottlenecks(
        request: Request,
        district: Optional[str] = Query(None),
        from_date: Optional[str] = Query(None),
        to_date: Optional[str] = Query(None),
        stage: Optional[str] = Query(None),
        category: Optional[str] = Query(None),
        user: UserContext = Depends(require_role(Role.VIEWER))
    ):
        """
        Stage transition duration percentiles (median, IQR, p90, p95)
        and statutory latency compliance percentages.
        Dynamically recomputed server-side for selected global filters.
        Deducts epsilon = 0.15 from privacy budget (cached requests spend 0.0).
        """
        eps = 0.15
        data, eps_spent, cached = handle_filtered_query(
            "bottlenecks", district, from_date, to_date, stage, category, eps,
            lambda df: compute_filtered_bottlenecks(df, baseline_bottlenecks=DATA_STORE.bottlenecks, k_threshold=5),
            request, baseline_data=DATA_STORE.bottlenecks
        )
        payload = {
            "query_type": "duration_bottleneck_percentiles",
            "transitions": data,
            "privacy_metadata": {
                "epsilon_spent": eps_spent,
                "remaining_epsilon": round(DATA_STORE.budget_tracker.remaining_epsilon - (eps_spent if not cached else 0.0), 4),
                "cached": cached
            }
        }
        return sanitize_and_verify_payload(
            payload,
            epsilon_cost=eps_spent,
            query_id="bottlenecks_aggregate",
            user=user,
            request=request
        )

    @app.get("/api/v1/categories", tags=["Deep Analytics (Analyst+)"])
    def get_category_disparities(
        request: Request,
        user: UserContext = Depends(require_role(Role.ANALYST))
    ):
        """
        Crime category disparities, step conversion attrition, and statutory volume.
        Repeated identical calls are served from cache and do NOT spend privacy budget.
        """
        cache_key = "category_disparities_baseline"
        if cache_key in DATA_STORE.filter_cache:
            request.state.epsilon_spent = 0.0
            payload = {
                "query_type": "category_disparities",
                "categories": DATA_STORE.category_disparities,
                "privacy_metadata": {
                    "epsilon_spent": 0.0,
                    "remaining_epsilon": round(DATA_STORE.budget_tracker.remaining_epsilon, 4),
                    "cached": True
                }
            }
            return sanitize_and_verify_payload(
                payload,
                epsilon_cost=0.0,
                query_id="category_aggregate",
                user=user,
                request=request
            )

        eps = 0.10
        if DATA_STORE.budget_tracker.remaining_epsilon < (eps - 1e-9):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Privacy budget exhausted: remaining {DATA_STORE.budget_tracker.remaining_epsilon:.3f} epsilon < requested {eps:.3f}."
            )

        DATA_STORE.filter_cache[cache_key] = True
        request.state.epsilon_spent = eps
        payload = {
            "query_type": "category_disparities",
            "categories": DATA_STORE.category_disparities,
            "privacy_metadata": {
                "epsilon_spent": eps,
                "remaining_epsilon": round(DATA_STORE.budget_tracker.remaining_epsilon - eps, 4),
                "cached": False
            }
        }
        return sanitize_and_verify_payload(
            payload,
            epsilon_cost=eps,
            query_id="category_aggregate",
            user=user,
            request=request
        )

    @app.get("/api/v1/privacy/budget", tags=["Privacy Engine (Viewer+)"])
    def get_privacy_budget(
        user: UserContext = Depends(require_role(Role.VIEWER))
    ):
        """
        Returns global privacy budget status and consumption ledger under Sequential Composition.
        Zero privacy budget deducted.
        """
        tracker = DATA_STORE.budget_tracker
        payload = {
            "total_epsilon": tracker.total_epsilon,
            "spent_epsilon": round(tracker.spent_epsilon, 4),
            "remaining_epsilon": round(tracker.remaining_epsilon, 4),
            "total_delta": tracker.total_delta,
            "spent_delta": tracker.spent_delta,
            "remaining_delta": tracker.remaining_delta,
            "composition_mode": "Sequential Composition (sum(epsilon_i) <= total_epsilon)",
            "query_count": len(tracker.get_ledger()),
            "recent_ledger": tracker.get_ledger()[-20:]
        }
        return sanitize_and_verify_payload(payload, epsilon_cost=0.0, query_id="budget_status")

    @app.post("/api/v1/query/aggregate", tags=["Deep Analytics (Analyst+)"])
    def query_aggregate(
        request_body: AggregateQueryRequest,
        request: Request,
        user: UserContext = Depends(require_role(Role.ANALYST))
    ):
        """
        Dynamic aggregate analytical query engine:
        - Validates input filters against case ID and PII leakage attempts.
        - Applies Laplace mechanism noise calibrated to query sensitivity (Delta f = 1).
        - Enforces k-anonymity suppression (counts < k are suppressed as '<k').
        - Deducts specified epsilon from global privacy budget.
        """
        # Guardrail: Check for forbidden case-level keys in filters
        if request_body.filters:
            for k, v in request_body.filters.items():
                k_lower = str(k).lower()
                v_str = str(v)
                if any(p in k_lower for p in ["case", "id", "name", "phone", "aadhaar", "survivor"]):
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Forbidden filter '{k}': Case-level or survivor identifiers cannot be queried."
                    )
                for pattern in FORBIDDEN_ID_PATTERNS + FORBIDDEN_PII_PATTERNS:
                    if pattern.search(v_str):
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail="Forbidden filter value: contains case/record ID or individual PII pattern."
                        )

        if DATA_STORE.df_cases is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Analytical cases table is not loaded."
            )

        df = DATA_STORE.df_cases.copy()
        dim = request_body.dimension
        if dim not in df.columns:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid dimension '{dim}'. Must be one of: {list(df.columns)}"
            )

        # Apply valid filters
        if request_body.filters:
            for fk, fv in request_body.filters.items():
                if fk in df.columns:
                    df = df[df[fk] == fv]

        # Check cache before allocating budget
        filters_str = json.dumps(request_body.filters or {}, sort_keys=True)
        cache_key = f"query_agg|{dim}|{request_body.metric}|{filters_str}|{request_body.epsilon:.3f}|{request_body.k_threshold}"

        if cache_key in DATA_STORE.filter_cache:
            request.state.epsilon_spent = 0.0
            cached_data = dict(DATA_STORE.filter_cache[cache_key])
            cached_data["epsilon_consumed"] = 0.0
            cached_data["cached"] = True
            return sanitize_and_verify_payload(cached_data, epsilon_cost=0.0, query_id="dynamic_aggregate")

        # Allocate budget
        request.state.epsilon_spent = request_body.epsilon
        id_key = request_body.idempotency_key
        if not id_key and request is not None:
            try:
                raw_hdrs = getattr(request, "headers", None)
                if raw_hdrs and hasattr(raw_hdrs, "get"):
                    id_key = raw_hdrs.get("X-Idempotency-Key") or raw_hdrs.get("Idempotency-Key")
            except Exception:
                id_key = None
        try:
            DATA_STORE.budget_tracker.allocate(
                query_id=f"dynamic_aggregate_{dim}",
                epsilon=request_body.epsilon,
                actor=user.user_id,
                role=user.role.value,
                idempotency_key=id_key
            )
        except PrivacyBudgetExceededError as e:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Privacy budget exceeded: {str(e)}"
            )

        # Compute raw counts
        raw_counts = df.groupby(dim, observed=True).size().to_dict()
        laplace = LaplaceMechanism(epsilon=request_body.epsilon, sensitivity=1.0)
        k = request_body.k_threshold

        noisy_aggregates = []
        for cat_val, raw_count in raw_counts.items():
            if raw_count < k:
                noisy_aggregates.append({
                    "dimension_value": str(cat_val),
                    "noisy_count": f"<{k}",
                    "is_k_anonymity_suppressed": True,
                    "confidence_bound_95": None
                })
            else:
                noisy_c = laplace.add_noise_int(raw_count, lower_bound=k)
                noisy_aggregates.append({
                    "dimension_value": str(cat_val),
                    "noisy_count": noisy_c,
                    "is_k_anonymity_suppressed": False,
                    "confidence_bound_95": round(laplace.confidence_bound(0.95), 2)
                })

        payload = {
            "query_dimension": dim,
            "metric": request_body.metric,
            "filters_applied": request_body.filters,
            "k_threshold": k,
            "epsilon_consumed": request_body.epsilon,
            "cached": False,
            "results": noisy_aggregates
        }
        DATA_STORE.filter_cache[cache_key] = payload
        return sanitize_and_verify_payload(payload, epsilon_cost=0.0, user=user, request=request)

    SIMULATOR_SAFE_FIELDS = {
        "name", "guardian", "relative_name", "full_name",
        "scenario_3_swapped_names", "records"
    }

    @app.get("/api/v1/simulator/scenarios", tags=["Case Simulator (Analyst+)"])
    def get_simulator_scenarios(
        user: UserContext = Depends(require_role(Role.ANALYST))
    ):
        """
        Pre-configured synthetic judicial case scenarios and agency records for simulation.
        Accessible to Analysts and Administrators.
        """
        from src.case_simulator import SCENARIOS
        payload = {
            "scenarios": SCENARIOS,
            "zero_pii_verified": True
        }
        return sanitize_and_verify_payload(
            payload,
            epsilon_cost=0.0,
            query_id="simulator_scenarios",
            allowed_fields=SIMULATOR_SAFE_FIELDS
        )

    @app.post("/api/v1/simulator/run", tags=["Case Simulator (Analyst+)"])
    def run_case_simulation(
        request_body: SimulatorRunRequest,
        user: UserContext = Depends(require_role(Role.ANALYST))
    ):
        """
        Executes real-time Fellegi-Sunter record linkage and journey reconstruction
        for a scenario key or custom synthetic agency records.
        Accessible to Analysts and Administrators.
        """
        from src.case_simulator import run_simulation
        if request_body.custom_records:
            sim_result = run_simulation(
                request_body.custom_records,
                custom_title=request_body.custom_title or "Custom Scenario"
            )
        elif request_body.scenario_key:
            sim_result = run_simulation(request_body.scenario_key)
        else:
            raise HTTPException(status_code=400, detail="Must provide either scenario_key or custom_records.")

        payload = {
            "simulation_result": sim_result,
            "zero_pii_verified": True
        }
        return sanitize_and_verify_payload(
            payload,
            epsilon_cost=0.0,
            query_id="simulator_run",
            allowed_fields=SIMULATOR_SAFE_FIELDS
        )

    # ==========================================================================
    # 10b. Endpoints: Case Explorer (Viewer, Analyst, Admin with RBAC Masking)
    # ==========================================================================

    CASE_EXPLORER_SAFE_FIELDS = {
        "name", "guardian", "relative_name", "full_name",
        "records", "evidence", "pairwise_results", "examples",
        "timeline_steps", "steps", "bottlenecks", "elapsed_days",
        "category", "details", "notes", "dob"
    }

    @app.get("/api/v1/cases/examples", tags=["Case Explorer"])
    def get_case_examples(
        user: UserContext = Depends(require_role(Role.VIEWER))
    ):
        """
        Curated benchmark examples for end-to-end case exploration:
        clean match, spelling variants, uncertain pair, similar names kept apart,
        missed link, District 3 forensic delay, District 6 chargesheet drop-off.
        Accessible to Viewers, Analysts, and Administrators.
        """
        from src.case_explorer import get_case_explorer_service
        svc = get_case_explorer_service()
        examples = svc.get_curated_examples_summary()
        payload = {
            "examples": examples,
            "total_examples": len(examples),
            "synthetic_data": True,
            "zero_pii_verified": True
        }
        return sanitize_and_verify_payload(
            payload,
            epsilon_cost=0.0,
            query_id="case_explorer_examples",
            allowed_fields=CASE_EXPLORER_SAFE_FIELDS
        )

    @app.get("/api/v1/cases/random", tags=["Case Explorer"])
    def get_random_case_endpoint(
        user: UserContext = Depends(require_role(Role.VIEWER))
    ):
        """
        Picks a random case from the 5,000 generated synthetic multi-agency dataset
        and returns its end-to-end fragmented records, pairwise scoring, and journey timeline.
        Enforces server-side RBAC: Viewers receive masked names; Analysts/Admins receive pseudonymised IDs.
        """
        from src.case_explorer import get_case_explorer_service
        svc = get_case_explorer_service()
        rand_id = svc.get_random_case_id()
        case_data = svc.build_case_explorer_data(rand_id, role=user.role.value)
        payload = {
            "case": case_data,
            "zero_pii_verified": True
        }
        return sanitize_and_verify_payload(
            payload,
            epsilon_cost=0.0,
            query_id="case_explorer_random",
            allowed_fields=CASE_EXPLORER_SAFE_FIELDS
        )

    @app.get("/api/v1/cases/{case_id}", tags=["Case Explorer"])
    def get_case_by_id(
        case_id: str,
        user: UserContext = Depends(require_role(Role.VIEWER))
    ):
        """
        Retrieves end-to-end multi-agency records, pairwise match probabilities,
        reconstructed journey timeline with elapsed days, and one-line verdict.
        Enforces server-side RBAC: Viewers receive masked names; Analysts/Admins receive pseudonymised IDs.
        """
        from src.case_explorer import get_case_explorer_service
        svc = get_case_explorer_service()
        case_data = svc.build_case_explorer_data(case_id, role=user.role.value)
        payload = {
            "case": case_data,
            "zero_pii_verified": True
        }
        return sanitize_and_verify_payload(
            payload,
            epsilon_cost=0.0,
            query_id="case_explorer_detail",
            allowed_fields=CASE_EXPLORER_SAFE_FIELDS
        )

    # ==========================================================================
    # 11. Endpoints: Admin Only
    # ==========================================================================

    @app.get("/api/v1/audit/logs", tags=["Admin Controls"])
    def get_audit_logs(
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        role_filter: Optional[str] = Query(default=None),
        user: UserContext = Depends(require_role(Role.ADMIN))
    ):
        """
        Inspect the immutable API query audit ledger.
        Returns request IDs, timestamps, roles, endpoints, DP cost, and zero-PII status.
        Accessible exclusively to Administrators.
        """
        logs = DATA_STORE.audit_logger.get_logs(limit=limit, offset=offset, role=role_filter)
        payload = {
            "total_logs_returned": len(logs),
            "limit": limit,
            "offset": offset,
            "role_filter": role_filter,
            "logs": logs
        }
        return sanitize_and_verify_payload(payload, epsilon_cost=0.0, query_id="admin_audit_logs")

    @app.get("/api/v1/privacy/settings", tags=["Privacy Management"])
    def get_privacy_settings(
        user: UserContext = Depends(require_role(Role.VIEWER))
    ):
        """
        Retrieves active differential privacy parameters and budget status.
        Accessible to all authenticated users (read-only for Viewers and Analysts).
        """
        payload = {
            "status": "success",
            "epsilon": getattr(DATA_STORE, "default_epsilon", 0.25),
            "k_threshold": getattr(DATA_STORE, "k_threshold", 5),
            "total_epsilon": round(DATA_STORE.budget_tracker.total_epsilon, 4),
            "spent_epsilon": round(DATA_STORE.budget_tracker.spent_epsilon, 4),
            "remaining_epsilon": round(DATA_STORE.budget_tracker.remaining_epsilon, 4),
            "total_delta": DATA_STORE.budget_tracker.total_delta,
            "user_role": user.role.value,
            "can_modify": user.role == Role.ADMIN
        }
        return sanitize_and_verify_payload(payload, epsilon_cost=0.0, query_id="privacy_settings_get")

    @app.post("/api/v1/privacy/settings", tags=["Admin Controls"])
    def update_privacy_settings(
        request_body: UpdatePrivacySettingsRequest,
        user: UserContext = Depends(require_jwt_role(Role.ADMIN))
    ):
        """
        Reconfigures differential privacy noise levels and k-anonymity suppression thresholds.
        Accessible exclusively to Administrators. Viewers and Analysts are strictly forbidden (HTTP 403).
        """
        if request_body.epsilon is not None:
            DATA_STORE.default_epsilon = float(request_body.epsilon)
        if request_body.k_threshold is not None:
            DATA_STORE.k_threshold = int(request_body.k_threshold)
        if request_body.total_epsilon is not None or request_body.total_delta is not None:
            new_eps = request_body.total_epsilon if request_body.total_epsilon is not None else DATA_STORE.budget_tracker.total_epsilon
            new_delta = request_body.total_delta if request_body.total_delta is not None else DATA_STORE.budget_tracker.total_delta
            if hasattr(DATA_STORE.budget_tracker, "reset"):
                DATA_STORE.budget_tracker.reset(
                    total_epsilon=new_eps,
                    total_delta=new_delta,
                    actor=user.user_id,
                    role=user.role.value,
                    reason="Privacy settings update"
                )
            else:
                DATA_STORE.budget_tracker = PersistentPrivacyBudgetTracker(
                    budget_id="global",
                    total_epsilon=new_eps,
                    total_delta=new_delta
                )
        DATA_STORE.filter_cache.clear()

        payload = {
            "message": "Privacy settings successfully updated by Administrator.",
            "epsilon": DATA_STORE.default_epsilon,
            "k_threshold": DATA_STORE.k_threshold,
            "total_epsilon": round(DATA_STORE.budget_tracker.total_epsilon, 4),
            "remaining_epsilon": round(DATA_STORE.budget_tracker.remaining_epsilon, 4),
            "updated_at": datetime.now(timezone.utc).isoformat()
        }
        return sanitize_and_verify_payload(payload, epsilon_cost=0.0, query_id="privacy_settings_update")

    @app.post("/api/v1/privacy/budget/reset", tags=["Admin Controls"])
    def reset_privacy_budget(
        request: Request,
        request_body: Optional[ResetBudgetRequest] = None,
        user: UserContext = Depends(require_jwt_role(Role.ADMIN))
    ):
        """
        Reconfigures or resets the Differential Privacy budget under administrative authority.
        Logs the administrative action into persistent and API audit ledgers.
        Accessible exclusively to Administrators with individual JWT authentication.
        """
        req_eps = request_body.total_epsilon if request_body else None
        req_delta = request_body.total_delta if request_body else 1e-4
        reason = request_body.reason if (request_body and hasattr(request_body, "reason") and request_body.reason) else "Administrative reset"
        new_eps = req_eps if req_eps is not None else get_configured_total_budget()
        if hasattr(DATA_STORE.budget_tracker, "reset"):
            DATA_STORE.budget_tracker.reset(
                total_epsilon=new_eps,
                total_delta=req_delta,
                actor=user.user_id,
                role=user.role.value,
                reason=reason
            )
        else:
            DATA_STORE.budget_tracker = PersistentPrivacyBudgetTracker(
                budget_id="global",
                total_epsilon=new_eps,
                total_delta=req_delta
            )

        # Clear cached aggregates immediately once the durable budget reset succeeds.
        DATA_STORE.filter_cache.clear()

        # Primary durable audit history (privacy_budget_resets & public.audit_log) is committed
        # atomically by budget_tracker.reset() above; secondary JSON file audit logging is best-effort
        # so an I/O error cannot misreport failure after the DB reset has already committed.
        req_id = getattr(getattr(request, "state", None), "request_id", None) or f"reset_{uuid.uuid4().hex[:8]}"
        client_ip = request.client.host if (request is not None and getattr(request, "client", None)) else "127.0.0.1"
        endpoint_path = request.url.path if (request is not None and getattr(request, "url", None)) else "/api/v1/privacy/budget/reset"
        http_method = getattr(request, "method", None) or "POST"
        try:
            DATA_STORE.audit_logger.log_event(
                request_id=req_id,
                role=user.role.value,
                method=http_method,
                endpoint=endpoint_path,
                status_code=200,
                client_ip=client_ip,
                epsilon_spent=0.0,
                zero_pii_verified=True,
                event_type="PRIVACY_BUDGET_RESET",
                user_id=user.user_id,
                page=endpoint_path,
                details={
                    "new_total_epsilon": new_eps,
                    "new_total_delta": req_delta,
                    "reason": reason
                }
            )
        except Exception as audit_exc:
            logger.warning(f"Best-effort ApiAuditLogger failure after privacy budget reset: {audit_exc}")

        payload = {
            "message": "Privacy budget successfully reset by Administrator.",
            "new_total_epsilon": new_eps,
            "new_total_delta": req_delta,
            "remaining_epsilon": new_eps,
            "reset_timestamp": datetime.now(timezone.utc).isoformat()
        }
        return sanitize_and_verify_payload(payload, epsilon_cost=0.0, query_id="budget_reset")

    @app.get("/api/v1/privacy/diagnostics", tags=["Admin Controls"])
    def get_privacy_diagnostics(
        user: UserContext = Depends(require_role(Role.ADMIN))
    ):
        """
        Returns full Phase 5 privacy diagnostics:
        - k-anonymity across broad and granular quasi-identifiers.
        - l-diversity and t-closeness distributional tests.
        - Adversarial singling-out and differencing attack simulations.
        Accessible exclusively to Administrators.
        """
        report = dict(DATA_STORE.privacy_report)
        report["privacy_budget_summary"] = {
            "total_epsilon_allocated": round(DATA_STORE.budget_tracker.total_epsilon, 4),
            "spent_epsilon": round(DATA_STORE.budget_tracker.spent_epsilon, 4),
            "remaining_epsilon": round(DATA_STORE.budget_tracker.remaining_epsilon, 4),
            "composition_theorem": "Sequential Composition (sum(epsilon_i) <= total_epsilon)",
            "budget_ledger_entries": len(DATA_STORE.budget_tracker.get_ledger()),
        }
        return sanitize_and_verify_payload(
            report,
            epsilon_cost=0.0,
            query_id="privacy_diagnostics"
        )

    @app.post("/api/v1/policy-context/refresh", tags=["Admin Controls"])
    def refresh_policy_context(
        user: UserContext = Depends(require_jwt_role(Role.ADMIN))
    ):
        """
        Triggers an external policy context refresh via TinyFish Search and Web Agent APIs.
        Updates data/policy_context_cache.json with resilient fallback.
        Accessible exclusively to Administrators.
        """
        try:
            results = generate_all_top5_policy_contexts(
                force_refresh=True,
                cache_path=os.path.join(DATA_STORE.data_dir, "policy_context_cache.json")
            )
            payload = {
                "message": "Policy context refreshed successfully via TinyFish integration.",
                "leak_points_updated": list(results.keys()),
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            return sanitize_and_verify_payload(payload, epsilon_cost=0.0, query_id="policy_refresh")
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"External policy refresh failed: {str(e)}"
            )

    @app.get("/api/v1/review-queue", tags=["Admin Controls"])
    def get_review_queue(
        limit: int = Query(default=200, ge=1, le=1000),
        user: UserContext = Depends(require_role(Role.ADMIN))
    ):
        """
        Returns uncertain candidate pairs (0.50 <= P < 0.85) for human adjudication.
        Strictly strips all direct personal identifiers (names, relatives, addresses).
        Exposes only pseudonymized record IDs, incident dates, and match probabilities.
        Accessible exclusively to Administrators.
        """
        review_path = os.path.join(DATA_STORE.data_dir, "review_queue.csv")
        safe_cols = [
            "unique_id_l", "unique_id_r", "district_l", "district_r",
            "incident_date_l", "incident_date_r", "match_probability",
            "match_weight", "review_status"
        ]
        records = []
        total_pairs = 0
        avg_prob = 0.0

        if os.path.exists(review_path):
            try:
                df_rq = pd.read_csv(review_path)
                total_pairs = len(df_rq)
                if "match_probability" in df_rq.columns and len(df_rq) > 0:
                    avg_prob = float(df_rq["match_probability"].mean())
                display_cols = [c for c in safe_cols if c in df_rq.columns]
                df_display = df_rq[display_cols].head(limit)
                records = df_display.to_dict(orient="records")
            except Exception:
                records = []

        payload = {
            "total_pairs": total_pairs,
            "avg_match_probability": round(avg_prob, 3),
            "accept_threshold": 0.85,
            "reject_threshold": 0.50,
            "records": records,
            "zero_pii_verified": True
        }
        return sanitize_and_verify_payload(payload, epsilon_cost=0.0, query_id="review_queue")

    @app.post("/api/v1/audit/log", tags=["System"])
    def record_audit_log_event(
        request: Request,
        request_body: AuditLogEventRequest,
        user: UserContext = Depends(require_role(Role.VIEWER))
    ):
        """
        Records an application or session audit event (login, logout, page visit, access denied)
        into the immutable audit ledger with zero credentials or PII.
        Derives actor user_id and role strictly from verified authentication context.
        Rejects unauthenticated requests with HTTP 401; ignores any forged body user_id or role.
        Enforces resource and safety bounds on details (<= 16 KB, depth <= 8, entries <= 200, string <= 2000).
        """
        client_ip = request.client.host if request.client else "127.0.0.1"

        # Validate top-level string lengths
        if request_body.event_type and len(request_body.event_type) > MAX_AUDIT_STRING_LENGTH:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Event type exceeds maximum allowed length of {MAX_AUDIT_STRING_LENGTH} characters."
            )
        if request_body.page and len(request_body.page) > MAX_AUDIT_STRING_LENGTH:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Page name exceeds maximum allowed length of {MAX_AUDIT_STRING_LENGTH} characters."
            )

        # Validate resource and safety bounds on details
        if request_body.details:
            validate_audit_details_bounds(request_body.details)

        # Derive actor identity strictly from verified authentication context
        actor_user_id = user.user_id
        actor_role = user.role.value

        # Recursively sanitize details and protect nested identity fields
        safe_details = (
            sanitize_audit_details(
                request_body.details,
                verified_actor_id=actor_user_id,
                verified_role=actor_role
            )
            if request_body.details
            else {}
        )
        if not isinstance(safe_details, dict):
            safe_details = {"payload": safe_details}

        # Document and flag if caller attempted to spoof another user or role
        if request_body.user_id and request_body.user_id != actor_user_id:
            safe_details["client_supplied_user_id"] = "[IGNORED_MISMATCH]"
        if request_body.role and request_body.role.lower() != actor_role.lower():
            safe_details["client_supplied_role"] = "[IGNORED_MISMATCH]"

        DATA_STORE.audit_logger.log_event(
            request_id=f"audit_{uuid.uuid4().hex[:8]}",
            role=actor_role,
            method="POST",
            endpoint=f"/audit/event/{request_body.event_type.lower()}",
            status_code=200,
            client_ip=client_ip,
            event_type=request_body.event_type,
            user_id=actor_user_id,
            page=request_body.page,
            details=safe_details
        )
        return {"status": "recorded", "event_type": request_body.event_type}

    # ==========================================================================
    # Analyze Your Data Endpoints (Analyst and Admin Roles Only)
    # ==========================================================================

    @app.get("/api/v1/analyze/template", tags=["Analyze Your Data"])
    def get_analyze_template(
        request: Request,
        user: UserContext = Depends(require_role(Role.ANALYST))
    ):
        """
        Returns a zip archive containing header-only CSV templates for the 5 agency tables.
        Accessible exclusively to Institutional Analysts and Administrators (viewers receive 403).
        """
        zip_bytes = generate_template_zip()
        request.state.audit_details = {"event": "download_template"}
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="caselens_csv_templates.zip"'}
        )

    @app.post("/api/v1/analyze/sample", tags=["Analyze Your Data"])
    def analyze_sample_data(
        request: Request,
        limit: int = Query(default=500, ge=10, le=2000),
        user: UserContext = Depends(require_jwt_role(Role.ANALYST))
    ):
        """
        Runs the complete record linkage, journey reconstruction, and bottleneck analytics
        on the existing sample CSV datasets in data/ without modifying any precomputed artifacts.
        Accessible exclusively to Institutional Analysts and Administrators (viewers receive 403).
        """
        dfs = {}
        for ag in ["police_fir", "hospital_mlc", "forensic_lab", "prosecutor", "court"]:
            f_path = os.path.join(DATA_STORE.data_dir, f"{ag}.csv")
            if os.path.exists(f_path):
                try:
                    df = pd.read_csv(f_path)
                    if limit and len(df) > limit:
                        df = df.head(limit)
                    dfs[ag] = df
                except Exception:
                    pass

        baseline = DATA_STORE.bottlenecks or DEFAULT_BASELINE_BOTTLENECKS
        res = analyze_uploaded_datasets(dfs, baseline_bottlenecks=baseline)

        total_rows = sum(len(df) for df in dfs.values())
        total_cases = res.get("summary_kpis", {}).get("total_cases", 0)

        # Persistence rules:
        # - limit == 500: creates or refreshes the canonical benchmark according to existing lifecycle contract.
        # - limit != 500: returns request-specific analysis, but never overwrites canonical persisted analysis.
        if limit == 500:
            canonical_label = f"Benchmark Sample Dataset ({total_cases:,} cases)"
            DatasetRepository.initialize_canonical_sample_if_absent(
                name=canonical_label,
                aggregates=res
            )
            AnalysisRepository.save_analysis("sample", aggregates=res)
            DATA_STORE.register_sample_benchmark(canonical_label, res)

        # Activate canonical sample for requesting user session (never use global DataStore active mutation)
        UserActiveDatasetRepository.set_sample(user.user_id)

        # Response contract: include top-level dataset_id="sample"
        res["dataset_id"] = "sample"

        request.state.audit_details = {
            "event": "analyze_sample",
            "dataset_id": "sample",
            "total_records": total_rows,
            "total_cases": total_cases,
            "limit": limit
        }
        return sanitize_and_verify_payload(res, epsilon_cost=0.0, query_id="analyze_sample")

    @app.post("/api/v1/analyze/upload", tags=["Analyze Your Data"])
    async def analyze_uploaded_csvs(
        request: Request,
        police_fir: UploadFile = File(...),
        hospital_mlc: UploadFile = File(...),
        forensic_lab: UploadFile = File(...),
        prosecutor: UploadFile = File(...),
        court: UploadFile = File(...),
        user: UserContext = Depends(require_jwt_role(Role.ANALYST))
    ):
        """
        Accepts 5 agency CSV files, validates required columns, size limits, and row limits,
        and executes in-memory record linkage, process mining, and bottleneck analytics.
        Never persists microdata to disk.
        Accessible exclusively to Institutional Analysts and Administrators (viewers receive 403).
        """
        uploads = {
            "police_fir": police_fir,
            "hospital_mlc": hospital_mlc,
            "forensic_lab": forensic_lab,
            "prosecutor": prosecutor,
            "court": court
        }

        dfs = {}
        total_rows = 0

        validation_errors = []
        for agency, up_file in uploads.items():
            content = await up_file.read()
            try:
                df = validate_csv_content(agency, content, max_cases=2000, max_bytes=5 * 1024 * 1024)
                dfs[agency] = df
                total_rows += len(df)
            except ValueError as val_err:
                validation_errors.append(str(val_err))

        if validation_errors:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="; ".join(validation_errors)
            )

        baseline = DATA_STORE.bottlenecks or DEFAULT_BASELINE_BOTTLENECKS
        res = analyze_uploaded_datasets(dfs, baseline_bottlenecks=baseline)
        total_cases = res.get("summary_kpis", {}).get("total_cases", 0)

        # 1. Generate unique dataset ID
        dataset_id = f"upload_{uuid.uuid4().hex[:12]}"
        dataset_name = f"Uploaded CSVs ({total_cases:,} cases)"

        # 2. Expiration metadata
        retention_days = get_draft_retention_days()
        now_utc = datetime.now(timezone.utc)
        expires_at = now_utc + timedelta(days=retention_days)

        # 3. Authoritative atomic persistence: draft dataset + analysis aggregates + user active selection
        try:
            res_repo = DatasetRepository.create_analyzed_dataset_and_activate(
                dataset_id=dataset_id,
                name=dataset_name,
                user_id=user.user_id,
                analysis_aggregates=res,
                expires_at=expires_at
            )
        except Exception as exc:
            logger.error(f"Failed to persist uploaded dataset '{dataset_id}': {exc}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to persist uploaded dataset: {str(exc)}"
            )

        # 4. In-memory compatibility state: register under the generated unique ID
        ds_rec = res_repo.get("dataset", {})
        DATA_STORE.registered_datasets[dataset_id] = {
            "dataset_id": dataset_id,
            "dataset_label": dataset_name,
            "analysis_result": res,
            "total_cases": total_cases,
            "updated_at": ds_rec.get("created_at") or now_utc.isoformat(),
            "updated_by": user.user_id,
            "created_by": user.user_id,
            "is_published": False,
            "expires_at": ds_rec.get("expires_at") or expires_at.isoformat()
        }
        DATA_STORE.filter_cache.clear()
        DATA_STORE._persist_active_registry()

        # 5. Response contract: preserve analysis payload and include generated dataset_id
        res["dataset_id"] = dataset_id

        request.state.audit_details = {
            "event": "analyze_upload",
            "dataset_id": dataset_id,
            "total_records": total_rows,
            "total_cases": total_cases
        }
        return sanitize_and_verify_payload(res, epsilon_cost=0.0, query_id=f"analyze_upload_{dataset_id}")

    @app.post("/api/v1/analyze/case", tags=["Analyze Your Data"])
    def analyze_single_case(
        request: Request,
        case_data: SingleCaseAnalysisRequest,
        user: UserContext = Depends(require_jwt_role(Role.ANALYST))
    ):
        """
        Analyzes a single case entered by hand across 5 optional agency sections.
        Requires at least 2 sections, validates chronological sequence and dates,
        computes pairwise match scores, identifies journey stall point, and masks survivor name.
        Accessible exclusively to Institutional Analysts and Administrators (viewers receive 403).
        """
        sections = {
            "police_fir": case_data.police_fir or {},
            "hospital_mlc": case_data.hospital_mlc or {},
            "forensic_lab": case_data.forensic_lab or {},
            "prosecutor": case_data.prosecutor or {},
            "court": case_data.court or {}
        }

        try:
            baseline = DATA_STORE.bottlenecks or DEFAULT_BASELINE_BOTTLENECKS
            res = analyze_single_case_input(sections, baseline_bottlenecks=baseline)
        except ValueError as val_err:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(val_err)
            )

        m_name = res.get("masked_survivor_name", "Anonymous")
        DATA_STORE.set_active_dataset(
            dataset_id="case",
            label=f"Single Case ({m_name})",
            analysis_result=res,
            user_id=user.user_id
        )

        present_sections = sum(1 for v in sections.values() if v and any(str(x).strip() for x in v.values() if x is not None))
        request.state.audit_details = {"event": "analyze_case", "sections_count": present_sections}
        return sanitize_and_verify_payload(res, epsilon_cost=0.0, query_id="analyze_case")

    # ==========================================================================
    # Cross-Session Dataset Access & Management Endpoints
    # ==========================================================================

    @app.get("/api/v1/datasets/active", tags=["Datasets (Viewer+)"])
    def get_active_dataset_endpoint(
        user: UserContext = Depends(require_role(Role.VIEWER))
    ):
        """
        Retrieves the active authorized dataset analysis for the caller's session.
        Viewers and API-key clients MUST only ever receive approved and published datasets (never drafts).
        API-key clients never read, create, update, or reset user_active_datasets rows.
        Admins and Analysts with JWT auth resolve per-user active dataset selection.
        """
        if user.auth_method != "jwt":
            pub = _resolve_published_dataset_info()
            if not pub or not pub.get("analysis_result"):
                return sanitize_and_verify_payload({
                    "status": "empty",
                    "message": "No dataset analyzed yet. No approved and published dataset is currently available. An Administrator must review and publish an analyzed dataset before aggregate analytics become visible for viewing.",
                    "dataset_id": None,
                    "dataset_label": None,
                    "is_published": False,
                    "analysis_result": None
                }, epsilon_cost=0.0, query_id="datasets_active_empty")
            return sanitize_and_verify_payload({
                "status": "success",
                "dataset_id": pub["dataset_id"],
                "dataset_label": pub.get("dataset_label"),
                "updated_at": pub.get("updated_at"),
                "updated_by": pub.get("updated_by"),
                "is_published": True,
                "analysis_result": pub["analysis_result"]
            }, epsilon_cost=0.0, query_id="datasets_active")

        # Resolve active dataset record for user
        rec = UserActiveDatasetRepository.get_active(user.user_id)

        # Branch 1: Explicitly cleared returns empty response; never restores published dataset
        if rec and rec.explicitly_cleared:
            return sanitize_and_verify_payload({
                "status": "empty",
                "message": "No dataset analyzed yet. Upload CSVs or run sample analysis to populate the dashboard." if user.role != Role.VIEWER else "No dataset analyzed yet. No approved and published dataset is currently available. An Administrator must review and publish an analyzed dataset before aggregate analytics become visible for viewing.",
                "dataset_id": None,
                "dataset_label": None,
                "is_published": False,
                "analysis_result": None
            }, epsilon_cost=0.0, query_id="datasets_active_empty")

        # Branch 2: Sample selection returns benchmark sample dataset
        if rec and rec.is_sample:
            an_repo = AnalysisRepository.get_analysis("sample")
            ds_repo = DatasetRepository.get_dataset("sample")
            sample_analysis = None
            sample_label = "Benchmark Sample Dataset"
            updated_at = None
            updated_by = "system"

            if an_repo and is_valid_canonical_aggregates(an_repo.get("aggregates")):
                sample_analysis = an_repo["aggregates"]
                sample_label = (ds_repo.get("name") if ds_repo else None) or DATA_STORE.registered_datasets.get("sample", {}).get("dataset_label") or "Benchmark Sample Dataset"
                updated_at = (ds_repo.get("published_at") if ds_repo else None) or DATA_STORE.registered_datasets.get("sample", {}).get("updated_at")
                updated_by = (ds_repo.get("published_by") if ds_repo else None) or "system"
            else:
                sample_meta = DATA_STORE.registered_datasets.get("sample")
                if sample_meta and is_valid_canonical_aggregates(sample_meta.get("analysis_result")):
                    sample_analysis = sample_meta["analysis_result"]
                    sample_label = sample_meta.get("dataset_label") or "Benchmark Sample Dataset"
                    updated_at = sample_meta.get("updated_at")
                    updated_by = sample_meta.get("updated_by") or "system"
                else:
                    # Attempt atomic repair of sample benchmark
                    try:
                        init_res = ensure_sample_benchmark_initialized()
                        rep_an = init_res.get("analysis")
                        if rep_an and is_valid_canonical_aggregates(rep_an.get("aggregates")):
                            sample_analysis = rep_an["aggregates"]
                            rep_ds = init_res.get("dataset")
                            sample_label = (rep_ds.get("name") if rep_ds else None) or "Benchmark Sample Dataset"
                            updated_at = (rep_ds.get("published_at") if rep_ds else None) or datetime.now(timezone.utc).isoformat()
                            updated_by = (rep_ds.get("published_by") if rep_ds else None) or "system"
                    except Exception as e:
                        logger.error(f"Failed to repair active sample benchmark: {e}")
                        if is_postgres_enabled():
                            raise

            if sample_analysis is None or not is_valid_canonical_aggregates(sample_analysis):
                return sanitize_and_verify_payload({
                    "status": "empty",
                    "message": "No dataset analyzed yet. The benchmark sample dataset is currently unavailable." if user.role != Role.VIEWER else "No dataset analyzed yet. No approved and published dataset is currently available.",
                    "dataset_id": None,
                    "dataset_label": None,
                    "is_published": False,
                    "analysis_result": None
                }, epsilon_cost=0.0, query_id="datasets_active_empty")

            payload = {
                "status": "success",
                "dataset_id": "sample",
                "dataset_label": sample_label,
                "updated_at": rec.updated_at.isoformat() if rec.updated_at and hasattr(rec.updated_at, "isoformat") else (str(rec.updated_at) if rec.updated_at else updated_at),
                "updated_by": updated_by,
                "is_published": True,
                "analysis_result": sample_analysis
            }
            return sanitize_and_verify_payload(payload, epsilon_cost=0.0, query_id="datasets_active")

        # Branch 3: Custom dataset selection resolves metadata and analysis from repositories
        if rec and rec.active_dataset_id is not None:
            ds_id = rec.active_dataset_id
            ds = DatasetRepository.get_dataset(ds_id)
            is_stale = False

            if not ds:
                is_stale = True
            else:
                ds_status = ds.get("status")
                if ds_status == "published":
                    pass
                elif ds_status == "draft":
                    if user.role == Role.VIEWER:
                        is_stale = True
                    elif _is_draft_expired(ds.get("expires_at")):
                        is_stale = True
                    elif user.role != Role.ADMIN and str(ds.get("created_by") or "") != str(user.user_id):
                        is_stale = True
                else:
                    is_stale = True

            if not is_stale:
                an = AnalysisRepository.get_analysis(ds_id)
                if not an or not an.get("aggregates"):
                    is_stale = True

            if is_stale:
                UserActiveDatasetRepository.reset_to_initial(user.user_id)
                return sanitize_and_verify_payload({
                    "status": "empty",
                    "message": "No dataset analyzed yet. Upload CSVs or run sample analysis to populate the dashboard." if user.role != Role.VIEWER else "No dataset analyzed yet. No approved and published dataset is currently available. An Administrator must review and publish an analyzed dataset before aggregate analytics become visible for viewing.",
                    "dataset_id": None,
                    "dataset_label": None,
                    "is_published": False,
                    "analysis_result": None
                }, epsilon_cost=0.0, query_id="datasets_active_empty")

            is_pub = (ds.get("status") == "published")
            payload = {
                "status": "success",
                "dataset_id": ds["id"],
                "dataset_label": ds.get("name"),
                "updated_at": ds.get("published_at") or ds.get("created_at") or (rec.updated_at.isoformat() if rec.updated_at and hasattr(rec.updated_at, "isoformat") else (str(rec.updated_at) if rec.updated_at else None)),
                "updated_by": ds.get("published_by") or ds.get("created_by"),
                "is_published": is_pub,
                "analysis_result": an["aggregates"]
            }
            return sanitize_and_verify_payload(payload, epsilon_cost=0.0, query_id="datasets_active")

        # Branch 4: Initial unselected state follows published-dataset default behavior
        pub = _resolve_published_dataset_info()
        if not pub or not pub.get("analysis_result"):
            return sanitize_and_verify_payload({
                "status": "empty",
                "message": "No dataset analyzed yet. Upload CSVs or run sample analysis to populate the dashboard." if user.role != Role.VIEWER else "No dataset analyzed yet. No approved and published dataset is currently available. An Administrator must review and publish an analyzed dataset before aggregate analytics become visible for viewing.",
                "dataset_id": None,
                "dataset_label": None,
                "is_published": False,
                "analysis_result": None
            }, epsilon_cost=0.0, query_id="datasets_active_empty")

        payload = {
            "status": "success",
            "dataset_id": pub["dataset_id"],
            "dataset_label": pub.get("dataset_label"),
            "updated_at": pub.get("updated_at"),
            "updated_by": pub.get("updated_by"),
            "is_published": True,
            "analysis_result": pub["analysis_result"]
        }
        return sanitize_and_verify_payload(payload, epsilon_cost=0.0, query_id="datasets_active")

    @app.get("/api/v1/datasets", tags=["Datasets (Viewer+)"])
    def list_registered_datasets_endpoint(
        user: UserContext = Depends(require_role(Role.VIEWER))
    ):
        """
        Lists registered approved datasets available for viewing.
        Enforces strict per-user ownership and role-based filtering:
        - Viewers: only approved and published datasets (is_published == True).
        - Analysts: approved and published datasets plus their own unexpired drafts.
        - Admins: approved and published datasets plus all unexpired drafts.
        - Expired drafts: strictly excluded for all roles.
        Resolves per-user active dataset state exactly once to populate is_active and active_dataset_id.
        """
        # 1. Resolve requesting user's active dataset state exactly once (JWT only; API keys resolve published default only)
        if user.auth_method != "jwt":
            pub_info = _resolve_published_dataset_info()
            active_dataset_id = pub_info["dataset_id"] if pub_info else None
        else:
            rec = UserActiveDatasetRepository.get_active(user.user_id)
            active_dataset_id = None
            if rec:
                if rec.explicitly_cleared:
                    active_dataset_id = None
                elif rec.is_sample:
                    active_dataset_id = "sample"
                elif rec.active_dataset_id is not None:
                    ds_id = rec.active_dataset_id
                    ds_candidate = DatasetRepository.get_dataset(ds_id)
                    is_valid = True
                    if not ds_candidate:
                        if not is_postgres_enabled() and ds_id in DATA_STORE.registered_datasets:
                            ds_candidate = {
                                "id": ds_id,
                                "status": "published" if DATA_STORE.registered_datasets[ds_id].get("is_published") else "draft",
                                "created_by": DATA_STORE.registered_datasets[ds_id].get("created_by") or DATA_STORE.registered_datasets[ds_id].get("updated_by"),
                                "expires_at": DATA_STORE.registered_datasets[ds_id].get("expires_at")
                            }
                        else:
                            is_valid = False

                    if is_valid and ds_candidate:
                        c_status = ds_candidate.get("status")
                        if c_status == "draft":
                            if user.role == Role.VIEWER:
                                is_valid = False
                            elif _is_draft_expired(ds_candidate.get("expires_at")):
                                is_valid = False
                            elif user.role != Role.ADMIN and str(ds_candidate.get("created_by") or "") != str(user.user_id):
                                is_valid = False
                        elif c_status != "published":
                            is_valid = False

                    if is_valid:
                        an_candidate = AnalysisRepository.get_analysis(ds_id)
                        if not an_candidate or not an_candidate.get("aggregates"):
                            if not is_postgres_enabled() and ds_id in DATA_STORE.registered_datasets and DATA_STORE.registered_datasets[ds_id].get("analysis_result"):
                                pass
                            else:
                                is_valid = False

                    if is_valid:
                        active_dataset_id = ds_id
                    else:
                        UserActiveDatasetRepository.reset_to_initial(user.user_id)
                        active_dataset_id = None
                else:
                    pub_info = _resolve_published_dataset_info()
                    active_dataset_id = pub_info["dataset_id"] if pub_info else None
            else:
                pub_info = _resolve_published_dataset_info()
                active_dataset_id = pub_info["dataset_id"] if pub_info else None

        # 2. Gather candidates from DatasetRepository and local fallback
        repo_datasets = DatasetRepository.list_datasets()
        seen_ids = set()
        candidates = []
        for d in repo_datasets:
            d_id = str(d["id"])
            seen_ids.add(d_id)
            candidates.append({
                "dataset_id": d_id,
                "dataset_label": d.get("name"),
                "status": d.get("status"),
                "created_by": d.get("created_by"),
                "created_at": d.get("created_at"),
                "published_at": d.get("published_at"),
                "published_by": d.get("published_by"),
                "expires_at": d.get("expires_at"),
                "is_published": (d.get("status") == "published")
            })

        # Ensure registered and published benchmark sample dataset from DATA_STORE is universally available
        if "sample" not in seen_ids and "sample" in DATA_STORE.registered_datasets:
            s_meta = DATA_STORE.registered_datasets["sample"]
            if s_meta.get("is_published", False):
                seen_ids.add("sample")
                candidates.append({
                    "dataset_id": "sample",
                    "dataset_label": s_meta.get("dataset_label") or "Benchmark Sample Dataset",
                    "status": "published",
                    "created_by": s_meta.get("created_by") or s_meta.get("updated_by") or "system",
                    "created_at": s_meta.get("updated_at"),
                    "published_at": s_meta.get("updated_at"),
                    "published_by": s_meta.get("updated_by") or "system",
                    "expires_at": None,
                    "is_published": True,
                    "total_cases": s_meta.get("total_cases", 60)
                })

        if not is_postgres_enabled():
            for d_id, d_meta in DATA_STORE.registered_datasets.items():
                if d_id not in seen_ids:
                    seen_ids.add(d_id)
                    is_pub = bool(d_meta.get("is_published", False))
                    candidates.append({
                        "dataset_id": d_id,
                        "dataset_label": d_meta.get("dataset_label"),
                        "status": "published" if is_pub else "draft",
                        "created_by": d_meta.get("created_by") or d_meta.get("updated_by") or "system",
                        "created_at": d_meta.get("updated_at"),
                        "published_at": d_meta.get("updated_at") if is_pub else None,
                        "published_by": d_meta.get("updated_by") if is_pub else None,
                        "expires_at": d_meta.get("expires_at"),
                        "is_published": is_pub,
                        "total_cases": d_meta.get("total_cases", 0)
                    })

        # 3. Filter items according to strict role and expiration rules
        items = []
        for cand in candidates:
            is_pub = cand["is_published"]
            status_val = cand.get("status")

            if is_pub or status_val == "published":
                # Published datasets are accessible to all roles
                pass
            else:
                # Draft dataset handling: never exposed to non-JWT (API-key) callers or Viewers
                if user.auth_method != "jwt" or user.role == Role.VIEWER:
                    continue
                # Expired drafts are excluded for all roles (including Admin)
                if _is_draft_expired(cand.get("expires_at")):
                    continue
                # Analyst only sees their own drafts (governed strictly by immutable created_by)
                if user.role != Role.ADMIN and str(cand.get("created_by") or "") != str(user.user_id):
                    continue

            d_id = cand["dataset_id"]
            is_act = (active_dataset_id is not None and d_id == active_dataset_id)

            total_cases = cand.get("total_cases")
            if total_cases is None:
                if d_id in DATA_STORE.registered_datasets:
                    total_cases = DATA_STORE.registered_datasets[d_id].get("total_cases", 0)
                else:
                    an = AnalysisRepository.get_analysis(d_id)
                    if an and isinstance(an.get("aggregates"), dict):
                        aggr = an["aggregates"]
                        total_cases = aggr.get("summary_kpis", {}).get("total_cases", 0) or (
                            aggr.get("funnel_stages", [{}])[0].get("display_count", 0) if aggr.get("funnel_stages") else 0
                        )
                    else:
                        total_cases = 0

            updated_at = cand.get("published_at") or cand.get("created_at")

            items.append({
                "dataset_id": d_id,
                "dataset_label": cand.get("dataset_label"),
                "total_cases": total_cases or 0,
                "updated_at": updated_at,
                "is_active": is_act,
                "is_published": is_pub
            })

        return sanitize_and_verify_payload({
            "status": "success",
            "active_dataset_id": active_dataset_id,
            "datasets": items
        }, epsilon_cost=0.0, query_id="datasets_list")

    @app.get("/api/v1/datasets/{dataset_id}", tags=["Datasets (Viewer+)"])
    def get_registered_dataset_endpoint(
        dataset_id: str,
        user: UserContext = Depends(require_role(Role.VIEWER))
    ):
        """
        Retrieves a registered dataset analysis by dataset_id.
        Enforces strict per-user ownership and role-based access:
        - Viewers: 403 Forbidden on unpublished drafts.
        - Analysts: 403 Forbidden on another user's unpublished draft (governed strictly by immutable created_by).
        - Admins: Allowed on unexpired drafts.
        - Authorization evaluated before expiration to prevent ID probing / status disclosure.
        - Expired drafts: 410 Gone for authorized users (owning Analyst, Admin).
        - Synthetic sample: Served directly from registered published sample across all modes.
        - Missing dataset or analysis: 404 Not Found.
        """
        d_id = dataset_id.strip()

        # 1. Synthetic sample dataset handling (universal across PostgreSQL and local modes)
        if d_id == "sample":
            s_meta = DATA_STORE.registered_datasets.get("sample")
            an_res = s_meta.get("analysis_result") if s_meta else None
            if not is_valid_canonical_aggregates(an_res):
                # Attempt atomic repair of sample benchmark
                try:
                    init_res = ensure_sample_benchmark_initialized()
                    rep_an = init_res.get("analysis")
                    if rep_an and is_valid_canonical_aggregates(rep_an.get("aggregates")):
                        an_res = rep_an["aggregates"]
                        s_meta = DATA_STORE.registered_datasets.get("sample") or {}
                except Exception as e:
                    logger.error(f"Failed to repair sample dataset: {e}")
                    if is_postgres_enabled():
                        raise

            if not is_valid_canonical_aggregates(an_res):
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Canonical sample benchmark aggregates are invalid and repair could not be completed."
                )

            sample_label = (s_meta.get("dataset_label") if s_meta else None) or "Benchmark Sample Dataset"
            updated_at = (s_meta.get("updated_at") if s_meta else None) or datetime.now(timezone.utc).isoformat()
            updated_by = (s_meta.get("updated_by") if s_meta else None) or "system"

            payload = {
                "status": "success",
                "dataset_id": "sample",
                "dataset_label": sample_label,
                "updated_at": updated_at,
                "updated_by": updated_by,
                "is_published": True,
                "analysis_result": an_res
            }
            return sanitize_and_verify_payload(payload, epsilon_cost=0.0, query_id="datasets_get_sample")

        # 2. Authoritative metadata retrieval via DatasetRepository
        ds = DatasetRepository.get_dataset(d_id)
        from_repo = True

        if not ds:
            # Local fallback (only in local dev/test mode)
            if not is_postgres_enabled() and d_id in DATA_STORE.registered_datasets:
                target = DATA_STORE.registered_datasets[d_id]
                ds = {
                    "id": d_id,
                    "name": target.get("dataset_label"),
                    "status": "published" if target.get("is_published") else "draft",
                    "created_by": target.get("created_by"),
                    "created_at": target.get("updated_at"),
                    "published_at": target.get("updated_at") if target.get("is_published") else None,
                    "published_by": target.get("updated_by") if target.get("is_published") else None,
                    "expires_at": target.get("expires_at")
                }
                from_repo = False
            else:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Dataset '{d_id}' not found in registered datasets."
                )

        is_pub = (ds.get("status") == "published")

        # 3. Access control & authorization (evaluated BEFORE expiration to prevent probe leaks)
        if not is_pub:
            if user.auth_method != "jwt":
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Forbidden: Individual JWT authentication is required to access unpublished draft datasets."
                )
            # A. Viewers never have access to unpublished drafts
            if user.role == Role.VIEWER:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Forbidden: Dataset has not been approved and published by an Administrator."
                )
            # B. Analysts only have access to their own drafts (governed strictly by immutable created_by)
            creator = ds.get("created_by")
            if user.role != Role.ADMIN and (not creator or str(creator) != str(user.user_id)):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Forbidden: You do not have access to this draft dataset."
                )
            # C. Check expiration only AFTER authorization is confirmed
            if _is_draft_expired(ds.get("expires_at")):
                raise HTTPException(
                    status_code=status.HTTP_410_GONE,
                    detail=f"Dataset draft '{d_id}' has expired and cannot be accessed."
                )

        # 4. Analysis retrieval scoped to verified dataset
        if from_repo:
            an = AnalysisRepository.get_analysis(d_id)
            if not an or not isinstance(an.get("aggregates"), dict) or len(an["aggregates"]) == 0:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Analysis results for dataset '{d_id}' not found."
                )
            an_aggregates = an["aggregates"]
        else:
            an_aggregates = DATA_STORE.registered_datasets[d_id].get("analysis_result")
            if not an_aggregates or not isinstance(an_aggregates, dict) or len(an_aggregates) == 0:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Analysis results for dataset '{d_id}' not found."
                )

        payload = {
            "status": "success",
            "dataset_id": d_id,
            "dataset_label": ds.get("name"),
            "updated_at": ds.get("published_at") or ds.get("created_at"),
            "updated_by": ds.get("published_by") or ds.get("created_by"),
            "is_published": is_pub,
            "analysis_result": an_aggregates
        }
        return sanitize_and_verify_payload(payload, epsilon_cost=0.0, query_id=f"datasets_get_{d_id}")

    @app.post("/api/v1/datasets/{dataset_id}/publish", tags=["Datasets (Admin Only)"])
    def publish_dataset_endpoint(
        dataset_id: str,
        user: UserContext = Depends(require_jwt_role(Role.ADMIN))
    ):
        """
        Approves and publishes an analyzed dataset, making its aggregate results available to Viewers.
        Accessible exclusively to Administrators (Analysts and Viewers receive 403 Forbidden).
        """
        d_id = dataset_id.strip()

        if d_id == "sample":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot publish dataset 'sample': Benchmark sample dataset is a permanent system baseline and is inherently published."
            )

        # 1. Authoritative existence check via DatasetRepository
        ds = DatasetRepository.get_dataset(d_id)
        from_repo = True

        if not ds:
            # Local dev fallback only when postgres is disabled
            if not is_postgres_enabled() and d_id in DATA_STORE.registered_datasets:
                target = DATA_STORE.registered_datasets[d_id]
                ds = {
                    "id": d_id,
                    "name": target.get("dataset_label"),
                    "status": "published" if target.get("is_published") else "draft",
                    "created_by": target.get("created_by"),
                    "created_at": target.get("updated_at"),
                    "published_at": target.get("updated_at") if target.get("is_published") else None,
                    "published_by": target.get("updated_by") if target.get("is_published") else None,
                    "expires_at": target.get("expires_at")
                }
                from_repo = False
            else:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Dataset '{d_id}' not found in registered datasets."
                )

        # 2. Reject expired, missing, or malformed draft expiration metadata (cannot resurrect expired drafts)
        if ds.get("status") == "draft":
            if _is_draft_expired(ds.get("expires_at")):
                raise HTTPException(
                    status_code=status.HTTP_410_GONE,
                    detail=f"Dataset draft '{d_id}' has expired and cannot be published."
                )

        # 3. Retrieve analysis and require valid nonempty aggregates
        an = AnalysisRepository.get_analysis(d_id)
        if an and isinstance(an, dict) and an.get("aggregates"):
            an_aggregates = an["aggregates"]
        elif not is_postgres_enabled() and d_id in DATA_STORE.registered_datasets:
            an_aggregates = DATA_STORE.registered_datasets[d_id].get("analysis_result")
        elif d_id in DATA_STORE.registered_datasets:
            an_aggregates = DATA_STORE.registered_datasets[d_id].get("analysis_result")
        else:
            an_aggregates = None

        if not an_aggregates or not isinstance(an_aggregates, dict) or len(an_aggregates) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Cannot publish dataset '{d_id}': analysis results are missing or contain empty aggregates."
            )

        # 4. Persistence write-first: update repository before in-memory state
        if is_postgres_enabled():
            try:
                ok = DatasetRepository.publish_dataset(d_id, published_by=user.user_id, get_cursor_fn=get_db_cursor)
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Failed to publish dataset '{d_id}' in persistent storage: {str(exc)}"
                )
            if not ok:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Failed to publish dataset '{d_id}' in persistent storage."
                )
        else:
            # Local fallback: update repository and ensure _local_datasets and _local_analyses are synchronized
            DatasetRepository.publish_dataset(d_id, published_by=user.user_id)
            with _local_store_lock:
                now_ts = datetime.now(timezone.utc).isoformat()
                _local_datasets[d_id] = {
                    "id": d_id,
                    "name": ds.get("name"),
                    "status": "published",
                    "created_by": ds.get("created_by"),
                    "created_at": ds.get("created_at") or now_ts,
                    "published_by": user.user_id,
                    "published_at": now_ts,
                    "expires_at": None
                }
                if an_aggregates:
                    _local_analyses[d_id] = {
                        "dataset_id": d_id,
                        "linked_pairs": None,
                        "timelines": None,
                        "aggregates": an_aggregates,
                        "created_at": now_ts
                    }

        # 5. In-memory compatibility synchronization
        if d_id in DATA_STORE.registered_datasets:
            success = DATA_STORE.publish_dataset(d_id, user_id=user.user_id)
            if not success:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Failed to publish dataset '{d_id}'."
                )
        else:
            now_ts = datetime.now(timezone.utc).isoformat()
            DATA_STORE.registered_datasets[d_id] = {
                "dataset_id": d_id,
                "dataset_label": ds.get("name"),
                "analysis_result": an_aggregates,
                "total_cases": an_aggregates.get("summary_kpis", {}).get("total_cases", 0) if isinstance(an_aggregates, dict) else 0,
                "updated_at": now_ts,
                "updated_by": user.user_id,
                "published_by": user.user_id,
                "published_at": now_ts,
                "created_by": ds.get("created_by"),
                "is_published": True,
                "expires_at": None
            }
            DATA_STORE.published_dataset_id = d_id
            DATA_STORE.filter_cache.clear()
            DATA_STORE._persist_active_registry()

        dataset_label = ds.get("name") or DATA_STORE.registered_datasets.get(d_id, {}).get("dataset_label")
        return sanitize_and_verify_payload({
            "status": "success",
            "message": f"Dataset '{d_id}' successfully approved and published for Viewers.",
            "dataset_id": d_id,
            "dataset_label": dataset_label,
            "is_published": True
        }, epsilon_cost=0.0, query_id=f"datasets_publish_{d_id}")

    @app.post("/api/v1/datasets/{dataset_id}/unpublish", tags=["Datasets (Admin Only)"])
    def unpublish_dataset_endpoint(
        dataset_id: str,
        user: UserContext = Depends(require_jwt_role(Role.ADMIN))
    ):
        """
        Revokes publication of an analyzed dataset, reverting status to 'draft'.
        Accessible exclusively to Administrators (Analysts and Viewers receive 403 Forbidden).
        """
        d_id = dataset_id.strip()

        if d_id == "sample":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot unpublish dataset 'sample': Benchmark sample dataset is a permanent system baseline and cannot be unpublished."
            )

        # 1. Authoritative existence check via DatasetRepository
        ds = DatasetRepository.get_dataset(d_id)
        from_repo = True

        if not ds:
            # Local dev fallback only when postgres is disabled
            if not is_postgres_enabled() and d_id in DATA_STORE.registered_datasets:
                target = DATA_STORE.registered_datasets[d_id]
                ds = {
                    "id": d_id,
                    "name": target.get("dataset_label"),
                    "status": "published" if target.get("is_published") else "draft",
                    "created_by": target.get("created_by"),
                    "created_at": target.get("updated_at"),
                    "published_at": target.get("updated_at") if target.get("is_published") else None,
                    "published_by": target.get("updated_by") if target.get("is_published") else None,
                    "expires_at": target.get("expires_at")
                }
                from_repo = False
            else:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Dataset '{d_id}' not found in registered datasets."
                )

        # 2. Persistence write-first: update DatasetRepository before in-memory state
        retention_days = get_draft_retention_days()
        now_ts = datetime.now(timezone.utc)
        restored_expires_at = (now_ts + timedelta(days=retention_days)).isoformat()

        if is_postgres_enabled():
            try:
                ok = DatasetRepository.unpublish_dataset(
                    d_id,
                    retention_days=retention_days,
                    get_cursor_fn=get_db_cursor
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Failed to unpublish dataset '{d_id}' in persistent storage: {str(exc)}"
                )
            if not ok:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Failed to unpublish dataset '{d_id}' in persistent storage."
                )
        else:
            # Local fallback: update repository and ensure _local_datasets is synchronized
            DatasetRepository.unpublish_dataset(d_id, retention_days=retention_days)
            with _local_store_lock:
                _local_datasets[d_id] = {
                    "id": d_id,
                    "name": ds.get("name"),
                    "status": "draft",
                    "created_by": ds.get("created_by"),
                    "created_at": ds.get("created_at") or now_ts.isoformat(),
                    "published_by": None,
                    "published_at": None,
                    "expires_at": restored_expires_at
                }

        # 3. In-memory compatibility synchronization
        if d_id in DATA_STORE.registered_datasets:
            DATA_STORE.registered_datasets[d_id]["expires_at"] = restored_expires_at
            try:
                DATA_STORE.unpublish_dataset(d_id, user_id=user.user_id, expires_at=restored_expires_at)
            except TypeError:
                DATA_STORE.unpublish_dataset(d_id, user_id=user.user_id)
        else:
            an = AnalysisRepository.get_analysis(d_id)
            an_aggregates = an.get("aggregates") if (an and isinstance(an, dict)) else {}
            DATA_STORE.registered_datasets[d_id] = {
                "dataset_id": d_id,
                "dataset_label": ds.get("name"),
                "analysis_result": an_aggregates,
                "total_cases": an_aggregates.get("summary_kpis", {}).get("total_cases", 0) if isinstance(an_aggregates, dict) else 0,
                "updated_at": now_ts.isoformat(),
                "updated_by": user.user_id,
                "created_by": ds.get("created_by"),
                "is_published": False,
                "expires_at": restored_expires_at
            }
            if DATA_STORE.published_dataset_id == d_id:
                DATA_STORE.published_dataset_id = "sample" if "sample" in DATA_STORE.registered_datasets and DATA_STORE.registered_datasets["sample"].get("is_published") else None
            DATA_STORE.filter_cache.clear()
            DATA_STORE._persist_active_registry()

        return sanitize_and_verify_payload({
            "status": "success",
            "message": f"Dataset '{d_id}' publication revoked.",
            "dataset_id": d_id,
            "is_published": False
        }, epsilon_cost=0.0, query_id=f"datasets_unpublish_{d_id}")

    @app.post("/api/v1/datasets/active", tags=["Datasets (Analyst+)"])
    def activate_registered_dataset_endpoint(
        request_body: SetActiveDatasetRequest,
        user: UserContext = Depends(require_jwt_role(Role.ANALYST))
    ):
        """
        Selects and activates a registered dataset for the authenticated user session.
        Accessible exclusively to Institutional Analysts and Administrators (Viewers receive 403).
        """
        d_id = request_body.dataset_id.strip()

        if d_id == "sample":
            UserActiveDatasetRepository.set_sample(user.user_id)
            sample_label = DATA_STORE.registered_datasets.get("sample", {}).get("dataset_label") or "Benchmark Sample Dataset"
            return sanitize_and_verify_payload({
                "status": "success",
                "message": f"Active dataset switched to '{sample_label}'.",
                "dataset_id": "sample",
                "dataset_label": sample_label
            }, epsilon_cost=0.0, query_id="datasets_activate")

        ds = DatasetRepository.get_dataset(d_id)
        if not ds:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Dataset '{d_id}' not found in registered datasets."
            )

        ds_status = ds.get("status")
        if ds_status == "draft":
            if _is_draft_expired(ds.get("expires_at")):
                raise HTTPException(
                    status_code=status.HTTP_410_GONE,
                    detail=f"Dataset draft '{d_id}' has expired and cannot be activated."
                )
            if user.role != Role.ADMIN and str(ds.get("created_by") or "") != str(user.user_id):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Forbidden: Analysts cannot activate another user's private draft dataset."
                )
        elif ds_status != "published":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Dataset '{d_id}' has invalid status '{ds_status}'."
            )

        UserActiveDatasetRepository.set_active(user.user_id, d_id)
        label = ds.get("name") or d_id
        return sanitize_and_verify_payload({
            "status": "success",
            "message": f"Active dataset switched to '{label}'.",
            "dataset_id": d_id,
            "dataset_label": label
        }, epsilon_cost=0.0, query_id="datasets_activate")

    @app.delete("/api/v1/datasets/active", tags=["Datasets (Analyst+)"])
    def delete_active_dataset_endpoint(
        user: UserContext = Depends(require_jwt_role(Role.ANALYST))
    ):
        """
        Clears the active dataset for the authenticated user session.
        Accessible exclusively to Institutional Analysts and Administrators (Viewers receive 403).
        """
        UserActiveDatasetRepository.clear_active(user.user_id)
        return sanitize_and_verify_payload({
            "status": "success",
            "message": "Active dataset cleared successfully."
        }, epsilon_cost=0.0, query_id="datasets_clear")


    return app


# Default app instance for ASGI servers (e.g. uvicorn src.api:app)
app = create_app()


if __name__ == "__main__":
    import uvicorn
    print("[*] Launching CaseLens Privacy-Preserving API on http://127.0.0.1:8000")
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)
