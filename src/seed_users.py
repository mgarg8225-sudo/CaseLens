"""
src/seed_users.py - Demo User Seeding Script.

Phase A requirement:
Creates one demo user per institutional role with cryptographically RANDOM passwords
printed once to the console for demonstration/testing.
Never stores or logs plaintext passwords to files.
"""

import os
import sys
import string
import secrets
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger("caselens.seed")

from src.auth import (
    get_db,
    init_auth_db,
    hash_password,
    get_user_by_username,
    load_env_file,
    get_secret,
    is_production_mode,
    _ensure_duckdb_auth_allowed,
    VALID_ROLES
)


DEMO_USERS_CONFIG = [
    {
        "role": "admin",
        "username": "admin_demo",
        "agency": None,
        "district": None,
        "description": "System Administrator (User admin, budget reset, system audits)"
    },
    {
        "role": "police",
        "username": "police_demo",
        "agency": "police",
        "district": "D3_Rudrapur",
        "description": "Police Agency Officer (FIR records, Sec 164 statements)"
    },
    {
        "role": "hospital",
        "username": "hospital_demo",
        "agency": "hospital",
        "district": "D3_Rudrapur",
        "description": "Hospital MLC Medical Officer (Medico-legal exam reports)"
    },
    {
        "role": "forensic",
        "username": "forensic_demo",
        "agency": "forensic",
        "district": "D3_Rudrapur",
        "description": "Forensic Science Lab Scientist (DNA/biological evidence)"
    },
    {
        "role": "prosecutor",
        "username": "prosecutor_demo",
        "agency": "prosecutor",
        "district": "D3_Rudrapur",
        "description": "Public Prosecutor (Chargesheet vetting and trial prep)"
    },
    {
        "role": "court",
        "username": "court_demo",
        "agency": "court",
        "district": "D3_Rudrapur",
        "description": "District Court Registrar (Trial proceedings and verdict recording)"
    },
    {
        "role": "linkage_reviewer",
        "username": "reviewer_demo",
        "agency": None,
        "district": None,
        "description": "Record Linkage Reviewer (Splink uncertain pair queue adjudication)"
    },
    {
        "role": "auditor",
        "username": "auditor_demo",
        "agency": None,
        "district": None,
        "description": "Independent Auditor (Immutable audit trail & privacy inspection)"
    },
    {
        "role": "public_viewer",
        "username": "viewer_demo",
        "agency": None,
        "district": None,
        "description": "Public / Civil Society Viewer (Aggregates & DP funnel only)"
    }
]


def _is_duplicate_seed_error(exc: ValueError) -> bool:
    """Returns True only for AuthUserRepository.create_user() unique-violation ValueErrors."""
    return str(exc).lower().startswith("duplicate user id or username for ")


def _norm_opt_meta(val: Any) -> Optional[str]:
    if val is None:
        return None
    text = str(val).strip()
    return text or None


def _recover_raced_pg_init_user(
    repo_cls: Any,
    *,
    username: str,
    expected_role: str,
    check_metadata: bool = False,
    expected_agency: Optional[str] = None,
    expected_district: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Re-queries PostgreSQL after a concurrent 23505 create_user race in init_demo_users()
    or seed_demo_users() and accepts the record only when identity and attributes match.
    """
    raced = repo_cls.get_by_username(username, include_password_hash=False)
    if not raced:
        return None
    if str(raced.get("username", "")).strip().lower() != username.strip().lower():
        return None
    if str(raced.get("role", "")).strip().lower() != expected_role.strip().lower():
        return None
    if check_metadata:
        if _norm_opt_meta(raced.get("agency")) != _norm_opt_meta(expected_agency):
            return None
        if _norm_opt_meta(raced.get("district")) != _norm_opt_meta(expected_district):
            return None
    return raced


def _recover_raced_pg_judge_user(
    repo_cls: Any,
    *,
    judge_id: str,
    username: str,
    expected_role: str,
) -> Optional[Dict[str, Any]]:
    """
    Re-queries PostgreSQL by both ID and username after a concurrent 23505 race in
    seed_judge_users() and accepts only if both lookups identify the exact judge account.
    """
    by_id = repo_cls.get_by_id(judge_id, include_password_hash=False)
    by_name = repo_cls.get_by_username(username, include_password_hash=False)
    if not by_id or not by_name:
        return None

    id_by_id = str(by_id.get("id", "")).strip()
    id_by_name = str(by_name.get("id", "")).strip()
    if id_by_id != judge_id or id_by_name != judge_id or id_by_id != id_by_name:
        return None

    expected_uname = username.strip().lower()
    expected_role_norm = expected_role.strip().lower()
    for rec in (by_id, by_name):
        if str(rec.get("username", "")).strip().lower() != expected_uname:
            return None
        if str(rec.get("role", "")).strip().lower() != expected_role_norm:
            return None
        if rec.get("agency") != "judge":
            return None
    return by_id


def generate_secure_random_password(length: int = 14) -> str:
    """Generates a cryptographically strong random password meeting all complexity rules."""
    alphabet = string.ascii_letters + string.digits + "!@#$%^&*"
    while True:
        pwd = "".join(secrets.choice(alphabet) for _ in range(length))
        # Ensure at least one lowercase, one uppercase, one digit, and one special char
        if (any(c.islower() for c in pwd)
            and any(c.isupper() for c in pwd)
            and any(c.isdigit() for c in pwd)
            and any(c in "!@#$%^&*" for c in pwd)):
            return pwd


def seed_demo_users(
    db_path: Optional[str] = None,
    print_output: bool = False,
    only_if_missing: bool = False
) -> Dict[str, Dict[str, Any]]:
    """
    Creates or reconciles the 9 demo users with random passwords.
    - When PostgreSQL is enabled, uses AuthUserRepository exclusively, preserves all existing
      accounts/hashes/IDs/roles, and reports any identity conflicts safely.
    - In production mode, only_if_missing is strictly enforced and print_output is disabled.
    """
    from src.database import is_postgres_enabled, is_production_or_staging

    is_prod = is_production_mode() or is_production_or_staging()
    if is_prod:
        only_if_missing = True
        print_output = False

    use_pg = is_postgres_enabled()
    if use_pg:
        from src.repository import AuthUserRepository
    else:
        _ensure_duckdb_auth_allowed(db_path)
        conn = get_db(db_path)
        init_auth_db(conn)

    credentials = {}

    for cfg in DEMO_USERS_CONFIG:
        username = cfg["username"]
        role = cfg["role"]
        agency = cfg["agency"]
        district = cfg["district"]

        if use_pg:
            existing = AuthUserRepository.get_by_username(username, include_password_hash=False)
            if existing:
                if str(existing.get("role", "")).strip().lower() != role:
                    logger.error(
                        "Demo seed conflict for username '%s': existing role '%s' conflicts with '%s'.",
                        username,
                        existing.get("role"),
                        role,
                    )
                    raise RuntimeError(
                        f"Seed conflict for user '{username}': existing role conflicts with expected '{role}'."
                    )
                credentials[username] = {
                    "id": existing["id"],
                    "username": existing["username"],
                    "password": "[REDACTED]",
                    "role": existing["role"],
                    "agency": existing.get("agency"),
                    "district": existing.get("district"),
                    "description": cfg["description"],
                }
                continue

            password = generate_secure_random_password(14)
            pw_hash = hash_password(password)
            user_id = str(secrets.token_hex(16))
            try:
                created = AuthUserRepository.create_user(
                    user_id=user_id,
                    username=username,
                    password_hash=pw_hash,
                    role=role,
                    agency=agency,
                    district=district,
                    is_active=True,
                )
            except ValueError as exc:
                if not _is_duplicate_seed_error(exc):
                    raise
                raced = _recover_raced_pg_init_user(
                    AuthUserRepository,
                    username=username,
                    expected_role=role,
                    check_metadata=True,
                    expected_agency=agency,
                    expected_district=district,
                )
                if raced is not None:
                    logger.info(
                        "Concurrent demo seed detected for '%s'; accepting matching PostgreSQL account.",
                        username,
                    )
                    credentials[username] = {
                        "id": raced["id"],
                        "username": raced["username"],
                        "password": "[REDACTED]",
                        "role": raced["role"],
                        "agency": raced.get("agency"),
                        "district": raced.get("district"),
                        "description": cfg["description"],
                    }
                    continue
                logger.error("Demo seed conflict creating '%s': %s", username, type(exc).__name__)
                raise RuntimeError(f"Seed conflict while provisioning '{username}'.") from exc

            credentials[username] = {
                "id": created["id"],
                "username": created["username"],
                "password": password if not is_prod else "[REDACTED]",
                "role": created["role"],
                "agency": created.get("agency"),
                "district": created.get("district"),
                "description": cfg["description"],
            }
            continue

        existing = get_user_by_username(username, db_path=db_path)
        if only_if_missing and existing:
            credentials[username] = {
                "id": existing["id"],
                "username": username,
                "password": "[REDACTED]",
                "role": existing["role"],
                "agency": existing.get("agency"),
                "district": existing.get("district"),
                "description": cfg["description"]
            }
            continue

        # Generate a distinct random password (non-production only)
        password = generate_secure_random_password(14)
        pw_hash = hash_password(password)

        if existing:
            conn.execute(
                """
                UPDATE users
                SET password_hash = ?, role = ?, agency = ?, district = ?, is_active = TRUE, failed_attempts = 0, locked_until = NULL
                WHERE username = ?
                """,
                [pw_hash, role, agency, district, username]
            )
            user_id = existing["id"]
        else:
            user_id = str(secrets.token_hex(16))
            conn.execute(
                """
                INSERT INTO users (id, username, password_hash, role, agency, district, is_active, failed_attempts, locked_until)
                VALUES (?, ?, ?, ?, ?, ?, TRUE, 0, NULL)
                """,
                [user_id, username, pw_hash, role, agency, district]
            )

        credentials[username] = {
            "id": user_id,
            "username": username,
            "password": password,
            "role": role,
            "agency": agency,
            "district": district,
            "description": cfg["description"]
        }

    if print_output and not is_prod:
        print("\n" + "=" * 90)
        print("CASELENS - PHASE A DEMO USER SEEDING")
        print("Passwords secured in memory. Never logged or saved to disk.")
        print("=" * 90)
        print(f"{'Role':<18} | {'Username':<18} | {'Agency':<12} | {'District':<14} | {'Status'}")
        print("-" * 90)
        for u in credentials.values():
            ag_str = u['agency'] or '-'
            dist_str = u['district'] or '-'
            print(f"{u['role']:<18} | {u['username']:<18} | {ag_str:<12} | {dist_str:<14} | [CONFIGURED / GENERATED]")
        print("=" * 90 + "\n")

    return credentials


def init_demo_users(
    db_path: Optional[str] = None,
    print_output: bool = False,
    only_if_missing: bool = True
) -> Dict[str, Dict[str, Any]]:
    """
    Initializes the core users for CaseLens:
    1. viewer (role: viewer)
    2. analyst (role: analyst)
    3. admin (role: admin)

    Guarantees:
    - In production mode: only_if_missing is strictly enforced.
    - If a user exists (including inactive or locked), they are NEVER modified, overwritten, or unlocked.
    - In production mode: print_output is strictly forced to False.
    - In production mode: DEMO_*_PASSWORD variables are ignored.
    - In production mode on fresh DB: ADMIN_PASSWORD or INITIAL_ADMIN_PASSWORD is required with >= 8 chars.
      If missing, raises a RuntimeError that fails startup without leaking secrets.
    """
    from src.database import is_postgres_enabled, is_production_or_staging

    is_prod = is_production_mode() or is_production_or_staging()
    if is_prod:
        only_if_missing = True
        print_output = False

    load_env_file()
    use_pg = is_postgres_enabled()
    if use_pg:
        from src.repository import AuthUserRepository
    else:
        _ensure_duckdb_auth_allowed(db_path)
        conn = get_db(db_path)
        init_auth_db(conn)

    demo_configs = [
        {
            "username": "viewer",
            "role": "viewer",
            "prod_env_vars": ["VIEWER_PASSWORD", "INITIAL_VIEWER_PASSWORD"],
            "dev_env_vars": ["DEMO_VIEWER_PASSWORD", "VIEWER_PASSWORD"],
            "description": "Public / Civil Society Viewer (Aggregates only: Overview, Funnel, Bottlenecks, Quality, Policy Insights)"
        },
        {
            "username": "analyst",
            "role": "analyst",
            "prod_env_vars": ["ANALYST_PASSWORD", "INITIAL_ANALYST_PASSWORD"],
            "dev_env_vars": ["DEMO_ANALYST_PASSWORD", "ANALYST_PASSWORD"],
            "description": "Policy & Case Analyst (Viewer pages + Case Simulator)"
        },
        {
            "username": "admin",
            "role": "admin",
            "prod_env_vars": ["ADMIN_PASSWORD", "INITIAL_ADMIN_PASSWORD"],
            "dev_env_vars": ["DEMO_ADMIN_PASSWORD", "ADMIN_PASSWORD"],
            "description": "System Administrator (Full access + Review Queue + Security Audit Log)"
        }
    ]

    credentials = {}
    any_random_generated = False

    for cfg in demo_configs:
        username = cfg["username"]
        role = cfg["role"]

        if use_pg:
            existing = AuthUserRepository.get_by_username(username, include_password_hash=False)
            if existing:
                if str(existing.get("role", "")).strip().lower() != role:
                    logger.error(
                        "Init conflict for username '%s': existing role '%s' conflicts with '%s'.",
                        username,
                        existing.get("role"),
                        role,
                    )
                    raise RuntimeError(
                        f"Seed conflict for user '{username}': existing role conflicts with expected '{role}'."
                    )
                credentials[username] = {
                    "id": existing["id"],
                    "username": existing["username"],
                    "password": "[REDACTED]",
                    "role": existing["role"],
                    "description": cfg["description"]
                }
                continue
        else:
            existing = get_user_by_username(username, db_path=db_path)
            if only_if_missing and existing:
                credentials[username] = {
                    "id": existing["id"],
                    "username": username,
                    "password": "[REDACTED]",
                    "role": existing["role"],
                    "description": cfg["description"]
                }
                continue

        env_vars_to_check = cfg["prod_env_vars"] if is_prod else cfg["dev_env_vars"]

        pwd = None
        for ev in env_vars_to_check:
            val = get_secret(ev)
            if val and val.strip():
                pwd = val.strip()
                break

        if is_prod and not pwd:
            if role == "admin":
                raise RuntimeError(
                    "CRITICAL SECURITY CONFIGURATION ERROR: Initial admin account provisioning failed. "
                    "In production mode, 'ADMIN_PASSWORD' or 'INITIAL_ADMIN_PASSWORD' environment variable "
                    "must be configured with at least 8 characters to bootstrap the primary administrator on a fresh database."
                )
            else:
                continue

        if not pwd:
            pwd = generate_secure_random_password(14)
            any_random_generated = True

        if len(pwd) < 8:
            if is_prod and role == "admin":
                raise RuntimeError(
                    "CRITICAL SECURITY CONFIGURATION ERROR: Initial admin account provisioning failed. "
                    "In production mode, 'ADMIN_PASSWORD' or 'INITIAL_ADMIN_PASSWORD' must be at least 8 characters long."
                )
            raise ValueError(f"Password for user '{username}' must be at least 8 characters long.")

        pw_hash = hash_password(pwd)
        if use_pg:
            user_id = str(secrets.token_hex(16))
            try:
                created = AuthUserRepository.create_user(
                    user_id=user_id,
                    username=username,
                    password_hash=pw_hash,
                    role=role,
                    agency=None,
                    district=None,
                    is_active=True,
                )
            except ValueError as exc:
                if not _is_duplicate_seed_error(exc):
                    raise
                raced = _recover_raced_pg_init_user(
                    AuthUserRepository,
                    username=username,
                    expected_role=role,
                )
                if raced is not None:
                    logger.info(
                        "Concurrent init detected for '%s'; accepting matching PostgreSQL account.",
                        username,
                    )
                    credentials[username] = {
                        "id": raced["id"],
                        "username": raced["username"],
                        "password": "[REDACTED]",
                        "role": raced["role"],
                        "description": cfg["description"],
                    }
                    continue
                logger.error("Init conflict provisioning '%s': %s", username, type(exc).__name__)
                raise RuntimeError(f"Seed conflict while provisioning '{username}'.") from exc
            user_id = created["id"]
        elif existing:
            conn.execute(
                """
                UPDATE users
                SET password_hash = ?, role = ?, is_active = TRUE, failed_attempts = 0, locked_until = NULL
                WHERE username = ?
                """,
                [pw_hash, role, username]
            )
            user_id = existing["id"]
        else:
            user_id = str(secrets.token_hex(16))
            conn.execute(
                """
                INSERT INTO users (id, username, password_hash, role, agency, district, is_active, failed_attempts, locked_until)
                VALUES (?, ?, ?, ?, NULL, NULL, TRUE, 0, NULL)
                """,
                [user_id, username, pw_hash, role]
            )

        credentials[username] = {
            "id": user_id,
            "username": username,
            "password": pwd if not is_prod else "[REDACTED]",
            "role": role,
            "description": cfg["description"]
        }

    if print_output and not is_prod and any_random_generated:
        print("\n" + "=" * 90)
        print("CASELENS DEMO USERS (Generated Once in Memory - Never Hardcoded)")
        print("=" * 90)
        print(f"{'Role':<12} | {'Username':<12} | {'Status'}")
        print("-" * 90)
        for u in credentials.values():
            print(f"{u['role']:<12} | {u['username']:<12} | [CONFIGURED / GENERATED]")
        print("=" * 90 + "\n")

    return credentials




def seed_judge_users(db_path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """
    Seeds temporary one-click Judge access users if configured via environment variables:
    - JUDGE_VIEWER_USERNAME / JUDGE_VIEWER_PASSWORD -> role "viewer"
    - JUDGE_ANALYST_USERNAME / JUDGE_ANALYST_PASSWORD -> role "analyst"

    Guarantees:
    - Only seeded if BOTH username and password env vars are set and non-empty.
    - If variables are absent or empty, any previously seeded judge user is removed/deactivated,
      preventing login after the next restart without affecting non-judge/custom users.
    - Judge users are strictly assigned "viewer" or "analyst" roles (NEVER "admin").
    - Password hashing uses standard Argon2id.
    - Passwords and hashes are never printed or logged.
    """
    from src.database import is_postgres_enabled

    use_pg = is_postgres_enabled()
    if use_pg:
        from src.repository import AuthUserRepository
    else:
        _ensure_duckdb_auth_allowed(db_path)
        conn = get_db(db_path)
        init_auth_db(conn)

    judge_configs = [
        {
            "judge_id": "judge_viewer",
            "role": "viewer",
            "username_env": "JUDGE_VIEWER_USERNAME",
            "password_env": "JUDGE_VIEWER_PASSWORD",
            "description": "Hackathon Judge (Viewer - Aggregate Policy Analytics Only)"
        },
        {
            "judge_id": "judge_analyst",
            "role": "analyst",
            "username_env": "JUDGE_ANALYST_USERNAME",
            "password_env": "JUDGE_ANALYST_PASSWORD",
            "description": "Hackathon Judge (Analyst - Analysis, Case Explorer & Simulator)"
        }
    ]

    credentials = {}

    for cfg in judge_configs:
        judge_id = cfg["judge_id"]
        role = cfg["role"]  # strictly "viewer" or "analyst", NEVER "admin"
        u_var = cfg["username_env"]
        p_var = cfg["password_env"]

        # Read credentials ONLY from environment variables
        raw_u = os.environ.get(u_var)
        raw_p = os.environ.get(p_var)

        u_val = raw_u.strip() if raw_u and raw_u.strip() else None
        p_val = raw_p.strip() if raw_p and raw_p.strip() else None

        if u_val and p_val:
            # Enforce security constraints: judge can never be admin or hijack core accounts
            if u_val.lower() in ["admin", "admin_demo"]:
                logger.warning("Judge username cannot conflict with administrator. Skipping.")
                continue

            if len(p_val) < 8:
                logger.warning("Judge password for '%s' must be at least 8 characters. Skipping.", u_val)
                continue

            pw_hash = hash_password(p_val)

            if use_pg:
                existing_by_id = AuthUserRepository.get_by_id(judge_id, include_password_hash=False)
                existing_by_name = AuthUserRepository.get_by_username(u_val, include_password_hash=False)

                if existing_by_name is not None and existing_by_name["id"] != judge_id:
                    logger.error(
                        "Judge seed conflict: username '%s' already belongs to account '%s'.",
                        u_val,
                        existing_by_name["id"],
                    )
                    raise RuntimeError(
                        f"Judge seed conflict: username '{u_val}' conflicts with existing account."
                    )

                seeded_id = judge_id
                seeded_username = u_val
                seeded_role = role
                if existing_by_id is not None:
                    id_uname = str(existing_by_id.get("username", "")).strip().lower()
                    id_role = str(existing_by_id.get("role", "")).strip().lower()
                    id_agency = existing_by_id.get("agency")
                    if id_uname != u_val.lower() or id_role != role or id_agency != "judge":
                        logger.error(
                            "Judge seed conflict: account '%s' has conflicting identity/role/agency.",
                            judge_id,
                        )
                        raise RuntimeError(
                            f"Judge seed conflict: account '{judge_id}' conflicts with configured judge user."
                        )
                    if not existing_by_id.get("is_active", False):
                        AuthUserRepository.set_active_status(judge_id, True)
                else:
                    try:
                        AuthUserRepository.create_user(
                            user_id=judge_id,
                            username=u_val,
                            password_hash=pw_hash,
                            role=role,
                            agency="judge",
                            district=None,
                            is_active=True,
                        )
                    except ValueError as exc:
                        if not _is_duplicate_seed_error(exc):
                            raise
                        raced = _recover_raced_pg_judge_user(
                            AuthUserRepository,
                            judge_id=judge_id,
                            username=u_val,
                            expected_role=role,
                        )
                        if raced is None:
                            logger.error("Judge seed conflict creating '%s': %s", judge_id, type(exc).__name__)
                            raise RuntimeError(f"Judge seed conflict for '{judge_id}'.") from exc
                        logger.info(
                            "Judge user '%s' ('%s') already created concurrently; accepting existing account.",
                            judge_id,
                            u_val,
                        )
                        seeded_id = raced["id"]
                        seeded_username = raced["username"]
                        seeded_role = raced["role"]

                credentials[u_val] = {
                    "id": seeded_id,
                    "username": seeded_username,
                    "password": "[REDACTED]",
                    "role": seeded_role,
                    "description": cfg["description"],
                }
                continue

            # DuckDB fallback: check if judge user already exists by judge_id or username
            existing_by_id = conn.execute("SELECT id, username, role, agency FROM users WHERE id = ?", [judge_id]).fetchall()
            existing_by_name = conn.execute("SELECT id, username, role, agency FROM users WHERE LOWER(username) = LOWER(?)", [u_val]).fetchall()

            if existing_by_name and existing_by_name[0][0] != judge_id and existing_by_name[0][3] != "judge":
                logger.error("Judge seed conflict: username '%s' belongs to a non-judge account.", u_val)
                raise RuntimeError(f"Judge seed conflict: username '{u_val}' conflicts with existing account.")

            if existing_by_id:
                conn.execute(
                    """
                    UPDATE users
                    SET username = ?, password_hash = ?, role = ?, agency = 'judge',
                        is_active = TRUE, failed_attempts = 0, locked_until = NULL
                    WHERE id = ?
                    """,
                    [u_val, pw_hash, role, judge_id]
                )
            elif existing_by_name:
                conn.execute(
                    """
                    UPDATE users
                    SET id = ?, password_hash = ?, role = ?, agency = 'judge',
                        is_active = TRUE, failed_attempts = 0, locked_until = NULL
                    WHERE id = ?
                    """,
                    [judge_id, pw_hash, role, existing_by_name[0][0]]
                )
            else:
                conn.execute(
                    """
                    INSERT INTO users (id, username, password_hash, role, agency, district, is_active, failed_attempts, locked_until)
                    VALUES (?, ?, ?, ?, 'judge', NULL, TRUE, 0, NULL)
                    """,
                    [judge_id, u_val, pw_hash, role]
                )

            credentials[u_val] = {
                "id": judge_id,
                "username": u_val,
                "password": "[REDACTED]",
                "role": role,
                "description": cfg["description"]
            }
        else:
            # Variables are absent or removed: disable/remove ONLY identified judge accounts
            if use_pg:
                existing_judge = AuthUserRepository.get_by_id(judge_id, include_password_hash=False)
                if (
                    existing_judge is not None
                    and existing_judge.get("agency") == "judge"
                    and str(existing_judge.get("role", "")).strip().lower() == role
                    and existing_judge.get("is_active", False)
                ):
                    AuthUserRepository.set_active_status(judge_id, False)
            else:
                conn.execute(
                    "DELETE FROM users WHERE (id = ? AND COALESCE(agency, 'judge') = 'judge') OR (agency = 'judge' AND role = ?)",
                    [judge_id, role]
                )

    return credentials


if __name__ == "__main__":
    seed_demo_users()
    init_demo_users()

