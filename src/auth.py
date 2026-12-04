"""
src/auth.py - Authentication, User Management, and Security Engine.

Phase A of CaseLens Security Architecture:
1. DuckDB Users Schema: id, username, password_hash (Argon2), role, agency, district,
   is_active, failed_attempts, locked_until.
2. Zero Plaintext Passwords: All passwords securely hashed with Argon2id. Never logged or saved.
3. Short-Lived JWT Tokens: 30-minute expiration with user_id, role, agency, district.
   Secret key loaded from JWT_SECRET_KEY environment variable (fails loudly if missing).
4. Account Lockout: Enforced after 5 failed login attempts for 15 minutes.
5. Admin User Management: Secure endpoints to create, list, deactivate, and activate users.
"""

import logging
import os
import re
import json
import uuid
import threading
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Any, Optional

logger = logging.getLogger("caselens.auth")

import duckdb
import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError, InvalidHashError
from fastapi import APIRouter, Depends, HTTPException, Header, status
from pydantic import BaseModel, Field


# ==============================================================================
# 1. Constants & Role Definitions
# ==============================================================================

VALID_ROLES: List[str] = [
    "police",
    "hospital",
    "forensic",
    "prosecutor",
    "court",
    "linkage_reviewer",
    "auditor",
    "public_viewer",
    "admin"
]

APP_ROLES: List[str] = ["viewer", "analyst", "admin"]
ALL_VALID_ROLES: List[str] = VALID_ROLES + ["viewer", "analyst"]

AGENCY_ROLES: List[str] = [
    "police",
    "hospital",
    "forensic",
    "prosecutor",
    "court"
]

DEFAULT_LOCKOUT_ATTEMPTS = 5
LOCKOUT_DURATION_MINUTES = 15
JWT_ALGORITHM = "HS256"
JWT_EXPIRATION_MINUTES = 30


# ==============================================================================
# 2. Password Hashing with Argon2
# ==============================================================================

_ph = PasswordHasher(
    time_cost=2,
    memory_cost=65536,  # 64 MiB
    parallelism=1,
    hash_len=32,
    salt_len=16
)


def hash_password(password: str) -> str:
    """Hashes a plaintext password using Argon2id. Enforces minimum length."""
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    return _ph.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    """Verifies a password against an Argon2 hash. Never raises on mismatch."""
    try:
        return _ph.verify(password_hash, password)
    except (VerifyMismatchError, InvalidHashError):
        return False
    except Exception:
        return False


# ==============================================================================
# 3. Environment & JWT Configuration
# ==============================================================================

def load_env_file(env_path: str = ".env"):
    """Loads environment variables from .env file if present."""
    try:
        from dotenv import load_dotenv
        load_dotenv(env_path, override=False)
    except Exception:
        pass
    if os.path.exists(env_path):
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        k = k.strip()
                        v = v.strip().strip("'\"")
                        if k not in os.environ:
                            os.environ[k] = v
        except Exception:
            pass


def get_secret(key: str, default: Optional[str] = None) -> Optional[str]:
    """
    Safely retrieves a configuration value / secret.
    Checks st.secrets first (for Streamlit Cloud), then os.environ (and .env).
    Never crashes if a key or secrets configuration is missing.
    """
    # 1. Try st.secrets if streamlit is available
    try:
        import streamlit as st
        if hasattr(st, "secrets"):
            if key in st.secrets:
                val = st.secrets[key]
                if val is not None and str(val).strip():
                    return str(val).strip()
            # Also check uppercase/lowercase variations
            for k in st.secrets:
                if str(k).upper() == key.upper():
                    val = st.secrets[k]
                    if val is not None and str(val).strip():
                        return str(val).strip()
    except Exception:
        pass

    # 2. Try os.environ
    try:
        val = os.environ.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    except Exception:
        pass

    # 3. Try loading from .env if not loaded yet
    try:
        load_env_file()
        val = os.environ.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    except Exception:
        pass

    return default


def get_jwt_secret_key() -> str:
    """
    Retrieves the JWT secret key from the environment.
    FAILS LOUDLY if missing or empty.
    """
    load_env_file()
    key = get_secret("JWT_SECRET_KEY") or get_secret("JWT_SECRET")
    if not key or not key.strip():
        raise RuntimeError(
            "CRITICAL SECURITY CONFIGURATION ERROR: 'JWT_SECRET_KEY' environment variable is missing or empty! "
            "Cannot issue or verify authentication tokens without a secure secret key."
        )
    return key.strip()


def is_production_mode() -> bool:
    """Checks whether the environment is explicitly configured for production."""
    env = os.environ.get("CASELENS_ENV") or os.environ.get("ENVIRONMENT") or os.environ.get("APP_ENV") or ""
    is_prod_env = env.strip().lower() in ["production", "prod"]
    is_render = os.environ.get("RENDER", "").strip().lower() in ["true", "1"]
    return is_prod_env or is_render



def create_access_token(
    user_id: str,
    username: str,
    role: str,
    agency: Optional[str] = None,
    district: Optional[str] = None,
    expires_delta: Optional[timedelta] = None
) -> str:
    """Issues a short-lived signed JWT access token (default 30 min)."""
    secret_key = get_jwt_secret_key()
    now = datetime.now(timezone.utc)
    expire = now + (expires_delta or timedelta(minutes=JWT_EXPIRATION_MINUTES))
    payload = {
        "sub": user_id,
        "user_id": user_id,
        "username": username,
        "role": role,
        "agency": agency,
        "district": district,
        "exp": expire,
        "iat": now,
        "nbf": now
    }
    return jwt.encode(payload, secret_key, algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> Dict[str, Any]:
    """
    Decodes and validates a JWT token.
    Raises HTTPException 401 on expired, invalid, or tampered signatures.
    """
    secret_key = get_jwt_secret_key()
    try:
        payload = jwt.decode(token, secret_key, algorithms=[JWT_ALGORITHM])
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token has expired.",
            headers={"WWW-Authenticate": "Bearer"}
        )
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or tampered authentication token.",
            headers={"WWW-Authenticate": "Bearer"}
        )


# ==============================================================================
# 4. DuckDB Database Connection & Schema Management
# ==============================================================================

_db_lock = threading.Lock()
_db_connections: Dict[str, duckdb.DuckDBPyConnection] = {}


def _get_default_db_path() -> str:
    load_env_file()
    return os.environ.get("LEAKY_DB_PATH") or os.path.join(
        os.environ.get("LEAKY_DATA_DIR", "data"), "pipeline.duckdb"
    )


def init_auth_db(conn: duckdb.DuckDBPyConnection) -> None:
    """Initializes the users table schema in DuckDB with proper constraints."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id VARCHAR PRIMARY KEY,
            username VARCHAR UNIQUE NOT NULL,
            password_hash VARCHAR NOT NULL,
            role VARCHAR NOT NULL,
            agency VARCHAR,
            district VARCHAR,
            is_active BOOLEAN NOT NULL DEFAULT TRUE,
            failed_attempts INTEGER NOT NULL DEFAULT 0,
            locked_until TIMESTAMP
        );
    """)


def get_db(db_path: Optional[str] = None) -> duckdb.DuckDBPyConnection:
    """Returns a thread-safe connection to the DuckDB database."""
    path = db_path or _get_default_db_path()
    with _db_lock:
        if path not in _db_connections:
            if path != ":memory:":
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            conn = duckdb.connect(database=path)
            init_auth_db(conn)
            _db_connections[path] = conn
        return _db_connections[path]


def close_db(db_path: Optional[str] = None) -> None:
    """Closes an active DuckDB connection (useful for tests)."""
    path = db_path or _get_default_db_path()
    with _db_lock:
        if path in _db_connections:
            try:
                _db_connections[path].close()
            except Exception:
                pass
            del _db_connections[path]


# ==============================================================================
# 5. Core User CRUD & Authentication Operations
# ==============================================================================

def _should_use_postgres_auth() -> bool:
    """Returns True when PostgreSQL persistence is active and should serve as auth source of truth."""
    from src.database import is_postgres_enabled
    return is_postgres_enabled()


def _ensure_duckdb_auth_allowed(db_path: Optional[str] = None) -> None:
    """
    Ensures DuckDB auth fallback is only used in explicitly authorized local/dev/test contexts
    (or explicit temporary test DB paths under pytest). Fails closed in production/staging.
    """
    from src.database import verify_repository_fallback_allowed
    if db_path is not None and "PYTEST_CURRENT_TEST" in os.environ:
        return
    verify_repository_fallback_allowed()


def _parse_optional_auth_ts(val: Any) -> Optional[datetime]:
    """Parses an ISO-8601 timestamp string or normalizes naive datetime to UTC."""
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.replace(tzinfo=timezone.utc) if val.tzinfo is None else val.astimezone(timezone.utc)
    if isinstance(val, str) and val.strip():
        clean = val.strip()
        if clean.endswith("Z"):
            clean = clean[:-1] + "+00:00"
        dt = datetime.fromisoformat(clean)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return None


def _row_to_user(row: tuple) -> Dict[str, Any]:
    """Maps a users table row tuple to a dictionary."""
    locked_val = _parse_optional_auth_ts(row[8])
    
    return {
        "id": row[0],
        "username": row[1],
        "password_hash": row[2],
        "role": row[3],
        "agency": row[4],
        "district": row[5],
        "is_active": bool(row[6]),
        "failed_attempts": int(row[7]),
        "locked_until": locked_val
    }


def _normalize_pg_user_dict(user: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Normalizes AuthUserRepository timestamps for internal auth consumers."""
    if not user:
        return None
    norm = dict(user)
    norm["locked_until"] = _parse_optional_auth_ts(norm.get("locked_until"))
    return norm


def get_user_by_username(
    username: str,
    db_path: Optional[str] = None,
    include_password_hash: bool = True
) -> Optional[Dict[str, Any]]:
    """Retrieves a user by username (case-insensitive) from PostgreSQL or authorized DuckDB fallback."""
    if not isinstance(username, str) or not username.strip():
        return None
    clean_username = username.strip()

    if _should_use_postgres_auth():
        from src.repository import AuthUserRepository
        user = AuthUserRepository.get_by_username(
            clean_username,
            include_password_hash=include_password_hash,
        )
        return _normalize_pg_user_dict(user)

    _ensure_duckdb_auth_allowed(db_path)
    conn = get_db(db_path)
    res = conn.execute("SELECT * FROM users WHERE LOWER(username) = LOWER(?)", [clean_username]).fetchall()
    if not res:
        return None
    user_dict = _row_to_user(res[0])
    if not include_password_hash:
        user_dict.pop("password_hash", None)
    return user_dict


def get_user_by_id(
    user_id: str,
    db_path: Optional[str] = None,
    include_password_hash: bool = True
) -> Optional[Dict[str, Any]]:
    """Retrieves a user by ID from PostgreSQL or authorized DuckDB fallback."""
    if not isinstance(user_id, str) or not user_id.strip():
        return None
    clean_id = user_id.strip()

    if _should_use_postgres_auth():
        from src.repository import AuthUserRepository
        user = AuthUserRepository.get_by_id(
            clean_id,
            include_password_hash=include_password_hash,
        )
        return _normalize_pg_user_dict(user)

    _ensure_duckdb_auth_allowed(db_path)
    conn = get_db(db_path)
    res = conn.execute("SELECT * FROM users WHERE id = ?", [clean_id]).fetchall()
    if not res:
        return None
    user_dict = _row_to_user(res[0])
    if not include_password_hash:
        user_dict.pop("password_hash", None)
    return user_dict


def create_user_record(
    username: str,
    password: str,
    role: str,
    agency: Optional[str] = None,
    district: Optional[str] = None,
    is_active: bool = True,
    db_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Creates a new user with Argon2-hashed password.
    Enforces validation on role, agency, password length, and uniqueness.
    """
    username_clean = username.strip()
    if not re.match(r"^[a-zA-Z0-9_]{3,32}$", username_clean):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username must be 3-32 characters and contain only letters, numbers, or underscores."
        )

    role_clean = role.strip().lower()
    if role_clean not in ALL_VALID_ROLES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid role '{role}'. Allowed roles: {', '.join(ALL_VALID_ROLES)}"
        )

    # Agency auto-alignment
    if role_clean in AGENCY_ROLES and not agency:
        agency = role_clean

    # Check for existing user
    existing = get_user_by_username(username_clean, db_path=db_path, include_password_hash=False)
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Username '{username_clean}' already exists."
        )

    try:
        pw_hash = hash_password(password)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    user_id = str(uuid.uuid4())
    if _should_use_postgres_auth():
        from src.repository import AuthUserRepository
        try:
            created = AuthUserRepository.create_user(
                user_id=user_id,
                username=username_clean,
                password_hash=pw_hash,
                role=role_clean,
                agency=agency,
                district=district,
                is_active=bool(is_active),
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Username '{username_clean}' already exists."
            ) from exc
        created.pop("password_hash", None)
        return created

    _ensure_duckdb_auth_allowed(db_path)
    conn = get_db(db_path)
    conn.execute(
        """
        INSERT INTO users (id, username, password_hash, role, agency, district, is_active, failed_attempts, locked_until)
        VALUES (?, ?, ?, ?, ?, ?, ?, 0, NULL)
        """,
        [user_id, username_clean, pw_hash, role_clean, agency, district, is_active]
    )

    created = get_user_by_id(user_id, db_path=db_path, include_password_hash=False)
    # Never return password_hash in response
    if created:
        created_safe = dict(created)
        created_safe.pop("password_hash", None)
        return created_safe
    raise HTTPException(status_code=500, detail="Failed to retrieve created user.")


def set_user_active_status(user_id: str, is_active: bool, db_path: Optional[str] = None) -> Dict[str, Any]:
    """Updates user active status (activate/deactivate)."""
    if _should_use_postgres_auth():
        if not isinstance(user_id, str) or not user_id.strip():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
        from src.repository import AuthUserRepository
        updated = AuthUserRepository.set_active_status(user_id.strip(), bool(is_active))
        if not updated:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
        updated.pop("password_hash", None)
        return updated

    _ensure_duckdb_auth_allowed(db_path)
    user = get_user_by_id(user_id, db_path=db_path, include_password_hash=False)
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")

    conn = get_db(db_path)
    conn.execute("UPDATE users SET is_active = ? WHERE id = ?", [is_active, user_id])
    updated = get_user_by_id(user_id, db_path=db_path, include_password_hash=False)
    safe = dict(updated)
    safe.pop("password_hash", None)
    return safe


def list_all_users(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Lists all users without password hashes."""
    if _should_use_postgres_auth():
        from src.repository import AuthUserRepository
        return AuthUserRepository.list_users(limit=10000, offset=0)

    _ensure_duckdb_auth_allowed(db_path)
    conn = get_db(db_path)
    rows = conn.execute("""
        SELECT id, username, role, agency, district, is_active, failed_attempts, locked_until
        FROM users ORDER BY username ASC
    """).fetchall()

    users = []
    for r in rows:
        locked_val = _parse_optional_auth_ts(r[7])
        users.append({
            "id": r[0],
            "username": r[1],
            "role": r[2],
            "agency": r[3],
            "district": r[4],
            "is_active": bool(r[5]),
            "failed_attempts": int(r[6]),
            "locked_until": locked_val.isoformat() if locked_val else None
        })
    return users


_DUMMY_ARGON2_HASH = "$argon2id$v=19$m=65536,t=2,p=1$c29tZXNhbHQxMjM0NTY3OA$9vX1/n8O1yW1s4iG123456789012345678901234567"


def authenticate_user(username: str, password: str, db_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Authenticates a user with Argon2 password verification and lockout protection.
    - Locks account after 5 failed attempts for 15 minutes.
    - Generic error message to prevent username enumeration.
    """
    use_pg = _should_use_postgres_auth()
    user = get_user_by_username(username, db_path=db_path, include_password_hash=True)
    now = datetime.now(timezone.utc)

    # Timing-attack resistance: if user does not exist, compute a dummy Argon2 verify
    if not user:
        verify_password(_DUMMY_ARGON2_HASH, password)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    # Check for active lockout
    locked_until = _parse_optional_auth_ts(user.get("locked_until"))
    if locked_until is not None and now < locked_until:
        rem_seconds = int((locked_until - now).total_seconds())
        rem_minutes = max(1, rem_seconds // 60)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Account is temporarily locked due to excessive failed attempts. Try again in {rem_minutes} minutes."
        )

    if use_pg:
        from src.repository import AuthUserRepository

        if not verify_password(user["password_hash"], password):
            updated = AuthUserRepository.record_failed_login(
                user["id"],
                max_attempts=DEFAULT_LOCKOUT_ATTEMPTS,
                lockout_minutes=LOCKOUT_DURATION_MINUTES,
                now_ts=now,
            )
            upd_locked = _parse_optional_auth_ts(updated.get("locked_until")) if updated else None
            if updated and (
                (upd_locked is not None and upd_locked > now)
                or int(updated.get("failed_attempts", 0)) >= DEFAULT_LOCKOUT_ATTEMPTS
            ):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Account has been locked for {LOCKOUT_DURATION_MINUTES} minutes due to {DEFAULT_LOCKOUT_ATTEMPTS} failed login attempts."
                )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid username or password.",
                headers={"WWW-Authenticate": "Bearer"}
            )

        if not user["is_active"]:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Account is deactivated. Please contact an administrator."
            )

        reset_user = AuthUserRepository.reset_login_state(user["id"], now_ts=now) or user
        safe_user = dict(reset_user)
        safe_user.pop("password_hash", None)
        return safe_user

    _ensure_duckdb_auth_allowed(db_path)
    conn = get_db(db_path)
    if locked_until is not None:
        # Lockout expired, reset attempts
        conn.execute("UPDATE users SET failed_attempts = 0, locked_until = NULL WHERE id = ?", [user["id"]])
        user["failed_attempts"] = 0
        user["locked_until"] = None

    # Verify Password
    if not verify_password(user["password_hash"], password):
        failed_count = user["failed_attempts"] + 1
        if failed_count >= DEFAULT_LOCKOUT_ATTEMPTS:
            lockout_time = now + timedelta(minutes=LOCKOUT_DURATION_MINUTES)
            conn.execute(
                "UPDATE users SET failed_attempts = ?, locked_until = ? WHERE id = ?",
                [failed_count, lockout_time, user["id"]]
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Account has been locked for {LOCKOUT_DURATION_MINUTES} minutes due to {DEFAULT_LOCKOUT_ATTEMPTS} failed login attempts."
            )
        else:
            conn.execute(
                "UPDATE users SET failed_attempts = ? WHERE id = ?",
                [failed_count, user["id"]]
            )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid username or password.",
                headers={"WWW-Authenticate": "Bearer"}
            )

    # Check account active status
    if not user["is_active"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is deactivated. Please contact an administrator."
        )

    # Successful login: reset failed attempts
    if user["failed_attempts"] > 0 or user["locked_until"] is not None:
        conn.execute("UPDATE users SET failed_attempts = 0, locked_until = NULL WHERE id = ?", [user["id"]])

    # Return safe user dict (no hash)
    safe_user = dict(user)
    safe_user.pop("password_hash", None)
    return safe_user


# ==============================================================================
# 6. Pydantic Schemas for Auth Endpoints
# ==============================================================================

class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64, description="User username")
    password: str = Field(..., min_length=1, description="Plaintext password (never logged)")


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int = JWT_EXPIRATION_MINUTES
    user: Dict[str, Any]


class CreateUserRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32, description="Alphanumeric username")
    password: str = Field(..., min_length=8, description="Minimum 8-character password")
    role: str = Field(..., description="Assigned role")
    agency: Optional[str] = Field(None, description="Agency name if applicable")
    district: Optional[str] = Field(None, description="District name if applicable")


class UserContext(BaseModel):
    user_id: str
    username: str
    role: str
    agency: Optional[str] = None
    district: Optional[str] = None
    auth_method: str = "jwt"


# ==============================================================================
# 7. FastAPI Auth Dependencies & Router
# ==============================================================================

def _is_synthetic_jwt_allowed() -> bool:
    """
    Allows synthetic JWT identities without DB backing ONLY in explicitly authorized
    local/test non-PostgreSQL runs (never in PostgreSQL mode, production, or staging).
    """
    if _should_use_postgres_auth():
        return False
    from src.database import is_production_or_staging, is_explicit_development_or_test
    if is_production_or_staging():
        return False
    if os.environ.get("RENDER") or os.environ.get("RENDER_SERVICE_ID"):
        return False
    if not is_explicit_development_or_test():
        return False
    if os.environ.get("CASELENS_STRICT_JWT_USERS", "").strip() == "1":
        return False
    return (
        "PYTEST_CURRENT_TEST" in os.environ
        or os.environ.get("CASELENS_TEST_AUTH", "").strip() == "1"
        or os.environ.get("ALLOW_IN_MEMORY_FALLBACK", "").strip() == "1"
    )


def authenticate_jwt_token(raw_token: str) -> Dict[str, Any]:
    """
    Shared JWT authentication and live account verification helper.
    1. Validates JWT signature, expiry, and required claims cleanly.
    2. Looks up account via PostgreSQL (AuthUserRepository) or authorized DuckDB fallback.
    3. Rejects confirmed deactivated accounts with HTTP 403.
    4. Rejects missing/invalid account identities with HTTP 401 (preserving synthetic claims
       only when _is_synthetic_jwt_allowed() is strictly true).
    5. Fails closed (HTTP 503) if database verification fails in PostgreSQL mode or
       unauthorized environments.
    """
    payload = decode_access_token(raw_token)
    uid = payload.get("user_id") or payload.get("sub")
    role_claim = payload.get("role")
    if not isinstance(uid, str) or not uid.strip() or not isinstance(role_claim, str) or not role_claim.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token claims.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    uid = uid.strip()

    try:
        user = get_user_by_id(uid, include_password_hash=False)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("JWT account verification unavailable: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service unavailable: unable to verify account status.",
        ) from exc

    if user is None:
        if _is_synthetic_jwt_allowed():
            return {
                "user_id": uid,
                "username": str(payload.get("username") or "user"),
                "role": str(role_claim),
                "agency": payload.get("agency"),
                "district": payload.get("district"),
            }
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication account not found or no longer valid.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.get("is_active", False):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is deactivated. Please contact an administrator.",
        )

    return {
        "user_id": str(user["id"]),
        "username": str(user["username"]),
        "role": str(user["role"]),
        "agency": user.get("agency"),
        "district": user.get("district"),
    }


def get_current_authenticated_user(
    authorization: Optional[str] = Header(None, alias="Authorization"),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    x_user_role: Optional[str] = Header(None, alias="X-User-Role")
) -> UserContext:
    """
    Extracts and validates credentials from Authorization: Bearer <jwt> or configured API keys.
    Production strictly rejects unauthenticated role headers and raw demo tokens.
    Test-mode role header is strictly isolated and only active if CASELENS_TEST_AUTH == '1'.
    """
    # 1. Check Bearer Token (JWT)
    if authorization and authorization.lower().startswith("bearer "):
        raw_token = authorization[7:].strip()
        # Decode, validate signature, and verify live account status
        if raw_token.count(".") == 2:
            acct = authenticate_jwt_token(raw_token)
            return UserContext(
                user_id=acct["user_id"],
                username=acct["username"],
                role=acct["role"],
                agency=acct.get("agency"),
                district=acct.get("district"),
                auth_method="jwt"
            )
        # Check if Bearer token matches configured API keys
        from src.api import get_configured_api_keys, Role
        active_keys = get_configured_api_keys()
        if raw_token in active_keys:
            role_enum = active_keys[raw_token]
            mapped_role = "admin" if role_enum == Role.ADMIN else ("linkage_reviewer" if role_enum == Role.ANALYST else "public_viewer")
            return UserContext(user_id=f"key_{role_enum.value}", username=f"key_{role_enum.value}", role=mapped_role, auth_method="api_key")

    # 2. Check X-API-Key against configured API keys
    if x_api_key:
        key_str = x_api_key.strip()
        from src.api import get_configured_api_keys, Role
        active_keys = get_configured_api_keys()
        if key_str in active_keys:
            role_enum = active_keys[key_str]
            mapped_role = "admin" if role_enum == Role.ADMIN else ("linkage_reviewer" if role_enum == Role.ANALYST else "public_viewer")
            return UserContext(user_id=f"key_{role_enum.value}", username=f"key_{role_enum.value}", role=mapped_role, auth_method="api_key")

    # 3. Test-only authentication: strictly isolated from production
    if os.environ.get("CASELENS_TEST_AUTH") == "1" and x_user_role:
        r = x_user_role.strip().lower()
        if r in VALID_ROLES or r in ["analyst", "viewer"]:
            mapped_role = "linkage_reviewer" if r == "analyst" else ("public_viewer" if r == "viewer" else r)
            return UserContext(user_id=f"test_header_{r}", username=f"test_header_{r}", role=mapped_role, auth_method="test_role_header")

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Unauthorized: Missing or invalid authentication credentials.",
        headers={"WWW-Authenticate": "Bearer"}
    )


def require_admin_user(current_user: UserContext = Depends(get_current_authenticated_user)) -> UserContext:
    """Dependency that strictly enforces the caller has role == 'admin'."""
    if current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Forbidden: Admin privileges required. Caller has role '{current_user.role}'."
        )
    return current_user


def require_jwt_admin_user(current_user: UserContext = Depends(require_admin_user)) -> UserContext:
    """Dependency enforcing admin privileges AND individual JWT authentication."""
    if current_user.auth_method != "jwt":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: Individual JWT authentication is required for user administration."
        )
    return current_user


# Initialize APIRouter
auth_router = APIRouter(prefix="/api/v1/auth", tags=["Authentication & User Management"])


@auth_router.post("/login", response_model=LoginResponse)
def login(request: LoginRequest):
    """
    Public login endpoint.
    Returns a short-lived signed JWT access token upon successful authentication.
    """
    user = authenticate_user(request.username, request.password)
    token = create_access_token(
        user_id=user["id"],
        username=user["username"],
        role=user["role"],
        agency=user.get("agency"),
        district=user.get("district")
    )
    return LoginResponse(
        access_token=token,
        token_type="bearer",
        expires_in_minutes=JWT_EXPIRATION_MINUTES,
        user=user
    )


@auth_router.get("/me", response_model=Dict[str, Any])
def get_current_user_profile(user: UserContext = Depends(get_current_authenticated_user)):
    """Returns the authenticated user's context and permissions."""
    return {
        "user_id": user.user_id,
        "username": user.username,
        "role": user.role,
        "agency": user.agency,
        "district": user.district,
        "auth_method": user.auth_method
    }


@auth_router.post("/users", response_model=Dict[str, Any], status_code=status.HTTP_201_CREATED)
def create_new_user(
    request: CreateUserRequest,
    admin: UserContext = Depends(require_jwt_admin_user)
):
    """Admin-only endpoint to create a new institutional user."""
    created = create_user_record(
        username=request.username,
        password=request.password,
        role=request.role,
        agency=request.agency,
        district=request.district
    )
    return created


@auth_router.get("/users", response_model=List[Dict[str, Any]])
def list_users(admin: UserContext = Depends(require_jwt_admin_user)):
    """Admin-only endpoint to list all users in the system."""
    return list_all_users()


@auth_router.patch("/users/{user_id}/deactivate", response_model=Dict[str, Any])
def deactivate_user(
    user_id: str,
    admin: UserContext = Depends(require_jwt_admin_user)
):
    """Admin-only endpoint to deactivate an account."""
    return set_user_active_status(user_id, is_active=False)


@auth_router.patch("/users/{user_id}/activate", response_model=Dict[str, Any])
def activate_user(
    user_id: str,
    admin: UserContext = Depends(require_jwt_admin_user)
):
    """Admin-only endpoint to reactivate an account."""
    return set_user_active_status(user_id, is_active=True)


# ==============================================================================
# 8. Role-Based Access Control (RBAC) & Audit Logging
# ==============================================================================

ROLE_PERMISSIONS: Dict[str, List[str]] = {
    "viewer": [
        "📊 Executive Overview",
        "🔻 Case Funnel",
        "⏱️ Duration & Bottlenecks",
        "🔗 Linkage Quality",
        "📜 Policy Insights",
        "🔍 Case Review"
    ],
    "analyst": [
        "🔬 Analyze Your Data",
        "📊 Executive Overview",
        "🔻 Case Funnel",
        "⏱️ Duration & Bottlenecks",
        "🔗 Linkage Quality",
        "⚖️ Policy Impact",
        "🛡️ Privacy & Protection",
        "📜 Policy Insights",
        "🔍 Case Review"
    ],
    "admin": [
        "🔬 Analyze Your Data",
        "📊 Executive Overview",
        "🔻 Case Funnel",
        "⏱️ Duration & Bottlenecks",
        "🔗 Linkage Quality",
        "⚖️ Policy Impact",
        "🛡️ Privacy & Protection",
        "📜 Policy Insights",
        "🔍 Case Review",
        "⚙️ Administration"
    ]
}

PAGE_ALIASES: Dict[str, str] = {
    "funnel with uncertainty ranges": "case funnel",
    "case funnel": "case funnel",
    "duration bottlenecks & latency": "duration & bottlenecks",
    "duration bottlenecks and latency": "duration & bottlenecks",
    "duration bottlenecks latency": "duration & bottlenecks",
    "duration & bottlenecks": "duration & bottlenecks",
    "duration bottlenecks": "duration & bottlenecks",
    "linkage quality & evaluation": "linkage quality",
    "linkage quality and evaluation": "linkage quality",
    "linkage quality evaluation": "linkage quality",
    "linkage quality": "linkage quality",
    "before / after policy transformation": "policy impact",
    "before after policy transformation": "policy impact",
    "policy impact": "policy impact",
    "survivor privacy & dp engine": "privacy & protection",
    "survivor privacy and dp engine": "privacy & protection",
    "survivor privacy dp engine": "privacy & protection",
    "privacy & protection": "privacy & protection",
    "privacy protection": "privacy & protection",
    "statutory policy insights (tinyfish)": "policy insights",
    "statutory policy insights tinyfish": "policy insights",
    "statutory policy insights": "policy insights",
    "policy insights": "policy insights",
    "case explorer": "case review",
    "case review": "case review",
    "case simulator": "policy impact",
    "review queue": "review queue",
    "audit log": "administration",
    "audit": "administration",
    "security audit": "administration",
    "administration": "administration",
    "system administration": "administration",
    "executive overview": "executive overview",
    "analyze your data": "analyze your data",
}


def _clean_page_str(val: str) -> str:
    """Strips emoji and punctuation, returns collapsed lowercase tokens."""
    return " ".join(re.sub(r"[^\w\s]", " ", val).lower().split())


def normalize_role(role: Optional[str]) -> str:
    """Maps arbitrary or legacy role names to standard viewer, analyst, admin."""
    if not role:
        return "viewer"
    r = str(role).strip().lower()
    if r in ["admin", "administrator"]:
        return "admin"
    if r in ["analyst", "linkage_reviewer"]:
        return "analyst"
    if r in ["viewer", "public_viewer", "police", "hospital", "forensic", "prosecutor", "court", "auditor"]:
        if r == "auditor":
            return "admin"
        return "viewer"
    return "viewer"


def check_user_permission(role: Optional[str], page: str) -> bool:
    """
    Enforces server-side RBAC across application views.
    Returns True if the role is allowed to view the requested page or feature, False otherwise.
    """
    norm_r = normalize_role(role)
    allowed = ROLE_PERMISSIONS.get(norm_r, ROLE_PERMISSIONS["viewer"])
    if page in allowed:
        return True

    p_clean = _clean_page_str(page)

    # Admin-only sub-features / routes
    if "review queue" in p_clean:
        return norm_r == "admin"
    if "audit log" in p_clean or p_clean == "audit":
        return norm_r == "admin"
    if "administration" in p_clean or "admin" in p_clean:
        return norm_r == "admin"

    # Analyst+ features / routes
    if "case simulator" in p_clean or p_clean == "simulator":
        return norm_r in ["analyst", "admin"]
    if "analyze your data" in p_clean or "analyze" in p_clean:
        return norm_r in ["analyst", "admin"]
    if "policy impact" in p_clean or "before after" in p_clean:
        return norm_r in ["analyst", "admin"]

    # Case Explorer is accessible to all roles under Case Review (with role-based masking)
    if "case explorer" in p_clean or "explorer" in p_clean:
        return True

    # Check direct alias mapping
    mapped = PAGE_ALIASES.get(p_clean)

    # Check against allowed pages for the role
    for allowed_p in allowed:
        ap_clean = _clean_page_str(allowed_p)
        if p_clean == ap_clean:
            return True
        if mapped and (_clean_page_str(mapped) == ap_clean or mapped in ap_clean or ap_clean in mapped):
            return True
        # Keyword heuristic matching between alias and canonical
        if "duration" in p_clean and "duration" in ap_clean:
            return True
        if "funnel" in p_clean and "funnel" in ap_clean:
            return True
        if "linkage" in p_clean and "linkage" in ap_clean:
            return True
        if "statutory" in p_clean and ("statutory" in ap_clean or "insight" in ap_clean):
            return True
        if "insight" in p_clean and "insight" in ap_clean:
            return True
        if "privacy" in p_clean and "privacy" in ap_clean:
            return True
        if ("case review" in p_clean or "case explorer" in p_clean) and "case review" in ap_clean:
            return True
        if "overview" in p_clean and "overview" in ap_clean:
            return True

    return False


APP_AUDIT_LOG_PATH = os.path.join(os.environ.get("LEAKY_DATA_DIR", "data"), "app_audit_log.json")
_audit_file_lock = threading.Lock()


def log_audit_event(
    event_type: str,
    username: str,
    role: Optional[str] = None,
    page: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
    log_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Records security, authentication, and navigation events to the audit ledger.
    STRICT PRIVACY GUARANTEE: Passwords, password hashes, secrets, and JWT tokens
    are NEVER logged under any circumstance.
    """
    path = log_path or APP_AUDIT_LOG_PATH
    now = datetime.now(timezone.utc).isoformat()

    clean_details = {}
    if details and isinstance(details, dict):
        for k, v in details.items():
            k_low = str(k).lower()
            if any(forbidden in k_low for forbidden in ["password", "token", "secret", "hash", "key", "auth"]):
                continue
            clean_details[k] = str(v)

    entry = {
        "timestamp": now,
        "event_type": event_type,
        "username": str(username).strip(),
        "role": str(role).strip() if role else None,
        "page": str(page).strip() if page else None,
        "details": clean_details
    }

    with _audit_file_lock:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        logs = []
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    logs = json.load(f)
                    if not isinstance(logs, list):
                        logs = []
            except Exception:
                logs = []

        logs.append(entry)
        if len(logs) > 5000:
            logs = logs[-5000:]

        with open(path, "w", encoding="utf-8") as f:
            json.dump(logs, f, indent=2)

    return entry


def get_audit_logs(limit: int = 100, log_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieves recent audit log entries."""
    path = log_path or APP_AUDIT_LOG_PATH
    with _audit_file_lock:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    logs = json.load(f)
                    if isinstance(logs, list):
                        return logs[-limit:]
            except Exception:
                return []
    return []

