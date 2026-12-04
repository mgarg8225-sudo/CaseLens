-- Supabase Migration: 005_app_users.sql
-- CaseLens Phase 2.2C.1: Persistent Application User Authentication Table
-- RLS Policy: Row Level Security is ENABLED with NO public/anon/authenticated policies.
-- Access is strictly restricted to the FastAPI backend database connection.
-- Direct client access through Supabase anon key is completely blocked (default-deny).

BEGIN;

-- ==============================================================================
-- 1. Lock Safety & Concurrency Guard
-- ==============================================================================
DO $$
BEGIN
    IF current_setting('lock_timeout', true) IS NULL
       OR current_setting('lock_timeout')::interval = INTERVAL '0' THEN
        PERFORM set_config('lock_timeout', '5000ms', true);
    END IF;

    -- Concurrency lock: serialize Migration 005 execution across connections (CLNS = 1129074259, seq = 5)
    PERFORM pg_advisory_xact_lock(1129074259, 5);
END $$;

-- ==============================================================================
-- 2. Application Users Table (PostgreSQL Persistent Auth Store)
-- ==============================================================================
CREATE TABLE IF NOT EXISTS public.app_users (
    id TEXT PRIMARY KEY,
    username TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL,
    agency TEXT,
    district TEXT,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    failed_attempts INTEGER NOT NULL DEFAULT 0,
    locked_until TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT timezone('utc'::text, now()),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT timezone('utc'::text, now()),
    CONSTRAINT chk_app_users_id_non_empty CHECK (char_length(trim(id)) > 0),
    CONSTRAINT chk_app_users_username_non_empty CHECK (char_length(trim(username)) > 0),
    CONSTRAINT chk_app_users_password_hash_non_empty CHECK (char_length(password_hash) > 0),
    CONSTRAINT chk_app_users_role_valid CHECK (
        role IN (
            'police',
            'hospital',
            'forensic',
            'prosecutor',
            'court',
            'linkage_reviewer',
            'auditor',
            'public_viewer',
            'admin',
            'viewer',
            'analyst'
        )
    ),
    CONSTRAINT chk_app_users_failed_attempts_non_negative CHECK (failed_attempts >= 0)
);

-- Case-insensitive username uniqueness matching authentication queries
CREATE UNIQUE INDEX IF NOT EXISTS uq_app_users_username_lower
    ON public.app_users (LOWER(username));

-- Strict default-deny Row Level Security (0 policies)
ALTER TABLE public.app_users ENABLE ROW LEVEL SECURITY;

-- ==============================================================================
-- 3. Migration Tracking Ledger Validation
-- ==============================================================================
DO $$
DECLARE
    v_m_name TEXT;
BEGIN
    INSERT INTO public.schema_migrations (version, name, applied_at)
    VALUES ('005', 'app_users', now())
    ON CONFLICT (version) DO NOTHING;

    SELECT name INTO v_m_name
    FROM public.schema_migrations
    WHERE version = '005'
    FOR SHARE;

    IF v_m_name IS DISTINCT FROM 'app_users' THEN
        RAISE EXCEPTION 'Migration Tracking Conflict: Migration version 005 already exists with invalid name "%", expected "app_users".',
            COALESCE(v_m_name, '<NULL>');
    END IF;
END $$;

COMMIT;
