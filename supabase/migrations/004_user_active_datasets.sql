-- Supabase Migration: 004_user_active_datasets.sql
-- CaseLens Phase 2.2A: Per-User Active Dataset Persistence & Strict Referential Integrity
-- RLS Policy: Row Level Security is ENABLED on ALL tables with NO public/anon/authenticated policies.
-- Access is strictly restricted to the FastAPI backend running with the database connection.
-- Direct client access through Supabase anon key is completely blocked (default-deny).

BEGIN;

DO $$
DECLARE
    table_exists BOOLEAN;
    v_col_count INTEGER;
    v_unexpected_cols INTEGER;
    v_type TEXT;
    v_notnull BOOLEAN;
    v_default TEXT;
    v_pk_count INTEGER;
    v_pk_validated BOOLEAN;
    v_pk_col_count INTEGER;
    v_pk_col_name TEXT;
    v_fk_count INTEGER;
    v_fk_name TEXT;
    v_fk_validated BOOLEAN;
    v_fk_src_card INTEGER;
    v_fk_tgt_card INTEGER;
    v_fk_src_col TEXT;
    v_fk_tgt_relid OID;
    v_fk_tgt_col TEXT;
    v_fk_deltype TEXT;
    v_chk_count INTEGER;
    v_chk1_count INTEGER;
    v_chk1_validated BOOLEAN;
    v_chk1_col_card INTEGER;
    v_chk1_col_name TEXT;
    v_chk1_raw_expr TEXT;
    v_chk1_expr TEXT;
    v_chk2_count INTEGER;
    v_chk2_validated BOOLEAN;
    v_chk2_cols TEXT[];
    v_chk2_raw_expr TEXT;
    v_chk2_expr TEXT;
    v_chk2_branches TEXT[];
    v_branch_idx INTEGER;
    v_curr_branch TEXT;
    v_conjuncts TEXT[];
    v_canon_conjuncts TEXT[];
    v_s1_cnt INTEGER;
    v_s2_cnt INTEGER;
    v_s3_cnt INTEGER;
    v_s4_cnt INTEGER;
    v_idx_count INTEGER;
    v_idx_am TEXT;
    v_idx_is_valid BOOLEAN;
    v_idx_is_ready BOOLEAN;
    v_idx_is_unique BOOLEAN;
    v_idx_natts INTEGER;
    v_idx_nkeyatts INTEGER;
    v_idx_attname TEXT;
    v_idx_raw_pred TEXT;
    v_unexpected_unique_constraints INTEGER;
    v_unexpected_unique_indexes INTEGER;
    v_unexpected_triggers INTEGER;
    v_rls_enabled BOOLEAN;
    v_bad_policies INTEGER;
BEGIN
    -- Fallback lock timeout: 5000ms if no stricter timeout is configured
    IF current_setting('lock_timeout', true) IS NULL
       OR current_setting('lock_timeout')::interval = INTERVAL '0' THEN
        PERFORM set_config('lock_timeout', '5000ms', true);
    END IF;

    -- Concurrency lock: serialize Migration 004 execution across connections (CLNS = 1129074259, seq = 4)
    PERFORM pg_advisory_xact_lock(1129074259, 4);

    SELECT (to_regclass('public.user_active_datasets') IS NOT NULL) INTO table_exists;

    IF table_exists THEN
        -- =====================================================================
        -- 1. Exact Column Count & Unexpected Extra Columns
        -- =====================================================================
        SELECT COUNT(*) INTO v_col_count
        FROM pg_attribute
        WHERE attrelid = 'public.user_active_datasets'::regclass
          AND attnum > 0
          AND NOT attisdropped;

        IF v_col_count IS DISTINCT FROM 5 THEN
            RAISE EXCEPTION 'Validation Failed: public.user_active_datasets has % columns, expected exactly 5.', COALESCE(v_col_count, 0);
        END IF;

        SELECT COUNT(*) INTO v_unexpected_cols
        FROM pg_attribute
        WHERE attrelid = 'public.user_active_datasets'::regclass
          AND attnum > 0
          AND NOT attisdropped
          AND attname NOT IN ('user_id', 'active_dataset_id', 'is_sample', 'explicitly_cleared', 'updated_at');

        IF v_unexpected_cols IS DISTINCT FROM 0 THEN
            RAISE EXCEPTION 'Validation Failed: public.user_active_datasets contains % unexpected extra columns.', COALESCE(v_unexpected_cols, 0);
        END IF;

        -- 1a. Validate user_id: text, NOT NULL
        SELECT
            format_type(atttypid, atttypmod),
            attnotnull
        INTO v_type, v_notnull
        FROM pg_attribute
        WHERE attrelid = 'public.user_active_datasets'::regclass
          AND attname = 'user_id'
          AND attnum > 0 AND NOT attisdropped;

        IF v_type IS DISTINCT FROM 'text' OR v_notnull IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'Validation Failed: Column user_id must be type text NOT NULL (found type %, notnull %).',
                COALESCE(v_type, '<MISSING>'), COALESCE(v_notnull::text, '<MISSING>');
        END IF;

        -- 1b. Validate active_dataset_id: text, nullable
        SELECT
            format_type(atttypid, atttypmod),
            attnotnull
        INTO v_type, v_notnull
        FROM pg_attribute
        WHERE attrelid = 'public.user_active_datasets'::regclass
          AND attname = 'active_dataset_id'
          AND attnum > 0 AND NOT attisdropped;

        IF v_type IS DISTINCT FROM 'text' OR v_notnull IS DISTINCT FROM false THEN
            RAISE EXCEPTION 'Validation Failed: Column active_dataset_id must be type text NULL (found type %, notnull %).',
                COALESCE(v_type, '<MISSING>'), COALESCE(v_notnull::text, '<MISSING>');
        END IF;

        -- 1c. Validate is_sample: boolean, NOT NULL, DEFAULT false
        SELECT
            format_type(a.atttypid, a.atttypmod),
            a.attnotnull,
            pg_get_expr(d.adbin, d.adrelid)
        INTO v_type, v_notnull, v_default
        FROM pg_attribute a
        LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
        WHERE a.attrelid = 'public.user_active_datasets'::regclass
          AND a.attname = 'is_sample'
          AND a.attnum > 0 AND NOT a.attisdropped;

        IF v_type IS DISTINCT FROM 'boolean'
           OR v_notnull IS DISTINCT FROM true
           OR v_default IS NULL
           OR lower(trim(v_default)) NOT IN ('false', 'false::boolean') THEN
            RAISE EXCEPTION 'Validation Failed: Column is_sample must be boolean NOT NULL DEFAULT false (found type %, notnull %, default %).',
                COALESCE(v_type, '<MISSING>'), COALESCE(v_notnull::text, '<MISSING>'), COALESCE(v_default, '<MISSING>');
        END IF;

        -- 1d. Validate explicitly_cleared: boolean, NOT NULL, DEFAULT false
        SELECT
            format_type(a.atttypid, a.atttypmod),
            a.attnotnull,
            pg_get_expr(d.adbin, d.adrelid)
        INTO v_type, v_notnull, v_default
        FROM pg_attribute a
        LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
        WHERE a.attrelid = 'public.user_active_datasets'::regclass
          AND a.attname = 'explicitly_cleared'
          AND a.attnum > 0 AND NOT a.attisdropped;

        IF v_type IS DISTINCT FROM 'boolean'
           OR v_notnull IS DISTINCT FROM true
           OR v_default IS NULL
           OR lower(trim(v_default)) NOT IN ('false', 'false::boolean') THEN
            RAISE EXCEPTION 'Validation Failed: Column explicitly_cleared must be boolean NOT NULL DEFAULT false (found type %, notnull %, default %).',
                COALESCE(v_type, '<MISSING>'), COALESCE(v_notnull::text, '<MISSING>'), COALESCE(v_default, '<MISSING>');
        END IF;

        -- 1e. Validate updated_at: timestamp with time zone, NOT NULL, canonical now() / CURRENT_TIMESTAMP default
        SELECT
            format_type(a.atttypid, a.atttypmod),
            a.attnotnull,
            pg_get_expr(d.adbin, d.adrelid)
        INTO v_type, v_notnull, v_default
        FROM pg_attribute a
        LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
        WHERE a.attrelid = 'public.user_active_datasets'::regclass
          AND a.attname = 'updated_at'
          AND a.attnum > 0 AND NOT a.attisdropped;

        IF v_type IS DISTINCT FROM 'timestamp with time zone'
           OR v_notnull IS DISTINCT FROM true
           OR v_default IS NULL
           OR lower(trim(v_default)) NOT IN ('now()', 'current_timestamp') THEN
            RAISE EXCEPTION 'Validation Failed: Column updated_at must be timestamp with time zone NOT NULL DEFAULT now() (found type %, notnull %, default %).',
                COALESCE(v_type, '<MISSING>'), COALESCE(v_notnull::text, '<MISSING>'), COALESCE(v_default, '<MISSING>');
        END IF;

        -- =====================================================================
        -- 2. Exact Primary Key Validation (Single Column: user_id, convalidated = TRUE)
        -- =====================================================================
        SELECT COUNT(*) INTO v_pk_count
        FROM pg_constraint
        WHERE conrelid = 'public.user_active_datasets'::regclass
          AND contype = 'p';

        IF v_pk_count IS DISTINCT FROM 1 THEN
            RAISE EXCEPTION 'Validation Failed: public.user_active_datasets must have exactly 1 primary key constraint (found %).',
                COALESCE(v_pk_count, 0);
        END IF;

        SELECT
            c.convalidated,
            cardinality(c.conkey),
            att.attname
        INTO
            v_pk_validated,
            v_pk_col_count,
            v_pk_col_name
        FROM pg_constraint c
        LEFT JOIN pg_attribute att
          ON att.attrelid = c.conrelid AND att.attnum = c.conkey[1]
        WHERE c.conrelid = 'public.user_active_datasets'::regclass
          AND c.contype = 'p';

        IF v_pk_validated IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'Validation Failed: Primary key on public.user_active_datasets is marked NOT VALID (convalidated = false).';
        END IF;

        IF v_pk_col_count IS DISTINCT FROM 1 OR v_pk_col_name IS DISTINCT FROM 'user_id' THEN
            RAISE EXCEPTION 'Validation Failed: Primary key must consist strictly of single column user_id (found % columns, column: %).',
                COALESCE(v_pk_col_count, 0), COALESCE(v_pk_col_name, '<NONE>');
        END IF;

        -- =====================================================================
        -- 3. Strict Single-Column Foreign Key Validation (pg_constraint catalog, convalidated = TRUE)
        -- =====================================================================
        SELECT COUNT(*) INTO v_fk_count
        FROM pg_constraint
        WHERE conrelid = 'public.user_active_datasets'::regclass
          AND contype = 'f';

        IF v_fk_count IS DISTINCT FROM 1 THEN
            RAISE EXCEPTION 'Validation Failed: public.user_active_datasets must have exactly 1 foreign key constraint (found %).',
                COALESCE(v_fk_count, 0);
        END IF;

        SELECT
            c.conname,
            c.convalidated,
            cardinality(c.conkey),
            cardinality(c.confkey),
            att_src.attname,
            c.confrelid,
            att_tgt.attname,
            c.confdeltype::text
        INTO
            v_fk_name,
            v_fk_validated,
            v_fk_src_card,
            v_fk_tgt_card,
            v_fk_src_col,
            v_fk_tgt_relid,
            v_fk_tgt_col,
            v_fk_deltype
        FROM pg_constraint c
        LEFT JOIN pg_attribute att_src
          ON att_src.attrelid = c.conrelid AND att_src.attnum = c.conkey[1]
        LEFT JOIN pg_attribute att_tgt
          ON att_tgt.attrelid = c.confrelid AND att_tgt.attnum = c.confkey[1]
        WHERE c.conrelid = 'public.user_active_datasets'::regclass
          AND c.contype = 'f';

        IF v_fk_validated IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'Validation Failed: Foreign key constraint "%" is marked NOT VALID (convalidated = false).',
                COALESCE(v_fk_name, '<NONE>');
        END IF;

        IF v_fk_src_card IS DISTINCT FROM 1
           OR v_fk_tgt_card IS DISTINCT FROM 1
           OR v_fk_src_col IS DISTINCT FROM 'active_dataset_id'
           OR v_fk_tgt_relid IS DISTINCT FROM to_regclass('public.datasets')
           OR v_fk_tgt_col IS DISTINCT FROM 'id'
           OR v_fk_deltype IS DISTINCT FROM 'n' THEN
            RAISE EXCEPTION 'Validation Failed: Foreign key constraint "%" must be strictly single-column active_dataset_id -> public.datasets(id) ON DELETE SET NULL (found src_card: %, tgt_card: %, src_col: %, tgt_relid: %, tgt_col: %, confdeltype: %).',
                COALESCE(v_fk_name, '<NONE>'),
                COALESCE(v_fk_src_card, 0),
                COALESCE(v_fk_tgt_card, 0),
                COALESCE(v_fk_src_col, '<NONE>'),
                COALESCE(v_fk_tgt_relid::text, '<NONE>'),
                COALESCE(v_fk_tgt_col, '<NONE>'),
                COALESCE(v_fk_deltype, '<NONE>');
        END IF;

        -- =====================================================================
        -- 3b. Unexpected Unique and Exclusion Constraints & Unique Indexes Validation
        -- =====================================================================
        SELECT COUNT(*) INTO v_unexpected_unique_constraints
        FROM pg_constraint
        WHERE conrelid = 'public.user_active_datasets'::regclass
          AND contype IN ('u', 'x');

        IF v_unexpected_unique_constraints IS DISTINCT FROM 0 THEN
            RAISE EXCEPTION 'Validation Failed: public.user_active_datasets contains % unexpected unique or exclusion constraints.',
                v_unexpected_unique_constraints;
        END IF;

        SELECT COUNT(*) INTO v_unexpected_unique_indexes
        FROM pg_index
        WHERE indrelid = 'public.user_active_datasets'::regclass
          AND indisunique = true
          AND NOT indisprimary;

        IF v_unexpected_unique_indexes IS DISTINCT FROM 0 THEN
            RAISE EXCEPTION 'Validation Failed: public.user_active_datasets contains % unexpected unique indexes.',
                v_unexpected_unique_indexes;
        END IF;

        -- =====================================================================
        -- 4. Check Constraint Count, Identity, convalidated = TRUE, and Complete Semantic Logic
        -- =====================================================================
        SELECT COUNT(*) INTO v_chk_count
        FROM pg_constraint
        WHERE conrelid = 'public.user_active_datasets'::regclass
          AND contype = 'c';

        IF v_chk_count IS DISTINCT FROM 2 THEN
            RAISE EXCEPTION 'Validation Failed: public.user_active_datasets must have exactly 2 check constraints (found %).',
                COALESCE(v_chk_count, 0);
        END IF;

        -- 4a. Constraint chk_user_id_non_empty
        SELECT COUNT(*) INTO v_chk1_count
        FROM pg_constraint
        WHERE conrelid = 'public.user_active_datasets'::regclass
          AND contype = 'c'
          AND conname = 'chk_user_id_non_empty';

        IF v_chk1_count IS DISTINCT FROM 1 THEN
            RAISE EXCEPTION 'Validation Failed: Check constraint chk_user_id_non_empty must exist exactly once (found %).',
                COALESCE(v_chk1_count, 0);
        END IF;

        SELECT
            c.convalidated,
            cardinality(c.conkey),
            att.attname,
            pg_get_expr(c.conbin, c.conrelid)
        INTO
            v_chk1_validated,
            v_chk1_col_card,
            v_chk1_col_name,
            v_chk1_raw_expr
        FROM pg_constraint c
        LEFT JOIN pg_attribute att
          ON att.attrelid = c.conrelid AND att.attnum = c.conkey[1]
        WHERE c.conrelid = 'public.user_active_datasets'::regclass
          AND c.contype = 'c'
          AND c.conname = 'chk_user_id_non_empty';

        IF v_chk1_validated IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'Validation Failed: Check constraint chk_user_id_non_empty is marked NOT VALID (convalidated = false).';
        END IF;

        IF v_chk1_col_card IS DISTINCT FROM 1 OR v_chk1_col_name IS DISTINCT FROM 'user_id' THEN
            RAISE EXCEPTION 'Validation Failed: Constraint chk_user_id_non_empty must constrain strictly single column user_id (found % columns, column: %).',
                COALESCE(v_chk1_col_card, 0), COALESCE(v_chk1_col_name, '<NONE>');
        END IF;

        v_chk1_expr := trim(regexp_replace(lower(v_chk1_raw_expr), '\s+', ' ', 'g'));

        -- Verify expression strictly matches character length of trimmed user_id > 0 with NO additional logic
        IF v_chk1_expr IS NULL
           OR v_chk1_expr ~* '\m(and|or|not)\M'
           OR (
               v_chk1_expr !~* '^\s*\(+\s*(char_length|length)\s*\(\s*(btrim|trim)\s*\(\s*(both\s+from\s+)?user_id\s*\)\s*\)\s*>\s*0\s*\)+\s*$'
               AND v_chk1_expr !~* '^\s*(char_length|length)\s*\(\s*(btrim|trim)\s*\(\s*(both\s+from\s+)?user_id\s*\)\s*\)\s*>\s*0\s*$'
           ) THEN
            RAISE EXCEPTION 'Validation Failed: Constraint chk_user_id_non_empty expression is invalid or contains extra logic: %',
                COALESCE(v_chk1_raw_expr, '<NULL>');
        END IF;

        -- 4b. Constraint chk_user_active_state_consistency
        SELECT COUNT(*) INTO v_chk2_count
        FROM pg_constraint
        WHERE conrelid = 'public.user_active_datasets'::regclass
          AND contype = 'c'
          AND conname = 'chk_user_active_state_consistency';

        IF v_chk2_count IS DISTINCT FROM 1 THEN
            RAISE EXCEPTION 'Validation Failed: Check constraint chk_user_active_state_consistency must exist exactly once (found %).',
                COALESCE(v_chk2_count, 0);
        END IF;

        -- Verify catalog columns constrained: must be strictly and solely {active_dataset_id, explicitly_cleared, is_sample}
        SELECT ARRAY_AGG(att.attname ORDER BY att.attname) INTO v_chk2_cols
        FROM pg_constraint c
        CROSS JOIN LATERAL unnest(c.conkey) AS cols(attnum)
        JOIN pg_attribute att
          ON att.attrelid = 'public.user_active_datasets'::regclass
         AND att.attnum = cols.attnum
        WHERE c.conrelid = 'public.user_active_datasets'::regclass
          AND c.contype = 'c'
          AND c.conname = 'chk_user_active_state_consistency';

        IF v_chk2_cols IS DISTINCT FROM ARRAY['active_dataset_id', 'explicitly_cleared', 'is_sample'] THEN
            RAISE EXCEPTION 'Validation Failed: Constraint chk_user_active_state_consistency must constrain exactly {active_dataset_id, explicitly_cleared, is_sample} (found %)...',
                COALESCE(v_chk2_cols::text, '<NONE>');
        END IF;

        SELECT
            c.convalidated,
            pg_get_expr(c.conbin, c.conrelid)
        INTO
            v_chk2_validated,
            v_chk2_raw_expr
        FROM pg_constraint c
        WHERE c.conrelid = 'public.user_active_datasets'::regclass
          AND c.contype = 'c'
          AND c.conname = 'chk_user_active_state_consistency';

        IF v_chk2_validated IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'Validation Failed: Check constraint chk_user_active_state_consistency is marked NOT VALID (convalidated = false).';
        END IF;

        -- Normalize whitespace, lowercase, and parens
        v_chk2_expr := trim(regexp_replace(lower(v_chk2_raw_expr), '[\s\(\)]+', ' ', 'g'));

        -- Split by top-level ' or ' using explicit output-column alias
        SELECT array_agg(trim(parts.branch_text)) INTO v_chk2_branches
        FROM unnest(string_to_array(v_chk2_expr, ' or ')) AS parts(branch_text);

        -- Strict check: must contain exactly 4 OR branches
        IF cardinality(v_chk2_branches) IS DISTINCT FROM 4 THEN
            RAISE EXCEPTION 'Validation Failed: Constraint chk_user_active_state_consistency must contain exactly 4 OR branches (found % in expression "%").',
                COALESCE(cardinality(v_chk2_branches), 0), v_chk2_raw_expr;
        END IF;

        -- Initialize state match counters
        v_s1_cnt := 0;
        v_s2_cnt := 0;
        v_s3_cnt := 0;
        v_s4_cnt := 0;

        -- Strict semantic conjunct validation for each branch:
        -- Every branch must contain EXACTLY 3 conjuncts when split on ' and '.
        -- Any additional predicate (including other columns or extraneous logic) causes cardinality > 3 and fails.
        -- Any altered or unapproved predicate produces <INVALID:...> and fails.
        FOR v_branch_idx IN 1 .. cardinality(v_chk2_branches) LOOP
            v_curr_branch := v_chk2_branches[v_branch_idx];

            SELECT array_agg(trim(parts.conjunct_text)) INTO v_conjuncts
            FROM unnest(string_to_array(v_curr_branch, ' and ')) AS parts(conjunct_text);

            IF cardinality(v_conjuncts) IS DISTINCT FROM 3 THEN
                RAISE EXCEPTION 'Validation Failed: Constraint chk_user_active_state_consistency branch % has % conjuncts, expected exactly 3 (branch: "%").',
                    v_branch_idx, COALESCE(cardinality(v_conjuncts), 0), v_curr_branch;
            END IF;

            -- Canonicalize each conjunct using explicit subquery and explicit aggregate sorting:
            -- Accepts both verbose SQL (col = true/false) and PostgreSQL simplified forms (col / not col)
            SELECT array_agg(
                normalized.canonical_predicate
                ORDER BY normalized.canonical_predicate
            ) INTO v_canon_conjuncts
            FROM (
                SELECT
                    CASE
                        WHEN parts.conjunct_text = 'explicitly_cleared = true' OR parts.conjunct_text = 'explicitly_cleared is true' OR parts.conjunct_text = 'explicitly_cleared' THEN 'explicitly_cleared'
                        WHEN parts.conjunct_text = 'explicitly_cleared = false' OR parts.conjunct_text = 'explicitly_cleared is false' OR parts.conjunct_text = 'not explicitly_cleared' THEN 'not explicitly_cleared'
                        WHEN parts.conjunct_text = 'is_sample = true' OR parts.conjunct_text = 'is_sample is true' OR parts.conjunct_text = 'is_sample' THEN 'is_sample'
                        WHEN parts.conjunct_text = 'is_sample = false' OR parts.conjunct_text = 'is_sample is false' OR parts.conjunct_text = 'not is_sample' THEN 'not is_sample'
                        WHEN parts.conjunct_text = 'active_dataset_id is null' THEN 'active_dataset_id is null'
                        WHEN parts.conjunct_text = 'active_dataset_id is not null' THEN 'active_dataset_id is not null'
                        ELSE '<INVALID:' || parts.conjunct_text || '>'
                    END AS canonical_predicate
                FROM unnest(v_conjuncts) AS parts(conjunct_text)
            ) normalized;

            IF EXISTS (
                SELECT 1
                FROM unnest(v_canon_conjuncts) AS parts(canonical_predicate)
                WHERE parts.canonical_predicate LIKE '<INVALID:%'
            ) THEN
                RAISE EXCEPTION 'Validation Failed: Constraint chk_user_active_state_consistency branch % contains unapproved predicate: %',
                    v_branch_idx, v_canon_conjuncts;
            END IF;

            -- Match sorted canonical array against the 4 approved state combinations:
            -- State 1: explicitly_cleared = TRUE,  active_dataset_id IS NULL,     is_sample = FALSE
            -- State 2: explicitly_cleared = FALSE, active_dataset_id IS NULL,     is_sample = TRUE
            -- State 3: explicitly_cleared = FALSE, active_dataset_id IS NOT NULL, is_sample = FALSE
            -- State 4: explicitly_cleared = FALSE, active_dataset_id IS NULL,     is_sample = FALSE
            IF v_canon_conjuncts = ARRAY['active_dataset_id is null', 'explicitly_cleared', 'not is_sample'] THEN
                v_s1_cnt := v_s1_cnt + 1;
            ELSIF v_canon_conjuncts = ARRAY['active_dataset_id is null', 'is_sample', 'not explicitly_cleared'] THEN
                v_s2_cnt := v_s2_cnt + 1;
            ELSIF v_canon_conjuncts = ARRAY['active_dataset_id is not null', 'not explicitly_cleared', 'not is_sample'] THEN
                v_s3_cnt := v_s3_cnt + 1;
            ELSIF v_canon_conjuncts = ARRAY['active_dataset_id is null', 'not explicitly_cleared', 'not is_sample'] THEN
                v_s4_cnt := v_s4_cnt + 1;
            ELSE
                RAISE EXCEPTION 'Validation Failed: Constraint chk_user_active_state_consistency branch % has unapproved predicate combination: %',
                    v_branch_idx, v_canon_conjuncts;
            END IF;
        END LOOP;

        IF v_s1_cnt IS DISTINCT FROM 1
           OR v_s2_cnt IS DISTINCT FROM 1
           OR v_s3_cnt IS DISTINCT FROM 1
           OR v_s4_cnt IS DISTINCT FROM 1 THEN
            RAISE EXCEPTION 'Validation Failed: Constraint chk_user_active_state_consistency must strictly match all 4 approved states exactly once (counts: S1=%, S2=%, S3=%, S4=%).',
                v_s1_cnt, v_s2_cnt, v_s3_cnt, v_s4_cnt;
        END IF;

        -- =====================================================================
        -- 5. Required Partial Index Validation (pg_index, pg_class, pg_am, pg_attribute)
        -- =====================================================================
        SELECT COUNT(*) INTO v_idx_count
        FROM pg_class c_idx
        JOIN pg_index i ON i.indexrelid = c_idx.oid
        WHERE c_idx.relnamespace = 'public'::regnamespace
          AND c_idx.relname = 'idx_user_active_datasets_active_id'
          AND i.indrelid = 'public.user_active_datasets'::regclass;

        IF v_idx_count IS DISTINCT FROM 1 THEN
            RAISE EXCEPTION 'Validation Failed: Index idx_user_active_datasets_active_id on public.user_active_datasets must exist exactly once (found %).',
                COALESCE(v_idx_count, 0);
        END IF;

        SELECT
            am.amname,
            i.indisvalid,
            i.indisready,
            i.indisunique,
            i.indnatts,
            i.indnkeyatts,
            att.attname,
            pg_get_expr(i.indpred, i.indrelid)
        INTO
            v_idx_am,
            v_idx_is_valid,
            v_idx_is_ready,
            v_idx_is_unique,
            v_idx_natts,
            v_idx_nkeyatts,
            v_idx_attname,
            v_idx_raw_pred
        FROM pg_class c_idx
        JOIN pg_index i ON i.indexrelid = c_idx.oid
        JOIN pg_am am ON am.oid = c_idx.relam
        LEFT JOIN pg_attribute att
          ON att.attrelid = c_idx.oid AND att.attnum = 1
        WHERE c_idx.relnamespace = 'public'::regnamespace
          AND c_idx.relname = 'idx_user_active_datasets_active_id'
          AND i.indrelid = 'public.user_active_datasets'::regclass;

        IF v_idx_am IS DISTINCT FROM 'btree'
           OR v_idx_is_valid IS DISTINCT FROM true
           OR v_idx_is_ready IS DISTINCT FROM true
           OR v_idx_is_unique IS DISTINCT FROM false
           OR v_idx_natts IS DISTINCT FROM 1
           OR v_idx_nkeyatts IS DISTINCT FROM 1
           OR v_idx_attname IS DISTINCT FROM 'active_dataset_id'
           OR v_idx_raw_pred IS NULL
           OR trim(regexp_replace(lower(v_idx_raw_pred), '[\s\(\)]+', ' ', 'g')) IS DISTINCT FROM 'active_dataset_id is not null' THEN
            RAISE EXCEPTION 'Validation Failed: Index idx_user_active_datasets_active_id does not satisfy catalog requirements (am: %, valid: %, ready: %, unique: %, natts: %, nkeyatts: %, col: %, pred: %).',
                COALESCE(v_idx_am, '<NONE>'),
                COALESCE(v_idx_is_valid::text, '<NONE>'),
                COALESCE(v_idx_is_ready::text, '<NONE>'),
                COALESCE(v_idx_is_unique::text, '<NONE>'),
                COALESCE(v_idx_natts, 0),
                COALESCE(v_idx_nkeyatts, 0),
                COALESCE(v_idx_attname, '<NONE>'),
                COALESCE(v_idx_raw_pred, '<NONE>');
        END IF;

        -- =====================================================================
        -- 5b. Trigger Validation (Reject User-Defined Triggers)
        -- =====================================================================
        SELECT COUNT(*) INTO v_unexpected_triggers
        FROM pg_trigger
        WHERE tgrelid = 'public.user_active_datasets'::regclass
          AND NOT tgisinternal;

        IF v_unexpected_triggers IS DISTINCT FROM 0 THEN
            RAISE EXCEPTION 'Validation Failed: public.user_active_datasets has % unexpected user-defined triggers.',
                v_unexpected_triggers;
        END IF;

        -- =====================================================================
        -- 6. Row Level Security & Policy Security Validation
        -- =====================================================================
        SELECT COALESCE(c.relrowsecurity, false) INTO v_rls_enabled
        FROM pg_class c
        WHERE c.relnamespace = 'public'::regnamespace
          AND c.relname = 'user_active_datasets';

        IF v_rls_enabled IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'Validation Failed: Row Level Security is NOT enabled on public.user_active_datasets.';
        END IF;

        SELECT COUNT(*) INTO v_bad_policies
        FROM pg_policies
        WHERE schemaname = 'public'
          AND tablename = 'user_active_datasets';

        IF v_bad_policies IS DISTINCT FROM 0 THEN
            RAISE EXCEPTION 'Security Validation Failed: public.user_active_datasets has % RLS policies, expected exactly 0 (strict default-deny).',
                v_bad_policies;
        END IF;

        RAISE NOTICE 'Pre-flight validation passed: public.user_active_datasets exists and strictly matches all required specifications.';

    ELSE
        -- =====================================================================
        -- 7. Table does not exist: create it using approved schema
        -- =====================================================================
        CREATE TABLE public.user_active_datasets (
            user_id TEXT PRIMARY KEY,
            active_dataset_id TEXT REFERENCES public.datasets(id) ON DELETE SET NULL,
            is_sample BOOLEAN NOT NULL DEFAULT FALSE,
            explicitly_cleared BOOLEAN NOT NULL DEFAULT FALSE,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT chk_user_id_non_empty CHECK (char_length(trim(user_id)) > 0),
            CONSTRAINT chk_user_active_state_consistency CHECK (
                (explicitly_cleared = TRUE AND active_dataset_id IS NULL AND is_sample = FALSE) OR
                (explicitly_cleared = FALSE AND active_dataset_id IS NULL AND is_sample = TRUE) OR
                (explicitly_cleared = FALSE AND active_dataset_id IS NOT NULL AND is_sample = FALSE) OR
                (explicitly_cleared = FALSE AND active_dataset_id IS NULL AND is_sample = FALSE)
            )
        );

        CREATE INDEX idx_user_active_datasets_active_id
            ON public.user_active_datasets (active_dataset_id)
            WHERE active_dataset_id IS NOT NULL;

        ALTER TABLE public.user_active_datasets ENABLE ROW LEVEL SECURITY;

        RAISE NOTICE 'Table public.user_active_datasets created successfully with all required constraints, partial index, and RLS.';
    END IF;
END $$;

-- ==============================================================================
-- 8. Migration Tracking Validation
-- ==============================================================================
DO $$
DECLARE
    v_m_name TEXT;
BEGIN
    INSERT INTO public.schema_migrations (version, name, applied_at)
    VALUES ('004', 'user_active_datasets', now())
    ON CONFLICT (version) DO NOTHING;

    SELECT name INTO v_m_name
    FROM public.schema_migrations
    WHERE version = '004'
    FOR SHARE;

    IF v_m_name IS DISTINCT FROM 'user_active_datasets' THEN
        RAISE EXCEPTION 'Migration Tracking Conflict: Migration version 004 already exists with invalid name "%", expected "user_active_datasets".',
            COALESCE(v_m_name, '<NULL>');
    ELSE
        RAISE NOTICE 'Migration 004 (user_active_datasets) verified in public.schema_migrations.';
    END IF;
END $$;

COMMIT;
