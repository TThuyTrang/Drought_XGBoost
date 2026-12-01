"""SQLite database connection and idempotent auth/audit schema management."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from drought_prediction.data.provinces import STANDARD_PROVINCES

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "drought_app.db"
DB_PATH_ENV_VAR = "DROUGHT_APP_DB_PATH"


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve SQLite database path (explicit arg > env var > default path)."""
    if db_path is not None:
        return Path(db_path)
    env_val = os.environ.get(DB_PATH_ENV_VAR)
    if env_val:
        return Path(env_val)
    return DEFAULT_DB_PATH


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with Row factory and foreign keys enabled."""
    target = resolve_db_path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_schema(db_path: str | Path | None = None) -> Path:
    """Create auth and append-only audit tables/triggers idempotently."""
    target = resolve_db_path(db_path)
    provinces_sql = ", ".join("'" + p.replace("'", "''") + "'" for p in STANDARD_PROVINCES)

    schema_sql = f"""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('ADMIN', 'OFFICER', 'VIEWER')),
            province TEXT,
            full_name TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            failed_attempts INTEGER NOT NULL DEFAULT 0,
            locked_until TEXT,
            is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
            CHECK (
                (role = 'ADMIN' AND province IS NULL)
                OR (
                    role IN ('OFFICER', 'VIEWER')
                    AND province IS NOT NULL
                    AND province IN ({provinces_sql})
                )
            )
        );

        CREATE TABLE IF NOT EXISTS audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            username TEXT NOT NULL,
            role TEXT,
            action TEXT NOT NULL,
            province TEXT,
            detail TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_audit_logs_ts ON audit_logs(ts);
        CREATE INDEX IF NOT EXISTS idx_audit_logs_username ON audit_logs(username);
        CREATE INDEX IF NOT EXISTS idx_audit_logs_action ON audit_logs(action);

        CREATE TRIGGER IF NOT EXISTS trg_audit_logs_no_update
        BEFORE UPDATE ON audit_logs
        BEGIN
            SELECT RAISE(ABORT, 'audit_logs is append-only: UPDATE is forbidden');
        END;

        CREATE TRIGGER IF NOT EXISTS trg_audit_logs_no_delete
        BEFORE DELETE ON audit_logs
        BEGIN
            SELECT RAISE(ABORT, 'audit_logs is append-only: DELETE is forbidden');
        END;

        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            province TEXT NOT NULL CHECK (province IN ({provinces_sql})),
            month TEXT NOT NULL CHECK (month GLOB '[0-9][0-9][0-9][0-9]-[0-1][0-9]'),
            spei3 REAL NOT NULL,
            severity TEXT NOT NULL,
            model TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'NEW' CHECK (status IN ('NEW', 'IN_REVIEW', 'PUBLISHED')),
            source TEXT NOT NULL DEFAULT 'MANUAL' CHECK (source IN ('AI', 'MANUAL')),
            created_by TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_by TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            note TEXT NOT NULL DEFAULT ''
        );

        CREATE UNIQUE INDEX IF NOT EXISTS idx_alerts_active_prov_month
        ON alerts (province, month)
        WHERE status IN ('NEW', 'IN_REVIEW');

        CREATE INDEX IF NOT EXISTS idx_alerts_status_month
        ON alerts (status, month);

        CREATE TABLE IF NOT EXISTS field_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            province TEXT NOT NULL CHECK (province IN ({provinces_sql})),
            month TEXT NOT NULL CHECK (month GLOB '[0-9][0-9][0-9][0-9]-[0-1][0-9]'),
            condition TEXT NOT NULL CHECK (
                condition IN (
                    'Bình thường',
                    'Nứt nẻ nhẹ',
                    'Thiếu nước tưới',
                    'Xâm nhập mặn nặng'
                )
            ),
            note TEXT NOT NULL DEFAULT '' CHECK (length(note) <= 500),
            spei_band_low REAL,
            spei_band_high REAL,
            predicted_spei3 REAL,
            matched INTEGER CHECK (matched IS NULL OR matched IN (0, 1)),
            created_at TEXT NOT NULL,
            UNIQUE(username, province, month)
        );

        CREATE INDEX IF NOT EXISTS idx_field_reports_prov_month
        ON field_reports (province, month);

        CREATE INDEX IF NOT EXISTS idx_field_reports_username
        ON field_reports (username);

        CREATE TABLE IF NOT EXISTS simulation_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            province TEXT NOT NULL CHECK (province IN ({provinces_sql})),
            scenario TEXT NOT NULL DEFAULT 'Tùy chỉnh',
            temp_c REAL NOT NULL,
            precip_mm REAL NOT NULL,
            soil_surface REAL NOT NULL,
            soil_root REAL NOT NULL,
            spei3_xgb REAL NOT NULL,
            spei3_rf REAL NOT NULL,
            spei3_lstm REAL NOT NULL,
            spei3_ensemble REAL NOT NULL,
            severity TEXT NOT NULL,
            lpa_deficit_pct REAL NOT NULL,
            note TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_simulation_logs_prov_created
        ON simulation_logs (province, created_at);

        CREATE TABLE IF NOT EXISTS forecast_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_at TEXT NOT NULL,
            run_by TEXT NOT NULL,
            target_month TEXT NOT NULL CHECK (target_month GLOB '[0-9][0-9][0-9][0-9]-[0-1][0-9]'),
            province TEXT NOT NULL CHECK (province IN ({provinces_sql})),
            spei3_ensemble REAL NOT NULL,
            severity TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_forecast_runs_month_prov
        ON forecast_runs (target_month, province, run_at DESC, id DESC);
    """

    with get_connection(target) as conn:
        conn.executescript(schema_sql)
        user_cols = {
            r["name"] for r in conn.execute("PRAGMA table_info(users)").fetchall()
        }
        if "is_active" not in user_cols:
            conn.execute(
                "ALTER TABLE users ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1 "
                "CHECK (is_active IN (0, 1))"
            )
    return target
