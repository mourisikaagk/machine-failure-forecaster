"""SQLite persistence layer with transaction safety for inspections, alerts, uploads, maintenance & predictions."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import sqlite3

from config import DB_PATH


def utc_now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def get_connection(db_path=None):
    path = str(db_path or DB_PATH)
    con = sqlite3.connect(path, timeout=15)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = WAL")
    return con


@contextmanager
def db_session(db_path=None):
    con = get_connection(db_path)
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db(db_path=None):
    with db_session(db_path) as con:
        con.executescript("""
            CREATE TABLE IF NOT EXISTS datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                filename TEXT,
                source_type TEXT NOT NULL, -- 'ims_real' | 'uploaded_csv' | 'legacy_csv'
                schema_type TEXT NOT NULL, -- 'ims_features' | 'vibration_csv' | 'legacy_pdm'
                row_count INTEGER NOT NULL DEFAULT 0,
                machine_count INTEGER NOT NULL DEFAULT 0,
                start_time TEXT,
                end_time TEXT,
                columns_json TEXT,
                validation_json TEXT,
                is_active INTEGER NOT NULL DEFAULT 0,
                notes TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                machine_id TEXT NOT NULL,
                machine_label TEXT,
                priority TEXT NOT NULL CHECK(priority IN ('Critical','High','Medium','Low')),
                status TEXT NOT NULL DEFAULT 'Pending',
                suggested_date TEXT,
                scheduled_date TEXT,
                technician TEXT DEFAULT 'Unassigned',
                risk_score REAL,
                rul_hours REAL,
                recommended_action TEXT,
                notes TEXT DEFAULT '',
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                completed_at TEXT
            );

            CREATE TABLE IF NOT EXISTS maintenance_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                machine_id TEXT NOT NULL,
                action_type TEXT NOT NULL, -- 'Inspection' | 'Reset' | 'Bearing Replacement' | 'Lubrication' | 'Calibration'
                performed_by TEXT,
                notes TEXT,
                cost REAL DEFAULT 0.0,
                reset_baseline INTEGER NOT NULL DEFAULT 0,
                performed_at TEXT NOT NULL DEFAULT (datetime('now')),
                inspection_id INTEGER REFERENCES inspections(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dedup_key TEXT UNIQUE,
                dataset_id INTEGER REFERENCES datasets(id) ON DELETE CASCADE,
                machine_id TEXT NOT NULL,
                severity TEXT NOT NULL, -- 'Healthy' | 'Informational' | 'Warning' | 'Critical'
                alert_type TEXT NOT NULL,
                message TEXT NOT NULL,
                recommended_action TEXT NOT NULL,
                metric_value REAL,
                threshold_value REAL,
                data_timestamp TEXT,
                is_read INTEGER NOT NULL DEFAULT 0,
                acknowledged INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER REFERENCES datasets(id) ON DELETE CASCADE,
                machine_id TEXT NOT NULL,
                data_timestamp TEXT NOT NULL,
                failure_prob REAL NOT NULL,
                rul_hours REAL,
                rul_low REAL,
                rul_high REAL,
                health_index REAL,
                status TEXT NOT NULL,
                model_name TEXT,
                horizon_hours REAL,
                top_factors_json TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            -- Preserved original human override / decision audit log
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recorded_at TEXT NOT NULL DEFAULT (datetime('now')),
                machine_id TEXT NOT NULL,
                data_date TEXT,
                decision TEXT NOT NULL CHECK(decision IN ('Accept','Inspect anyway','Dismiss')),
                reason TEXT NOT NULL
            );

            -- User-configurable maintenance cost assumptions
            CREATE TABLE IF NOT EXISTS cost_settings (
                id INTEGER PRIMARY KEY CHECK(id = 1),
                inspection_cost REAL NOT NULL DEFAULT 250.0,
                preventive_cost REAL NOT NULL DEFAULT 1200.0,
                downtime_cost_per_hour REAL NOT NULL DEFAULT 650.0,
                emergency_repair_cost REAL NOT NULL DEFAULT 5800.0,
                planned_downtime_hours REAL NOT NULL DEFAULT 2.5,
                emergency_downtime_hours REAL NOT NULL DEFAULT 14.0,
                currency TEXT NOT NULL DEFAULT 'USD',
                updated_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            INSERT OR IGNORE INTO cost_settings (id) VALUES (1);

            -- Saved what-if scenario simulations
            CREATE TABLE IF NOT EXISTS scenario_simulations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                machine_id TEXT NOT NULL,
                scenario_name TEXT NOT NULL,
                params_json TEXT NOT NULL,
                baseline_json TEXT NOT NULL,
                simulated_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            -- Model drift monitoring history
            CREATE TABLE IF NOT EXISTS drift_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER REFERENCES datasets(id) ON DELETE CASCADE,
                dataset_name TEXT,
                overall_psi REAL NOT NULL,
                severity TEXT NOT NULL,
                drifted_features INTEGER NOT NULL DEFAULT 0,
                missing_rate_delta REAL NOT NULL DEFAULT 0.0,
                summary_json TEXT,
                checked_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            -- Model training history log
            CREATE TABLE IF NOT EXISTS model_training_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_type TEXT NOT NULL,
                selected_model TEXT NOT NULL,
                primary_metric_name TEXT,
                primary_metric_value REAL,
                dataset_rows INTEGER,
                notes TEXT,
                trained_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            -- Configurable application settings (risk thresholds, preferences)
            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            -- Active & historical model version registry
            CREATE TABLE IF NOT EXISTS model_versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                version_tag TEXT NOT NULL,
                model_role TEXT NOT NULL, -- 'Failure Classifier' | 'RUL Regressor'
                algorithm TEXT NOT NULL,
                dataset_name TEXT,
                artifact_path TEXT,
                metrics_json TEXT,
                status TEXT NOT NULL DEFAULT 'Active',
                trained_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE INDEX IF NOT EXISTS idx_alerts_machine ON alerts(machine_id);
            CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts(severity);
            CREATE INDEX IF NOT EXISTS idx_inspections_status ON inspections(status);
            CREATE INDEX IF NOT EXISTS idx_inspections_machine ON inspections(machine_id);
            CREATE INDEX IF NOT EXISTS idx_pred_history_machine ON prediction_history(machine_id);
            CREATE INDEX IF NOT EXISTS idx_drift_dataset ON drift_history(dataset_id);
            CREATE INDEX IF NOT EXISTS idx_scenarios_machine ON scenario_simulations(machine_id);
        """)
        # Safe additive migrations for existing SQLite databases created by v1
        alert_cols = {r[1] for r in con.execute("PRAGMA table_info(alerts)").fetchall()}
        if "is_read" not in alert_cols:
            con.execute("ALTER TABLE alerts ADD COLUMN is_read INTEGER NOT NULL DEFAULT 0")
        maint_cols = {r[1] for r in con.execute("PRAGMA table_info(maintenance_records)").fetchall()}
        if "cost" not in maint_cols:
            con.execute("ALTER TABLE maintenance_records ADD COLUMN cost REAL DEFAULT 0.0")
        # Relax CHECK constraint on existing inspections table if old 3-status constraint is present
        insp_sql = con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='inspections'").fetchone()
        if insp_sql and "CHECK(status IN ('Pending','Scheduled','Completed'))" in (insp_sql[0] or ""):
            con.executescript("""
                CREATE TABLE inspections_new (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    machine_id TEXT NOT NULL,
                    machine_label TEXT,
                    priority TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Pending',
                    suggested_date TEXT,
                    scheduled_date TEXT,
                    technician TEXT DEFAULT 'Unassigned',
                    risk_score REAL,
                    rul_hours REAL,
                    recommended_action TEXT,
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                    completed_at TEXT
                );
                INSERT INTO inspections_new SELECT * FROM inspections;
                DROP TABLE inspections;
                ALTER TABLE inspections_new RENAME TO inspections;
                CREATE INDEX IF NOT EXISTS idx_inspections_status ON inspections(status);
                CREATE INDEX IF NOT EXISTS idx_inspections_machine ON inspections(machine_id);
            """)


def register_dataset(name, filename, source_type, schema_type, row_count, machine_count,
                     start_time, end_time, columns, validation=None, notes="", is_active=True, db_path=None):
    with db_session(db_path) as con:
        if is_active:
            con.execute("UPDATE datasets SET is_active = 0")
        cur = con.execute("""
            INSERT INTO datasets (name, filename, source_type, schema_type, row_count, machine_count,
                                  start_time, end_time, columns_json, validation_json, is_active, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            name, filename, source_type, schema_type, int(row_count), int(machine_count),
            str(start_time) if start_time else None,
            str(end_time) if end_time else None,
            json.dumps(list(columns)),
            json.dumps(validation or {}),
            1 if is_active else 0,
            notes,
            utc_now_iso(),
        ))
        return cur.lastrowid


def list_datasets(db_path=None):
    with db_session(db_path) as con:
        rows = con.execute("SELECT * FROM datasets ORDER BY id DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["columns"] = json.loads(d.pop("columns_json") or "[]")
            d["validation"] = json.loads(d.pop("validation_json") or "{}")
            d["is_active"] = bool(d["is_active"])
            out.append(d)
        return out


def get_active_dataset(db_path=None):
    with db_session(db_path) as con:
        row = con.execute("SELECT * FROM datasets WHERE is_active = 1 ORDER BY id DESC LIMIT 1").fetchone()
        if not row:
            return None
        d = dict(row)
        d["columns"] = json.loads(d.pop("columns_json") or "[]")
        d["validation"] = json.loads(d.pop("validation_json") or "{}")
        d["is_active"] = bool(d["is_active"])
        return d


def set_active_dataset(dataset_id, db_path=None):
    with db_session(db_path) as con:
        exists = con.execute("SELECT id FROM datasets WHERE id = ?", (int(dataset_id),)).fetchone()
        if not exists:
            return False
        con.execute("UPDATE datasets SET is_active = 0")
        con.execute("UPDATE datasets SET is_active = 1 WHERE id = ?", (int(dataset_id),))
        return True


def get_thresholds(db_path=None):
    """Load persisted risk thresholds, falling back to config defaults (30% / 70%!)."""
    from config import THRESHOLDS
    defaults = dict(THRESHOLDS)
    defaults["prob_warning"] = 0.30
    defaults["prob_critical"] = 0.70
    with db_session(db_path) as con:
        row = con.execute("SELECT value_json FROM app_settings WHERE key = 'thresholds'").fetchone()
        if row:
            try:
                saved = json.loads(row[0])
                for k, v in saved.items():
                    if k in defaults:
                        defaults[k] = float(v)
            except Exception:
                pass
    return defaults


def save_thresholds(updates, db_path=None):
    cur = get_thresholds(db_path=db_path)
    for k in cur:
        if k in updates and updates[k] not in (None, ""):
            cur[k] = float(updates[k])
    if not (0.05 <= cur["prob_warning"] < cur["prob_critical"] <= 0.99):
        raise ValueError("Require 0.05 <= prob_warning < prob_critical <= 0.99.")
    if not (0 < cur["rul_critical_hours"] < cur["rul_warning_hours"] <= 500):
        raise ValueError("Require 0 < rul_critical_hours < rul_warning_hours <= 500.")
    if not (0 < cur["hi_critical"] < cur["hi_warning"] <= 100):
        raise ValueError("Require 0 < hi_critical < hi_warning <= 100.")
    with db_session(db_path) as con:
        con.execute("""
            INSERT INTO app_settings (key, value_json, updated_at)
            VALUES ('thresholds', ?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_at=excluded.updated_at
        """, (json.dumps(cur), utc_now_iso()))
    return cur
