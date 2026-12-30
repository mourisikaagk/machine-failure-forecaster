"""Inspection planning, maintenance history, reset tracking & human override audit log."""
from datetime import datetime, timedelta

from backend.database import db_session, utc_now_iso

VALID_PRIORITIES = ("Critical", "High", "Medium", "Low")
VALID_STATUSES = ("Pending", "Scheduled", "In Progress", "Completed", "Overdue")
VALID_DECISIONS = ("Accept", "Inspect anyway", "Dismiss")


def suggest_priority_and_date(status, prob=0.0, rul_hours=None):
    today = datetime.now().date()
    if status == "Critical" or (rul_hours is not None and rul_hours <= 20):
        return "Critical", (today + timedelta(days=0)).isoformat(), "Immediate bearing inspection & replacement prep"
    if status == "Warning" or (prob is not None and prob >= 0.35):
        return "High", (today + timedelta(days=2)).isoformat(), "Detailed vibration & FFT fault-band inspection"
    if rul_hours is not None and rul_hours <= 72:
        return "Medium", (today + timedelta(days=7)).isoformat(), "Routine lubrication & trend verification"
    return "Low", (today + timedelta(days=14)).isoformat(), "Standard scheduled preventive check"


def seed_initial_inspections(fleet_items, db_path=None):
    """Create initial risk-based inspection suggestions only when the inspections table is empty."""
    with db_session(db_path) as con:
        cnt = con.execute("SELECT COUNT(*) FROM inspections").fetchone()[0]
        if cnt > 0:
            return 0
        created = 0
        # Prioritize critical -> warning -> lowest health
        ranked = sorted(
            fleet_items,
            key=lambda m: (
                {"Critical": 0, "Warning": 1, "Healthy": 2}.get(m["status"], 3),
                -(m.get("failure_prob") or 0.0),
            ),
        )
        for m in ranked:
            if m["status"] in ("Critical", "Warning") or (m.get("health_index") is not None and m["health_index"] < 80):
                prio, sdate, action = suggest_priority_and_date(
                    m["status"], m.get("failure_prob"), m.get("rul_hours")
                )
                con.execute("""
                    INSERT INTO inspections
                    (machine_id, machine_label, priority, status, suggested_date, scheduled_date,
                     technician, risk_score, rul_hours, recommended_action, notes, created_at, updated_at)
                    VALUES (?, ?, ?, 'Pending', ?, NULL, 'Unassigned', ?, ?, ?, ?, ?, ?)
                """, (
                    m["machine_id"], m.get("machine_label", m["machine_id"]), prio, sdate,
                    m.get("failure_prob"), m.get("rul_hours"), action,
                    f"Auto-recommended from active dataset ({m['status']} status).",
                    utc_now_iso(), utc_now_iso(),
                ))
                created += 1
        return created


def list_inspections(status=None, priority=None, search=None, db_path=None):
    clauses = []
    params = []
    if status and status in VALID_STATUSES:
        clauses.append("status = ?")
        params.append(status)
    if priority and priority in VALID_PRIORITIES:
        clauses.append("priority = ?")
        params.append(priority)
    if search:
        s = f"%{search.strip()}%"
        clauses.append("(machine_id LIKE ? OR machine_label LIKE ? OR technician LIKE ? OR notes LIKE ?)")
        params.extend([s, s, s, s])
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    order = """
        ORDER BY
            CASE status WHEN 'Overdue' THEN 0 WHEN 'In Progress' THEN 1 WHEN 'Pending' THEN 2 WHEN 'Scheduled' THEN 3 ELSE 4 END,
            CASE priority WHEN 'Critical' THEN 0 WHEN 'High' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END,
            COALESCE(risk_score, 0) DESC,
            id DESC
    """
    with db_session(db_path) as con:
        rows = con.execute(f"SELECT * FROM inspections {where} {order}", params).fetchall()
        return [dict(r) for r in rows]


def create_inspection(data, db_path=None):
    machine_id = str(data.get("machine_id", "")).strip()
    if not machine_id:
        raise ValueError("machine_id is required")
    priority = str(data.get("priority", "Medium")).strip()
    if priority not in VALID_PRIORITIES:
        raise ValueError(f"priority must be one of {VALID_PRIORITIES}")
    status = str(data.get("status", "Pending")).strip()
    if status not in VALID_STATUSES:
        raise ValueError(f"status must be one of {VALID_STATUSES}")

    now = utc_now_iso()
    completed_at = now if status == "Completed" else None
    with db_session(db_path) as con:
        cur = con.execute("""
            INSERT INTO inspections
            (machine_id, machine_label, priority, status, suggested_date, scheduled_date,
             technician, risk_score, rul_hours, recommended_action, notes, created_at, updated_at, completed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            machine_id,
            str(data.get("machine_label") or machine_id)[:100],
            priority,
            status,
            (data.get("suggested_date") or None),
            (data.get("scheduled_date") or None),
            str(data.get("technician") or "Unassigned").strip()[:80],
            float(data["risk_score"]) if data.get("risk_score") not in (None, "") else None,
            float(data["rul_hours"]) if data.get("rul_hours") not in (None, "") else None,
            str(data.get("recommended_action") or "").strip()[:300],
            str(data.get("notes") or "").strip()[:1000],
            now, now, completed_at,
        ))
        iid = cur.lastrowid
        row = con.execute("SELECT * FROM inspections WHERE id = ?", (iid,)).fetchone()
        return dict(row)


def update_inspection(inspection_id, data, db_path=None):
    with db_session(db_path) as con:
        existing = con.execute("SELECT * FROM inspections WHERE id = ?", (int(inspection_id),)).fetchone()
        if not existing:
            return None
        ex = dict(existing)

        priority = str(data.get("priority", ex["priority"])).strip()
        if priority not in VALID_PRIORITIES:
            raise ValueError(f"priority must be one of {VALID_PRIORITIES}")
        status = str(data.get("status", ex["status"])).strip()
        if status not in VALID_STATUSES:
            raise ValueError(f"status must be one of {VALID_STATUSES}")

        now = utc_now_iso()
        completed_at = ex["completed_at"]
        if status == "Completed" and not completed_at:
            completed_at = now
        elif status != "Completed":
            completed_at = None

        con.execute("""
            UPDATE inspections
            SET priority = ?, status = ?, suggested_date = ?, scheduled_date = ?,
                technician = ?, recommended_action = ?, notes = ?, updated_at = ?, completed_at = ?
            WHERE id = ?
        """, (
            priority,
            status,
            data.get("suggested_date", ex["suggested_date"]) or None,
            data.get("scheduled_date", ex["scheduled_date"]) or None,
            str(data.get("technician", ex["technician"]) or "Unassigned").strip()[:80],
            str(data.get("recommended_action", ex["recommended_action"]) or "").strip()[:300],
            str(data.get("notes", ex["notes"]) or "").strip()[:1000],
            now,
            completed_at,
            int(inspection_id),
        ))

        # Auto-log maintenance record when inspection transitions to Completed
        if ex["status"] != "Completed" and status == "Completed":
            con.execute("""
                INSERT INTO maintenance_records
                (machine_id, action_type, performed_by, notes, reset_baseline, performed_at, inspection_id)
                VALUES (?, 'Inspection', ?, ?, ?, ?, ?)
            """, (
                ex["machine_id"],
                str(data.get("technician", ex["technician"]) or "Unassigned").strip()[:80],
                str(data.get("notes", ex["notes"]) or "Completed scheduled inspection.").strip()[:500],
                1 if data.get("reset_baseline") else 0,
                now,
                int(inspection_id),
            ))
            # Acknowledge open alerts if maintenance reset requested
            if data.get("reset_baseline"):
                con.execute("UPDATE alerts SET acknowledged = 1 WHERE machine_id = ?", (ex["machine_id"],))

        row = con.execute("SELECT * FROM inspections WHERE id = ?", (int(inspection_id),)).fetchone()
        return dict(row)


def delete_inspection(inspection_id, db_path=None):
    with db_session(db_path) as con:
        cur = con.execute("DELETE FROM inspections WHERE id = ?", (int(inspection_id),))
        return cur.rowcount > 0


def add_maintenance_record(data, db_path=None):
    machine_id = str(data.get("machine_id", "")).strip()
    if not machine_id:
        raise ValueError("machine_id is required")
    action_type = str(data.get("action_type", "Maintenance")).strip()[:60]
    reset_baseline = 1 if data.get("reset_baseline") else 0
    now = utc_now_iso()
    with db_session(db_path) as con:
        cur = con.execute("""
            INSERT INTO maintenance_records
            (machine_id, action_type, performed_by, notes, cost, reset_baseline, performed_at, inspection_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            machine_id,
            action_type,
            str(data.get("performed_by") or "Technician").strip()[:80],
            str(data.get("notes") or "").strip()[:500],
            max(0.0, float(data.get("cost") or 0.0)),
            reset_baseline,
            now,
            data.get("inspection_id"),
        ))
        if reset_baseline:
            con.execute("UPDATE alerts SET acknowledged = 1 WHERE machine_id = ?", (machine_id,))
        row = con.execute("SELECT * FROM maintenance_records WHERE id = ?", (cur.lastrowid,)).fetchone()
        return dict(row)


def list_maintenance_records(limit=30, machine_id=None, db_path=None):
    with db_session(db_path) as con:
        if machine_id:
            rows = con.execute(
                "SELECT * FROM maintenance_records WHERE machine_id = ? ORDER BY id DESC LIMIT ?",
                (str(machine_id), int(limit)),
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT * FROM maintenance_records ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]


def add_audit_log(machine_id, data_date, decision, reason, db_path=None):
    if decision not in VALID_DECISIONS:
        raise ValueError(f"Decision must be one of {VALID_DECISIONS}")
    reason = str(reason or "").strip()
    if not reason:
        raise ValueError("Reason is required")
    with db_session(db_path) as con:
        con.execute("""
            INSERT INTO audit_log (recorded_at, machine_id, data_date, decision, reason)
            VALUES (?, ?, ?, ?, ?)
        """, (utc_now_iso(), str(machine_id)[:60], str(data_date or "")[:40], decision, reason[:300]))
        rows = con.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT 25").fetchall()
        return [dict(r) for r in rows]


def list_audit_log(limit=25, db_path=None):
    with db_session(db_path) as con:
        rows = con.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]
