"""Comprehensive automated tests for 8-Section Hybrid Nav Workshop Machine Failure Forecaster."""
import io
import numpy as np
import pandas as pd
import pytest

from app import create_app
from backend.alerts import get_alerts, get_unread_alert_count, sync_alerts_for_fleet, sync_system_alert
from backend.core import classify_status, sustained
from backend.database import init_db, register_dataset
from backend.ims_loader import extract_channel_features, parse_ims_filename_ts


@pytest.fixture()
def client(tmp_path):
    db_file = tmp_path / "test_v2.db"
    application = create_app(db_path=db_file, load_data=True)
    application.config["TESTING"] = True
    with application.test_client() as c:
        yield c


def test_hybrid_nav_eight_sections_and_palette(client):
    html = client.get("/").get_data(as_text=True)
    # Icon-based left navigation rail (collapsed icon-only default, expand/collapse toggle, mobile toggle)
    assert 'id="navRail"' in html
    assert 'id="railNav"' in html
    assert 'id="railToggleBtn"' in html
    assert 'data-expanded="false"' in html
    assert 'id="mobileNavBtn"' in html
    # Global top-right Alert Centre & bottom-right AI Assistant FAB + upgraded controls preserved
    assert 'id="alertDrawer"' in html
    assert 'id="aiFabBtn"' in html
    assert 'id="assistantDrawer"' in html
    assert 'id="clearChatBtn"' in html
    assert 'id="assistantChips"' in html
    # Zero hardcoded machine IDs in template chips
    assert "T1_B3" not in html
    assert "T2_B1" not in html

    js = client.get("/static/js/app.js").get_data(as_text=True)
    for section in (
        "Command Centre", "Asset Observatory", "Risk Forecast", "Lifecycle Intelligence",
        "Maintenance Operations", "Scenario Lab", "Data & Model Studio", "Insights & Reports",
    ):
        assert section in js
    assert "data-tooltip=" in js
    assert "toggleNavRail" in js

    css = client.get("/static/css/styles.css").get_data(as_text=True)
    for token in ("#0B1220", "#111827", "#172338", "#3B82F6", "#22C55E", "#F59E0B", "#EF4444"):
        assert token.lower() in css.lower()


def test_global_alert_centre_read_and_ack(client):
    r = client.get("/api/alerts").get_json()
    assert r["unread_count"] > 0
    aid = r["alerts"][0]["id"]
    assert client.post(f"/api/alerts/{aid}/read").status_code == 200
    assert client.post(f"/api/alerts/{aid}/ack").status_code == 200
    assert client.post("/api/alerts/read-all").get_json()["unread_count"] == 0
    assert client.get("/api/alerts?read_state=unread").get_json()["unread_count"] == 0


def test_configurable_thresholds_and_global_search(client):
    t0 = client.get("/api/settings/thresholds").get_json()["thresholds"]
    assert t0["prob_warning"] == 0.30 and t0["prob_critical"] == 0.70
    assert client.put("/api/settings/thresholds", json={"prob_warning": 0.9, "prob_critical": 0.5}).status_code == 400
    t1 = client.put("/api/settings/thresholds", json={"prob_warning": 0.25, "prob_critical": 0.75}).get_json()["thresholds"]
    assert t1["prob_warning"] == 0.25 and t1["prob_critical"] == 0.75

    sr = client.get("/api/global-search?q=T1_B3").get_json()
    assert len(sr["results"]) >= 1
    assert any(x["machine_id"] == "T1_B3" for x in sr["results"])


def test_command_centre_lifecycle_and_insights(client):
    d = client.get("/api/dashboard").get_json()
    assert d["summary"]["total_machines"] == 12
    assert "risk_ranking" in d and len(d["risk_ranking"]["rankings"]) == 12

    lc = client.get("/api/lifecycle").get_json()
    assert len(lc["machines"]) == 12
    assert sum(x["count"] for x in lc["stage_counts"]) == 12

    ins = client.get("/api/insights").get_json()
    assert ins["workshop_health"]["total_machines"] == 12
    assert "maintenance" in ins and "degradation_stages" in ins


def test_observatory_replay_twin_and_compare(client):
    r1 = client.get("/api/machine/T1_B3").get_json()
    assert r1["capabilities"]["has_xy"] is True and r1["capabilities"]["has_fft"] is True
    assert r1["capabilities"]["has_temperature"] is False and r1["machine"]["eol_estimate"] is not None

    r2 = client.get("/api/machine/T2_B1").get_json()
    assert r2["capabilities"]["has_xy"] is False and all(v is None for v in r2["series"]["rms_y"])

    tw = client.get("/api/machine/T1_B3/twin").get_json()
    assert len(tw["components"]) == 5 and "Digital Representation" in tw["disclaimer"]

    assert client.get("/api/compare?ids=T1_B3").status_code == 400
    cmp_r = client.get("/api/compare?ids=T1_B3,T2_B1").get_json()
    assert len(cmp_r["machines"]) == 2


def test_scenario_lab_crud_and_non_mutation(client):
    before = client.get("/api/machine/T1_B3").get_json()["machine"]
    sim = client.post("/api/machine/T1_B3/what-if", json={"scenario_name": "Initial", "delay_hours": 24, "vibration_change_pct": 40, "save": True})
    assert sim.status_code == 200
    after = client.get("/api/machine/T1_B3").get_json()["machine"]
    assert after["rms"] == before["rms"]

    scs = client.get("/api/scenarios").get_json()["scenarios"]
    assert len(scs) == 1
    sid = scs[0]["id"]
    assert client.put(f"/api/scenarios/{sid}", json={"scenario_name": "Renamed Scenario"}).status_code == 200
    assert client.get("/api/scenarios").get_json()["scenarios"][0]["scenario_name"] == "Renamed Scenario"
    assert client.delete(f"/api/scenarios/{sid}").status_code == 200


def test_maintenance_five_statuses_and_cost(client):
    c = client.post("/api/inspections", json={"machine_id": "T2_B1", "priority": "Critical", "technician": "Alice"}).get_json()
    iid = c["id"]
    for st in ("Scheduled", "In Progress", "Overdue", "Completed"):
        u = client.put(f"/api/inspections/{iid}", json={"status": st})
        assert u.status_code == 200 and u.get_json()["status"] == st
    assert client.delete(f"/api/inspections/{iid}").status_code == 200

    assert client.post("/api/maintenance", json={"machine_id": "T1_B3", "action_type": "Lubrication", "performed_by": "Bob", "cost": 180.5}).status_code == 201
    assert client.put("/api/cost-settings", json={"currency": "USD", "inspection_cost": 300}).status_code == 200
    assert client.get("/api/cost-analysis").get_json()["settings"]["inspection_cost"] == 300.0


def test_models_versions_drift_and_assistant(client):
    res = client.get("/api/results").get_json()
    assert len(res["classification"]["models"]) == 4
    assert len(res["rul_regression"]["models"]) == 4
    assert len(res["model_versions"]) == 2
    assert len(res["training_history"]) >= 2

    dr = client.get("/api/drift?record=true").get_json()
    assert dr["available"] is True and dr["overall_psi"] >= 0

    for q in ("Which machine requires inspection first?", "Lowest RUL?", "Why is T1_B3 critical?", "Compare T1_B3 and T2_B1"):
        r = client.post("/api/assistant", json={"question": q})
        assert r.status_code == 200 and len(r.get_json()["answer"]) > 20


def test_ai_assistant_comprehensive_intents_and_fallbacks(client, tmp_path, monkeypatch):
    import json as _json
    import urllib.error as _uerr
    import urllib.request as _ureq

    # Dynamic suggested questions endpoint
    sug = client.get("/api/assistant/suggestions")
    assert sug.status_code == 200
    assert len(sug.get_json()["suggestions"]) >= 8

    # Ensure tests run without external API key first
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    cases = [
        ("Which machine requires inspection first?", "inspection_priority", "T1_B3"),
        ("Which bearing needs attention?", "inspection_priority", "Risk Score"),
        ("What is the most critical machine?", "inspection_priority", "Rank"),
        ("Which machine has the highest failure probability?", "highest_failure_prob", "Failure Probability"),
        ("Which bearing has the lowest RUL?", "lowest_rul", "Remaining Useful Life"),
        ("Why is T1_B3 critical?", "machine_detail", "T1_B3"),
        ("What is the remaining useful life of T1_B3?", "machine_detail", "operating hours"),
        ("Compare T1_B3 and T2_B1", "compare_machines", "Comparison"),
        ("Compare the two highest-risk machines", "compare_top_two", "Comparison"),
        ("How many machines are critical?", "status_filter_critical", "Critical Assets"),
        ("How many machines are healthy?", "status_filter_healthy", "Healthy Assets"),
        ("Which machines have warning status?", "status_filter_warning", "Warning Status Assets"),
        ("Summarize overall fleet health", "fleet_overview", "Fleet Health Overview"),
        ("Which inspections are pending?", "inspections_pending", "Inspection Planner Status"),
        ("Which inspections are scheduled?", "inspections_scheduled", "Scheduled"),
        ("What maintenance activities were recently completed?", "maintenance_completed", "Completed Maintenance"),
        ("Summarize latest alerts", "alerts_summary", "Alerts"),
        ("Explain model performance", "model_performance", "Random Forest"),
        ("Explain the RUL model", "rul_model", "Ridge Regression"),
        ("What is model drift?", "model_drift", "PSI"),
        ("Explain PSI", "psi_explanation", "0.10"),
        ("Describe the active dataset", "active_dataset", "NASA IMS"),
        ("What are the limitations of the NASA IMS dataset?", "dataset_limitations", "2000 RPM"),
        ("Show maintenance cost summary", "cost_summary", "Preventive"),
        ("What is the status of T9_B9?", "unknown_machine", "not present"),
    ]
    for q, expected_intent, expected_text in cases:
        r = client.post("/api/assistant", json={"question": q})
        assert r.status_code == 200, f"Failed HTTP on: {q}"
        data = r.get_json()
        assert data["intent"] == expected_intent, f"Q={q!r} got intent={data['intent']!r}, expected {expected_intent!r}"
        assert expected_text.lower() in data["answer"].lower(), f"Q={q!r} missing {expected_text!r} in {data['answer']!r}"
        assert data["mode"] == "local_data_engine"

    # Empty question & invalid JSON payloads
    assert client.post("/api/assistant", json={"question": "   "}).status_code == 400
    assert client.post("/api/assistant", data="not json", content_type="application/json").status_code == 400
    assert client.post("/api/assistant", json=["bad"]).status_code == 400

    # No active dataset test
    empty_app = create_app(db_path=tmp_path / "empty_ai.db", load_data=False)
    empty_app.extensions["forecaster_state"]["scored_df"] = pd.DataFrame()
    with empty_app.test_client() as ec:
        r_empty = ec.post("/api/assistant", json={"question": "Which machine requires inspection first?"})
        assert r_empty.status_code == 200
        assert r_empty.get_json()["intent"] == "no_dataset"
        assert "no active dataset" in r_empty.get_json()["answer"].lower()

    # External OpenAI API failure -> graceful local fallback with notice
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-invalid-key-never-exposed")
    def _fail_urlopen(*args, **kwargs):
        raise _uerr.URLError("Simulated network failure")
    monkeypatch.setattr(_ureq, "urlopen", _fail_urlopen)
    r_fb = client.post("/api/assistant", json={"question": "Which machine requires inspection first?"})
    assert r_fb.status_code == 200
    fb_data = r_fb.get_json()
    assert fb_data["mode"] == "local_data_engine_fallback"
    assert "sk-test-invalid-key" not in _json.dumps(fb_data)
    assert "fallback_notice" in fb_data

    # External OpenAI API mocked success
    class _FakeResp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self):
            return _json.dumps({"choices": [{"message": {"content": "Mocked LLM grounded answer for T1_B3."}}]}).encode("utf-8")
    monkeypatch.setattr(_ureq, "urlopen", lambda *a, **k: _FakeResp())
    r_ok = client.post("/api/assistant", json={"question": "Explain T1_B3"})
    assert r_ok.status_code == 200
    ok_data = r_ok.get_json()
    assert ok_data["mode"] == "external_llm"
    assert "T1_B3" in ok_data["machines_referenced"]


def test_reports_pdf_csv_and_excel(client):
    for url in ("/api/reports/health.pdf", "/api/reports/models.pdf", "/api/reports/maintenance.pdf", "/api/reports/comparison.pdf?ids=T1_B3,T2_B1"):
        r = client.get(url)
        assert r.status_code == 200 and r.data.startswith(b"%PDF")

    xl = client.get("/api/reports/workbook.xlsx")
    assert xl.status_code == 200 and xl.data.startswith(b"PK")  # .xlsx zip signature

    for url in ("/api/reports/predictions.csv", "/api/reports/rul.csv", "/api/reports/inspections.csv", "/api/reports/dataset-quality.csv", "/api/reports/comparison.csv?ids=T1_B3,T2_B1"):
        r = client.get(url)
        assert r.status_code == 200 and "text/csv" in r.mimetype


def test_upload_validation_and_signal_helpers(client, tmp_path):
    assert client.post("/api/upload/validate", data={"file": (io.BytesIO(b"a,b\n1,2"), "bad.exe")}).status_code == 400
    assert client.post("/api/upload/validate", data={"file": (io.BytesIO(b"x,y\n1,2\n"), "miss.csv")}).status_code == 400

    rows = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=24, freq="h").astype(str),
        "machine_id": ["M200"] * 24,
        "rms": np.linspace(0.08, 0.25, 24),
    })
    rv = client.post("/api/upload/validate", data={"file": (io.BytesIO(rows.to_csv(index=False).encode()), "m200.csv")}).get_json()
    assert rv["valid"] is True
    assert client.post("/api/upload/process", json={"token": rv["token"], "name": "Uploaded M200"}).status_code == 200
    assert client.get("/api/dashboard").get_json()["summary"]["total_machines"] == 1

    db_file = tmp_path / "al.db"
    init_db(db_file)
    ds = register_dataset("T", "t.csv", "uploaded_csv", "vibration_rms_csv", 1, 1, None, None, ["timestamp", "machine_id", "rms"], db_path=db_file)
    assert sync_system_alert(ds, "FLEET", "model_drift", "Warning", "Drift", "Review", 0.2, 0.1, db_path=db_file) == 1
    assert sync_system_alert(ds, "FLEET", "model_drift", "Warning", "Drift", "Review", 0.2, 0.1, db_path=db_file) == 0
    assert get_unread_alert_count(db_path=db_file) == 1
    assert parse_ims_filename_ts("2004.02.12.10.32.39") is not None
    assert sustained(pd.DataFrame({"machine_id": ["A"] * 5}), [0, 1, 1, 1, 0], n=3).sum() == 1
    assert classify_status(0.80, 50, 90) == "Critical"
    t = np.arange(20480) / 20000.0
    assert extract_channel_features(0.1 * np.sin(2 * np.pi * 236.4 * t), fs=20000)["dominant_freq_hz"] == pytest.approx(236.4, abs=2.0)
