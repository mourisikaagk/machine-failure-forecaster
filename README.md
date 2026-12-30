# Workshop Machine Failure Forecaster (v2.1 — Icon-Based Rail Navigation & Upgraded AI Assistant)

A complete, ML-powered **dark industrial** predictive-maintenance platform built with **Flask**, **SQLite**, **scikit-learn**, **ReportLab (PDF)**, **OpenPyXL (Excel)**, and an offline high-DPI **HTML5 Canvas** visualization engine — powered by the **real NASA IMS Bearing Run-to-Failure Dataset** (`1st_test`, `2nd_test`, `3rd_test` / `4th_test/txt`).

---

## Navigation — Fixed Left Icon-Based Navigation Rail (8 Main Sections)

- **Icon-only by default (`68px`)** with descriptive hover tooltips and an active-section indicator bar.
- **Expand/collapse toggle** smoothly expands the rail (`244px`) to display icons + full section titles (preference saved in `localStorage`).
- **Responsive mobile drawer** triggered from the header menu button on smaller screens.
- Preserves **browser Back/Forward hash routing**, **Global Alert Centre** (top-right), and **Global AI Maintenance Assistant** (bottom-right) across all eight sections:

1. **Command Centre** — 8 live KPI cards, health donut, failure probability & RUL overviews, machine risk ranking, recent activity timeline, and 8-module launcher.
2. **Asset Observatory** — Machine inventory cards, synchronized historical **Machine Replay** (Play/Pause, Step Back/Forward, 0.5x–4x speed, date range filter), interactive **Bearing Digital Twin** (data-driven SVG representation), and **Multi-Machine Comparison**.
3. **Risk Forecast** — Configurable failure-risk thresholds (default: Healthy `<30%`, Warning `30–70%`, Critical `≥70%`), risk distribution, global feature importance, and normalised risk prioritisation.
4. **Lifecycle Intelligence** — 5 documented **Degradation Stages** (`Healthy`, `Early`, `Moderate`, `Severe`, `Near failure`), statistical & FFT/Hilbert fault-frequency trends (BPFO/BPFI/BSF @ 20 kHz), separate **RUL Regression** with 80% CI & EOL estimate, and **Failure Event Timeline** distinguishing `Actual Recorded` vs `Model-Inferred` events.
5. **Maintenance Operations** — Full inspection CRUD (`Pending`, `Scheduled`, `In Progress`, `Completed`, `Overdue`), technician assignments, maintenance history with cost tracking, configurable **Maintenance Cost Analysis**, **Human Override Audit Log**, and PDF/CSV export.
6. **Scenario Lab** — Interactive **What-If Simulation** (delay hours, vibration %, load %, preventive maintenance reset), before/after chart, save/rename/delete scenarios, read-only guarantee (original dataset untouched).
7. **Data & Model Studio** — CSV/TSV/TXT upload with validation/preview/quality report & dataset registry, 4 Failure Classifiers & 4 RUL Regressors comparison, ROC/PR/scatter plots, **Model Drift Detection (PSI)**, active **Model Versions**, and training history.
8. **Insights & Reports** — Operational health, degradation stage & alert summaries plus **PDF**, **CSV**, and **Excel (`.xlsx`)** exports.

**Global Always-On Controls:**
- **Global Alert Centre** (top-right bell with real unread badge, search, severity/read filters, mark read, mark all read, acknowledge, jump to machine).
- **Global AI Maintenance Assistant** (bottom-right floating button across all 8 sections):
  - Repaired structured intent router covering inspection priority, failure probability, RUL, machine comparisons (explicit IDs & top-two), unknown asset detection, status counts/filters, alerts, inspections, completed maintenance, costs, model performance, RUL regression, PSI drift, active dataset, and NASA IMS limitations.
  - Zero hardcoded machine IDs — dynamic suggested questions via `/api/assistant/suggestions`.
  - Typing indicator, duplicate-submit guard, clear conversation control, safe markdown formatting, clickable machine links opening Asset Observatory, and optional `OPENAI_API_KEY` support with automatic fallback notice.
- **Header Utilities:** Global search, live date/time clock, persistent risk threshold Settings modal, Operator Profile modal.

---

## Dark Industrial Colour Palette (Preserved)

`#0B1220` background • `#111827` nav surfaces • `#172338` cards • `#3B82F6` accent • `#22C55E` healthy • `#F59E0B` warning • `#EF4444` critical • white text • light grey secondary text.

---

## Setup & Exact Windows PowerShell Commands

```powershell
# 1. Stop any older Flask server still occupying port 5000 (important!)
Get-NetTCPConnection -LocalPort 5000 -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }

# 2. Go to the project folder
cd "C:\Users\Mouriska\.gemini\antigravity\scratch\workshop_forecaster"

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run full automated tests
python -m pytest -v

# 5. Start the application
python app.py
```

Open **http://127.0.0.1:5000** (press `Ctrl + Shift + R` if you visited an earlier version).

---

## Key Limitations & Transparency

- NASA IMS has **3 independent test-to-failure experiments** (12 bearings, 4 confirmed failures). `3rd_test.rar` (`4th_test/txt`) contains 6,324 actual snapshots (all processed).
- **Temperature** is absent from NASA IMS (`N/A`); dual-axis X/Y data exists only in Test 1.
- RUL targets are capped at **120 operating hours** (shutdown gaps `> 30 min` excluded). Survived bearings are right-censored.
- Digital Twin is a data-driven representation (not connected to live physical sensors).
- What-If simulations illustrate directional model sensitivity and do not alter dataset observations.
- Cost estimates depend strictly on user-defined assumptions (not guaranteed financial savings).
- Model Drift (PSI) detects input distribution shift — it does not prove accuracy dropped without labelled outcomes.
