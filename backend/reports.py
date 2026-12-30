"""Professional PDF (ReportLab) and CSV report generator using real live application data."""
import csv
from datetime import datetime, timezone
import io

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


NAVY = colors.HexColor("#0B1220")
CARD = colors.HexColor("#172338")
BLUE = colors.HexColor("#3B82F6")
SLATE = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#F1F5F9")
GREEN = colors.HexColor("#15803D")
AMBER = colors.HexColor("#B45309")
RED = colors.HexColor("#B91C1C")


def _utc_stamp():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _styled_table(data, col_widths=None, header_color=CARD):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), header_color),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8.5),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 7),
        ("TOPPADDING", (0, 0), (-1, 0), 7),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 1), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 5),
    ]))
    return t


def _build_pdf(title, subtitle, sections):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=letter,
        leftMargin=0.55 * inch, rightMargin=0.55 * inch,
        topMargin=0.55 * inch, bottomMargin=0.55 * inch,
        title=title,
    )
    styles = getSampleStyleSheet()
    h_style = ParagraphStyle("H", parent=styles["Heading2"], textColor=CARD, spaceBefore=12, spaceAfter=6, fontSize=12)
    p_style = ParagraphStyle("P", parent=styles["BodyText"], textColor=colors.HexColor("#1E293B"), fontSize=9, leading=13)
    foot_style = ParagraphStyle("F", parent=styles["BodyText"], textColor=SLATE, fontSize=7.5, leading=10)

    banner = Table(
        [[Paragraph(f"<font color='white' size='14'><b>{title}</b></font><br/><font color='#93C5FD' size='8.5'>{subtitle}  |  Generated {_utc_stamp()}</font>", styles["Normal"])]],
        colWidths=[7.4 * inch],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("LEFTPADDING", (0, 0), (-1, -1), 14),
        ("RIGHTPADDING", (0, 0), (-1, -1), 14),
        ("TOPPADDING", (0, 0), (-1, -1), 12),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
        ("LINEBELOW", (0, 0), (-1, -1), 3, BLUE),
    ]))

    story = [banner, Spacer(1, 12)]
    for sec in sections:
        if sec.get("heading"):
            story.append(Paragraph(sec["heading"], h_style))
        if sec.get("text"):
            story.append(Paragraph(sec["text"], p_style))
            story.append(Spacer(1, 6))
        if sec.get("table"):
            story.append(_styled_table(sec["table"], col_widths=sec.get("widths")))
            story.append(Spacer(1, 8))

    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "Workshop Machine Failure Forecaster — Generated directly from active application data and evaluated models. "
        "Offline diagnostic aid only; verify all maintenance actions with certified technicians.",
        foot_style,
    ))
    doc.build(story)
    buf.seek(0)
    return buf.getvalue()


def generate_csv_bytes(headers, rows):
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def build_health_pdf(dataset_meta, machines, rankings, alerts, cost=None):
    crit = sum(1 for m in machines if m["status"] == "Critical")
    warn = sum(1 for m in machines if m["status"] == "Warning")
    ok = sum(1 for m in machines if m["status"] == "Healthy")

    kpi_table = [
        ["Total Monitored", "Healthy", "Warning", "Critical", "Open Alerts", "Dataset Rows"],
        [str(len(machines)), str(ok), str(warn), str(crit),
         str(sum(1 for a in alerts if not a.get("acknowledged"))),
         str(dataset_meta.get("row_count", 0) if dataset_meta else 0)],
    ]
    fleet_rows = [["Rank", "Machine ID", "Status", "Risk Score", "Failure Prob", "Est. RUL", "Health Index", "RMS"]]
    rank_map = {r["machine_id"]: r for r in rankings}
    for m in sorted(machines, key=lambda x: rank_map.get(x["machine_id"], {}).get("rank", 999)):
        rk = rank_map.get(m["machine_id"], {})
        fleet_rows.append([
            f"#{rk.get('rank', '—')}",
            m["machine_id"],
            m["status"],
            f"{rk.get('risk_score', '—')}",
            f"{m.get('failure_prob_pct', '—')}%",
            f"{m.get('rul_hours', '—')} h",
            f"{m.get('health_index', '—')}/100",
            f"{m.get('rms', '—')}",
        ])

    sections = [
        {"heading": "Fleet Summary", "table": kpi_table, "widths": [1.23 * inch] * 6},
        {"heading": "Machine Health & Risk Ranking", "table": fleet_rows, "widths": [0.55*inch, 0.9*inch, 0.8*inch, 0.8*inch, 0.95*inch, 0.85*inch, 1.0*inch, 0.85*inch]},
    ]
    if cost:
        sections.append({
            "heading": "Illustrative Maintenance Cost Scenario (User Assumptions)",
            "text": (
                f"Currency: {cost['settings']['currency']} | "
                f"Preventive Estimate: {cost['preventive']['total_cost']:,.2f} | "
                f"Expected Corrective Estimate: {cost['corrective']['total_cost']:,.2f} | "
                f"Illustrative Savings Delta: {cost['potential_savings_est']:,.2f}."
            ),
        })
    if alerts:
        a_rows = [["Severity", "Machine", "Type", "Timestamp", "Message"]]
        for a in alerts[:12]:
            a_rows.append([a["severity"], a["machine_id"], a["alert_type"], (a.get("data_timestamp") or "")[:16], a["message"][:70]])
        sections.append({"heading": "Recent Alerts", "table": a_rows, "widths": [0.75*inch, 0.75*inch, 1.1*inch, 1.2*inch, 3.6*inch]})

    ds_name = dataset_meta.get("name", "Active Dataset") if dataset_meta else "Active Dataset"
    return _build_pdf("Machine Health & Failure Forecast Report", f"Dataset: {ds_name}", sections)


def build_model_performance_pdf(eval_results, drift=None):
    clf_rows = [["Model", "Test2 F1", "LOEO Acc", "LOEO Prec", "LOEO Recall", "LOEO F1", "ROC-AUC", "PR-AUC", "False Alarms"]]
    for m in eval_results["classification"]["models"]:
        cv = m["loeo_cv"]
        clf_rows.append([
            m["model"], f"{m['test']['f1']*100:.1f}%", f"{cv['accuracy']*100:.1f}%",
            f"{cv['precision']*100:.1f}%", f"{cv['recall']*100:.1f}%", f"{cv['f1']*100:.1f}%",
            str(cv["roc_auc"]), str(cv["pr_auc"]), str(cv["false_alarms"]),
        ])
    reg_rows = [["Model", "Train MAE", "Val MAE", "Test MAE (T2_B1)", "LOBO MAE", "LOBO RMSE", "LOBO R2"]]
    for m in eval_results["rul_regression"]["models"]:
        reg_rows.append([
            m["model"], f"{m['train']['mae']:.2f} h", f"{m['val']['mae']:.2f} h",
            f"{m['test']['mae']:.2f} h", f"{m['lobo_cv']['mae']:.2f} h",
            f"{m['lobo_cv']['rmse']:.2f} h", str(m["lobo_cv"]["r2"]),
        ])
    sections = [
        {
            "heading": "Failure Classification Comparison (Experiment-Level Splits)",
            "text": f"Selected Model: <b>{eval_results['classification']['best_model']}</b> | Horizon: {eval_results['dataset']['horizon_hours']} operating hours.",
            "table": clf_rows,
        },
        {
            "heading": "RUL Regression Comparison (Failed Bearings Only, Separate Model)",
            "text": f"Selected Model: <b>{eval_results['rul_regression']['best_model']}</b> | Capped at {eval_results['dataset']['rul_cap_hours']} operating hours.",
            "table": reg_rows,
        },
    ]
    if drift and drift.get("available"):
        sections.append({
            "heading": "Model Drift Summary (PSI)",
            "text": f"Overall PSI: <b>{drift['overall_psi']}</b> ({drift['severity']} severity) — {drift['drifted_features_count']} feature(s) shifted. {drift['recommendation']}",
        })
    return _build_pdf("ML Model Performance & Drift Report", "NASA IMS Leakage-Free Evaluation", sections)


def build_comparison_pdf(comp):
    rows = [["Machine", "Status", "Risk Rank", "Risk Score", "Fail Prob", "RUL (h)", "HI (/100)", "RMS", "Alerts"]]
    for m in comp["machines"]:
        rows.append([
            m["machine_id"], m["status"], f"#{m.get('risk_rank', '—')}", str(m.get("risk_score", "—")),
            f"{m.get('failure_prob_pct', '—')}%", str(m.get("rul_hours", "—")),
            str(m.get("health_index", "—")), str(m.get("rms", "—")), str(m.get("alert_count", 0)),
        ])
    sections = [
        {"heading": "Side-by-Side Comparison", "table": rows},
        {"heading": "Inspection Priority Recommendation", "text": comp["priority_recommendation"]},
    ]
    return _build_pdf("Machine Comparison Report", f"Comparing {', '.join(m['machine_id'] for m in comp['machines'])}", sections)


def build_maintenance_pdf(inspections, maint_records, cost=None):
    i_rows = [["ID", "Machine", "Priority", "Status", "Technician", "Target Date", "Risk%"]]
    for i in inspections[:40]:
        i_rows.append([
            str(i["id"]), i["machine_id"], i["priority"], i["status"],
            str(i.get("technician") or "Unassigned"),
            str(i.get("scheduled_date") or i.get("suggested_date") or "—"),
            f"{i['risk_score']*100:.1f}%" if i.get("risk_score") is not None else "—",
        ])
    sections = [{"heading": "Inspection Schedule", "table": i_rows}]
    if cost:
        sections.append({
            "heading": "Cost Assumptions & Scenario Summary",
            "text": (
                f"Currency: {cost['settings']['currency']} | Preventive Est: {cost['preventive']['total_cost']:,.2f} | "
                f"Expected Corrective Est: {cost['corrective']['total_cost']:,.2f} | Delta: {cost['potential_savings_est']:,.2f}."
            ),
        })
    if maint_records:
        m_rows = [["Time", "Machine", "Action", "By", "Reset", "Notes"]]
        for m in maint_records[:25]:
            m_rows.append([
                str(m.get("performed_at", ""))[:16], m["machine_id"], m["action_type"],
                str(m.get("performed_by") or ""), "Yes" if m.get("reset_baseline") else "No",
                str(m.get("notes") or "")[:55],
            ])
        sections.append({"heading": "Maintenance History", "table": m_rows})
    return _build_pdf("Maintenance Operations Report", "Inspections, History & Cost Modeling", sections)


def build_excel_workbook(machines, rankings, inspections, alerts):
    """Build a multi-sheet .xlsx operational workbook using openpyxl."""
    import openpyxl
    from openpyxl.styles import Font, PatternFill

    wb = openpyxl.Workbook()
    hdr_fill = PatternFill(start_color="172338", end_color="172338", fill_type="solid")
    hdr_font = Font(bold=True, color="FFFFFF")

    def add_sheet(title, headers, rows, first=False):
        ws = wb.active if first else wb.create_sheet(title=title)
        ws.title = title
        ws.append(headers)
        for col_idx in range(1, len(headers) + 1):
            c = ws.cell(row=1, column=col_idx)
            c.fill = hdr_fill
            c.font = hdr_font
        for r in rows:
            ws.append(r)
        for col in ws.columns:
            max_len = max(len(str(cell.value or "")) for cell in col[:30])
            ws.column_dimensions[col[0].column_letter].width = min(38, max(12, max_len + 3))

    rm = {r["machine_id"]: r for r in rankings}
    add_sheet(
        "Fleet Health",
        ["Rank", "Machine ID", "Experiment", "Status", "Risk Score", "Fail Prob %", "Est RUL (h)", "Health Index", "RMS", "Defect Type"],
        [[rm.get(m["machine_id"], {}).get("rank"), m["machine_id"], m["experiment"], m["status"],
          rm.get(m["machine_id"], {}).get("risk_score"), m["failure_prob_pct"], m["rul_hours"],
          m["health_index"], m["rms"], m["defect_type"]] for m in machines],
        first=True,
    )
    add_sheet(
        "Inspections",
        ["ID", "Machine", "Priority", "Status", "Technician", "Suggested Date", "Scheduled Date", "Risk Score", "Notes"],
        [[i["id"], i["machine_id"], i["priority"], i["status"], i["technician"],
          i.get("suggested_date"), i.get("scheduled_date"), i.get("risk_score"), i.get("notes")] for i in inspections],
    )
    add_sheet(
        "Alerts",
        ["ID", "Severity", "Machine", "Type", "Read", "Ack", "Timestamp", "Message"],
        [[a["id"], a["severity"], a["machine_id"], a["alert_type"], bool(a.get("is_read")),
          bool(a.get("acknowledged")), a.get("data_timestamp"), a.get("message")] for a in alerts[:200]],
    )
    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()
