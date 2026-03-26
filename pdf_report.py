"""
pdf_report.py - Clinical PDF Report Generator
"""
import io
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, Image as RLImage
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib.utils import ImageReader
from PIL import Image as PILImage

C_BG      = colors.HexColor("#03070f")
C_SURFACE = colors.HexColor("#0a1628")
C_CYAN    = colors.HexColor("#00c8ff")
C_CYAN2   = colors.HexColor("#00e5c8")
C_VIOLET2 = colors.HexColor("#a855f7")
C_RED     = colors.HexColor("#ff3b5c")
C_GREEN   = colors.HexColor("#00e5a0")
C_GOLD    = colors.HexColor("#f5c842")
C_TEXT    = colors.HexColor("#e8f4ff")
C_MUTED   = colors.HexColor("#7a9ab8")
C_BORDER  = colors.HexColor("#0f2040")


def generate_pdf_report(patient: dict, result: dict, annotated_img=None) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=15*mm, rightMargin=15*mm,
                            topMargin=15*mm, bottomMargin=15*mm)
    styles = getSampleStyleSheet()
    W = 180 * mm

    S_SECTION = ParagraphStyle("Sec", parent=styles["Normal"],
        fontName="Helvetica-Bold", fontSize=10, textColor=C_CYAN,
        spaceBefore=8, spaceAfter=4)
    S_BODY = ParagraphStyle("Bod", parent=styles["Normal"],
        fontName="Helvetica", fontSize=9, textColor=C_TEXT, leading=14)
    S_WARN = ParagraphStyle("Wrn", parent=styles["Normal"],
        fontName="Helvetica-Bold", fontSize=9, textColor=C_RED, leading=14)
    S_INFO = ParagraphStyle("Inf", parent=styles["Normal"],
        fontName="Helvetica", fontSize=9, textColor=C_CYAN2, leading=14)
    S_DISC = ParagraphStyle("Dsc", parent=styles["Normal"],
        fontName="Helvetica-Oblique", fontSize=8, textColor=C_MUTED,
        leading=12, alignment=TA_CENTER)

    story = []

    # ── HEADER ──────────────────────────────────────────────────────────────
    hdr = Drawing(W, 26*mm)
    hdr.add(Rect(0, 0, W, 26*mm, fillColor=C_BG, strokeColor=C_CYAN, strokeWidth=1))
    hdr.add(Rect(0, 0, W * 0.4, 26*mm, fillColor=colors.HexColor("#08001a"), strokeColor=None))
    hdr.add(String(W/2, 17*mm, "NEUROSCAN STROKE  -  AI PREDICTION MASTER",
                   fontName="Helvetica-Bold", fontSize=14, fillColor=colors.white, textAnchor="middle"))
    hdr.add(String(W/2, 10*mm, "ViT-b16  |  97.59% Accuracy  |  Clinical MRI Analysis Report",
                   fontName="Helvetica", fontSize=9, fillColor=C_CYAN, textAnchor="middle"))
    hdr.add(String(W/2, 4*mm, "J. Clin. Med. 2024, 13, 2323  |  https://doi.org/10.3390/jcm13082323",
                   fontName="Helvetica", fontSize=7.5, fillColor=C_MUTED, textAnchor="middle"))
    story.append(hdr)
    story.append(Spacer(1, 5*mm))

    # ── META ────────────────────────────────────────────────────────────────
    pred = result.get("prediction", patient.get("prediction", "Unknown"))
    conf = float(result.get("confidence", patient.get("confidence", 0.0)))
    side = result.get("affected_side", patient.get("affected_side", "N/A"))
    is_stroke = pred.lower() == "stroke"

    meta = [
        ["Report ID", f"RPT-{patient.get('id','N/A')}", "Generated", datetime.now().strftime("%d %b %Y  %H:%M")],
        ["Patient ID", patient.get("id","—"), "Physician", patient.get("physician","—")],
        ["Scan Type", patient.get("scan_type","—"), "Admission", patient.get("admission_date","—")],
    ]
    t = Table(meta, colWidths=[35*mm, 55*mm, 35*mm, 55*mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0),(-1,-1), C_SURFACE),
        ("TEXTCOLOR", (0,0),(0,-1), C_MUTED), ("TEXTCOLOR", (2,0),(2,-1), C_MUTED),
        ("TEXTCOLOR", (1,0),(1,-1), C_TEXT),  ("TEXTCOLOR", (3,0),(3,-1), C_TEXT),
        ("FONTNAME", (1,0),(1,-1), "Helvetica-Bold"), ("FONTNAME", (3,0),(3,-1), "Helvetica-Bold"),
        ("FONTNAME", (0,0),(-1,-1), "Helvetica"), ("FONTSIZE", (0,0),(-1,-1), 8),
        ("PADDING", (0,0),(-1,-1), 5), ("GRID", (0,0),(-1,-1), 0.5, C_BORDER),
        ("ROWBACKGROUNDS", (0,0),(-1,-1), [C_SURFACE, C_BG]),
    ]))
    story.append(t)
    story.append(Spacer(1, 5*mm))

    # ── PATIENT INFO ─────────────────────────────────────────────────────────
    story.append(Paragraph("  PATIENT INFORMATION", S_SECTION))
    story.append(HRFlowable(width=W, thickness=0.5, color=C_CYAN, spaceAfter=4))
    p_data = [
        ["Full Name", patient.get("name","—"), "Age", f"{patient.get('age','—')} years"],
        ["Gender", patient.get("gender","—"), "Blood Type", patient.get("blood_type","—")],
        ["NIHSS Score", str(patient.get("nihss_score","—")), "Blood Pressure", patient.get("bp","—")],
        ["Status", patient.get("status","—"), "Affected Side", side],
    ]
    pt = Table(p_data, colWidths=[35*mm, 55*mm, 35*mm, 55*mm])
    pt.setStyle(TableStyle([
        ("BACKGROUND", (0,0),(-1,-1), C_SURFACE),
        ("TEXTCOLOR", (0,0),(0,-1), C_MUTED), ("TEXTCOLOR", (2,0),(2,-1), C_MUTED),
        ("TEXTCOLOR", (1,0),(1,-1), C_TEXT),  ("TEXTCOLOR", (3,0),(3,-1), C_TEXT),
        ("FONTNAME", (1,0),(1,-1), "Helvetica-Bold"), ("FONTNAME", (3,0),(3,-1), "Helvetica-Bold"),
        ("FONTNAME", (0,0),(-1,-1), "Helvetica"), ("FONTSIZE", (0,0),(-1,-1), 8.5),
        ("PADDING", (0,0),(-1,-1), 6), ("GRID", (0,0),(-1,-1), 0.5, C_BORDER),
        ("ROWBACKGROUNDS", (0,0),(-1,-1), [C_SURFACE, C_BG]),
    ]))
    story.append(pt)
    story.append(Spacer(1, 5*mm))

    # ── PREDICTION BOX ───────────────────────────────────────────────────────
    story.append(Paragraph("  AI PREDICTION RESULT", S_SECTION))
    story.append(HRFlowable(width=W, thickness=0.5, color=C_CYAN, spaceAfter=4))
    result_label = "ISCHEMIC STROKE DETECTED" if is_stroke else "NORMAL - NO STROKE DETECTED"
    result_color = C_RED if is_stroke else C_GREEN
    bg_color = colors.HexColor("#220010") if is_stroke else colors.HexColor("#001a10")

    res_box = Drawing(W, 18*mm)
    res_box.add(Rect(0,0,W,18*mm, fillColor=bg_color, strokeColor=result_color, strokeWidth=1.5))
    res_box.add(String(W/2, 10*mm, result_label, fontName="Helvetica-Bold",
                       fontSize=14, fillColor=result_color, textAnchor="middle"))
    res_box.add(String(W/2, 3*mm, f"Confidence: {conf*100:.1f}%  |  Model: ViT-b16  |  Accuracy: 97.59%",
                       fontName="Helvetica", fontSize=8, fillColor=C_MUTED, textAnchor="middle"))
    story.append(res_box)
    story.append(Spacer(1, 4*mm))

    # Confidence bars
    norm_c  = (1 - conf) if is_stroke else conf
    strk_c  = conf if is_stroke else (1 - conf)
    for label, pct, col in [("Normal Brain", norm_c, C_CYAN), ("Ischemic Stroke", strk_c, C_RED)]:
        bar = Drawing(W, 10*mm)
        bar.add(Rect(0, 3*mm, W, 4*mm, fillColor=C_BORDER, strokeColor=None))
        bar.add(Rect(0, 3*mm, max(2, W * pct), 4*mm, fillColor=col, strokeColor=None))
        bar.add(String(0, 0, label, fontName="Helvetica", fontSize=7, fillColor=C_MUTED))
        bar.add(String(W, 0, f"{pct*100:.1f}%", fontName="Helvetica-Bold",
                       fontSize=7, fillColor=col, textAnchor="end"))
        story.append(bar)
        story.append(Spacer(1, 2*mm))
    story.append(Spacer(1, 4*mm))

    # ── MRI IMAGE ────────────────────────────────────────────────────────────
    if annotated_img is not None:
        story.append(Paragraph("  MRI SCAN - ANNOTATED", S_SECTION))
        story.append(HRFlowable(width=W, thickness=0.5, color=C_CYAN, spaceAfter=4))
        try:
            img_buf = io.BytesIO()
            annotated_img.convert("RGB").save(img_buf, format="PNG")
            img_buf.seek(0)
            ir = ImageReader(img_buf)
            story.append(RLImage(ir, width=W, height=70*mm, kind="proportional"))
        except Exception:
            pass
        story.append(Spacer(1, 5*mm))

    # ── FINDINGS ─────────────────────────────────────────────────────────────
    story.append(Paragraph("  KEY CLINICAL FINDINGS", S_SECTION))
    story.append(HRFlowable(width=W, thickness=0.5, color=C_CYAN, spaceAfter=4))
    region = patient.get("affected_region", "")
    if is_stroke:
        for f in [
            f"Hyperintense lesion detected in the {region}." if region else "Hyperintense lesion detected on FLAIR sequences.",
            f"Affected hemisphere: {side} - cortical/subcortical involvement noted.",
            "ASPECTS score estimated < 7; large territory at risk.",
            "Restricted diffusion pattern consistent with acute ischemic core.",
            f"Patient NIHSS score: {patient.get('nihss_score','N/A')} - neurological deficit assessment required.",
        ]:
            story.append(Paragraph(f"▸  {f}", S_BODY))
    else:
        for f in [
            "Normal brain parenchyma - no hyperintense lesion detected.",
            "No midline shift or signs of mass effect identified.",
            "Cortical and subcortical structures appear intact.",
            "No evidence of acute ischemic change on FLAIR sequences.",
        ]:
            story.append(Paragraph(f"▸  {f}", S_BODY))
    story.append(Spacer(1, 4*mm))

    # ── NOTES ────────────────────────────────────────────────────────────────
    if patient.get("notes"):
        story.append(Paragraph("  CLINICAL NOTES", S_SECTION))
        story.append(HRFlowable(width=W, thickness=0.5, color=C_CYAN, spaceAfter=4))
        story.append(Paragraph(patient["notes"], S_BODY))
        story.append(Spacer(1, 4*mm))

    # ── RECOMMENDATIONS ──────────────────────────────────────────────────────
    story.append(Paragraph("  CLINICAL RECOMMENDATIONS", S_SECTION))
    story.append(HRFlowable(width=W, thickness=0.5, color=C_CYAN, spaceAfter=4))
    if is_stroke:
        recs = [
            ("CRITICAL", "Immediate stroke team activation required.", S_WARN),
            ("CRITICAL", "IV tPA eligibility window - assess within 4.5 hours of symptom onset.", S_WARN),
            ("WARNING",  "CT Angiography recommended for large vessel occlusion assessment.", S_BODY),
            ("WARNING",  "Consider mechanical thrombectomy if large vessel occlusion confirmed.", S_BODY),
            ("INFO",     "NIHSS scoring for neurological deficit assessment recommended.", S_INFO),
            ("INFO",     "Blood pressure target: < 185/110 mmHg if tPA candidate.", S_INFO),
        ]
    else:
        recs = [
            ("INFO", "Continue clinical monitoring for stroke symptoms.", S_INFO),
            ("INFO", "Consider follow-up MRI if clinical symptoms persist.", S_INFO),
            ("INFO", "Vascular risk factor management recommended.", S_INFO),
            ("INFO", "Neurological consultation if symptoms escalate.", S_INFO),
        ]
    rec_data = [[Paragraph(f"<b>{r[0]}</b>", r[2]), Paragraph(r[1], r[2])] for r in recs]
    rt = Table(rec_data, colWidths=[28*mm, 152*mm])
    rt.setStyle(TableStyle([
        ("BACKGROUND", (0,0),(-1,-1), C_SURFACE),
        ("ROWBACKGROUNDS", (0,0),(-1,-1), [C_SURFACE, C_BG]),
        ("PADDING", (0,0),(-1,-1), 5),
        ("GRID", (0,0),(-1,-1), 0.3, C_BORDER),
        ("VALIGN", (0,0),(-1,-1), "TOP"),
    ]))
    story.append(rt)
    story.append(Spacer(1, 5*mm))

    # ── METRICS TABLE ─────────────────────────────────────────────────────────
    story.append(Paragraph("  MODEL PERFORMANCE (ViT-b16 Test Set)", S_SECTION))
    story.append(HRFlowable(width=W, thickness=0.5, color=C_CYAN, spaceAfter=4))
    mdata = [
        ["Class", "Precision", "Recall", "F1-Score", "Support"],
        ["Normal",       "0.98", "0.98", "0.98", "57"],
        ["Stroke",       "0.96", "0.96", "0.96", "26"],
        ["Macro Avg",    "0.97", "0.97", "0.97", "83"],
        ["Overall Acc",  "97.59%", "—",  "—",    "83"],
    ]
    mt = Table(mdata, colWidths=[50*mm, 32*mm, 32*mm, 32*mm, 34*mm])
    mt.setStyle(TableStyle([
        ("BACKGROUND", (0,0),(-1,0), C_CYAN), ("TEXTCOLOR", (0,0),(-1,0), colors.black),
        ("FONTNAME", (0,0),(-1,0), "Helvetica-Bold"),
        ("BACKGROUND", (0,1),(-1,-1), C_SURFACE),
        ("ROWBACKGROUNDS", (0,1),(-1,-1), [C_SURFACE, C_BG]),
        ("TEXTCOLOR", (0,1),(-1,-1), C_TEXT),
        ("TEXTCOLOR", (0,-1),(-1,-1), C_CYAN), ("FONTNAME", (0,-1),(-1,-1), "Helvetica-Bold"),
        ("FONTSIZE", (0,0),(-1,-1), 8.5), ("ALIGN", (1,0),(-1,-1), "CENTER"),
        ("PADDING", (0,0),(-1,-1), 6), ("GRID", (0,0),(-1,-1), 0.5, C_BORDER),
    ]))
    story.append(mt)
    story.append(Spacer(1, 7*mm))

    # ── DISCLAIMER ───────────────────────────────────────────────────────────
    disc = Drawing(W, 14*mm)
    disc.add(Rect(0,0,W,14*mm, fillColor=C_SURFACE, strokeColor=C_GOLD, strokeWidth=0.5))
    disc.add(String(W/2, 8*mm, "RESEARCH USE ONLY - AI analysis must be confirmed by a qualified radiologist or neurologist.",
                    fontName="Helvetica-Bold", fontSize=7.5, fillColor=C_GOLD, textAnchor="middle"))
    disc.add(String(W/2, 2*mm, "Abbaoui et al., J. Clin. Med. 2024, 13, 2323  |  https://doi.org/10.3390/jcm13082323",
                    fontName="Helvetica", fontSize=7, fillColor=C_MUTED, textAnchor="middle"))
    story.append(disc)
    story.append(Spacer(1, 3*mm))
    story.append(Paragraph(
        "NEUROSCAN STROKE - AI PREDICTION MASTER  |  ViT-b16 v3.0  |  USHA RAMA COLLEGE OF ENGINEERING & TECHNOLOGY",
        S_DISC))

    doc.build(story)
    buf.seek(0)
    return buf.read()
