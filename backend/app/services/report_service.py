from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Optional

from fastapi import HTTPException, status
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.core.config import Settings
from app.core.security import safe_resolve_storage_path, validate_screening_id
from app.database.repositories.screening_repository import ScreeningRepository
from app.models.efficientnet import SEVERITY_LABELS
from app.schemas.screening import ScreeningReport

RESEARCH_DISCLAIMER = (
    "Research Screening Prototype Only: RetinaAI is developed for academic research "
    "and demonstration. Model outputs (DR grades, lesion overlays, and Grad-CAM heatmaps) "
    "are not clinically validated medical diagnoses and must not replace evaluation by a "
    "qualified ophthalmologist."
)

LESION_DISPLAY_NAMES = {
    "microaneurysms": "Microaneurysms",
    "hemorrhages": "Hemorrhages",
    "hard_exudates": "Hard Exudates",
    "soft_exudates": "Soft Exudates",
}


class ReportService:
    """Builds frontend-compatible ScreeningReport payloads and ReportLab PDF files."""

    def __init__(self, settings: Settings, repository: ScreeningRepository) -> None:
        self.settings = settings
        self.repository = repository

    async def get_report_payload(self, screening_id: str) -> ScreeningReport:
        validate_screening_id(screening_id)
        doc = await self.repository.get_raw_by_id(screening_id)
        if not doc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Screening '{screening_id}' was not found.",
            )

        record = self.repository.to_screening_record(doc)
        now_iso = datetime.now(timezone.utc).isoformat()

        return ScreeningReport(
            report_id=f"RPT-{record.screening_id}",
            screening_id=record.screening_id,
            generated_at=now_iso,
            screening_date=record.created_at,
            image_quality=record.image_quality,
            image_quality_notes=record.image_quality_notes,
            model_version=record.model_version,
            classification=record.classification,
            lesion_segmentation=record.lesion_segmentation,
            grad_cam=record.grad_cam,
            original_image_url=record.images.original_url,
            disclaimer=RESEARCH_DISCLAIMER,
            download_pdf_url=f"/api/v1/screenings/{record.screening_id}/report/pdf",
            is_sample_data=False,
        )

    async def generate_pdf_bytes(self, screening_id: str) -> bytes:
        validate_screening_id(screening_id)
        doc = await self.repository.get_raw_by_id(screening_id)
        if not doc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Screening '{screening_id}' was not found.",
            )

        report = await self.get_report_payload(screening_id)
        viz = doc.get("visualization_paths") or {}

        buffer = BytesIO()
        pdf_doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            leftMargin=16 * mm,
            rightMargin=16 * mm,
            topMargin=16 * mm,
            bottomMargin=16 * mm,
            title=f"RetinaAI Screening Report - {screening_id}",
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "RetinaTitle",
            parent=styles["Heading1"],
            fontSize=16,
            textColor=colors.HexColor("#0F2942"),
            spaceAfter=4,
        )
        section_style = ParagraphStyle(
            "RetinaSection",
            parent=styles["Heading2"],
            fontSize=11,
            textColor=colors.HexColor("#0F2942"),
            spaceBefore=10,
            spaceAfter=6,
        )
        body_style = ParagraphStyle(
            "RetinaBody",
            parent=styles["BodyText"],
            fontSize=9,
            leading=13,
            textColor=colors.HexColor("#1E293B"),
        )
        disclaimer_style = ParagraphStyle(
            "RetinaDisclaimer",
            parent=styles["BodyText"],
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor("#78350F"),
            backColor=colors.HexColor("#FFFBEB"),
            borderPadding=8,
        )

        elements = [
            Paragraph("RetinaAI — Diabetic Retinopathy Research Screening Report", title_style),
            Paragraph(
                f"Report ID: <b>{report.report_id}</b> &nbsp;|&nbsp; "
                f"Screening ID: <b>{report.screening_id}</b> &nbsp;|&nbsp; "
                f"Screening Date: {report.screening_date}",
                body_style,
            ),
            Spacer(1, 6),
        ]

        # Metadata Table
        grade_text = "Unavailable"
        dr_presence = "Unavailable"
        if report.classification and report.classification.predicted_grade is not None:
            g = report.classification.predicted_grade
            label = report.classification.severity_label or SEVERITY_LABELS.get(g, f"Grade {g}")
            grade_text = f"Grade {g} ({label})"
            dr_presence = "DR Detected (Positive)" if report.classification.dr_present else "No DR Detected (Negative)"

        meta_table = Table(
            [
                ["Image Quality", report.image_quality.title()],
                ["DR Severity Result", grade_text],
                ["DR Presence", dr_presence],
                ["Model Version", report.model_version or "Unavailable"],
            ],
            colWidths=[48 * mm, 130 * mm],
        )
        meta_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                    ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        elements.extend([meta_table, Spacer(1, 8)])

        # 5-Stage Probabilities Table
        elements.append(Paragraph("1. Five-Stage Severity Probabilities", section_style))
        if report.classification and report.classification.grade_probabilities:
            prob_rows = [["Grade", "Severity Category", "Probability"]]
            for g in range(5):
                val = report.classification.grade_probabilities.get(str(g), 0.0)
                pct = f"{val * 100:.1f}%" if val <= 1.0 else f"{val:.1f}%"
                prob_rows.append([f"Grade {g}", SEVERITY_LABELS[g], pct])

            prob_table = Table(prob_rows, colWidths=[30 * mm, 98 * mm, 50 * mm])
            prob_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F2942")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                        ("PADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            elements.append(prob_table)
        else:
            elements.append(Paragraph("Per-grade probability distribution unavailable.", body_style))

        # Lesion Findings Table
        elements.append(Paragraph("2. Retinal Lesion Localization Summary (U-Net)", section_style))
        lesion_rows = [["Lesion Class", "Availability", "Detection Status", "Coverage"]]
        for key, label in LESION_DISPLAY_NAMES.items():
            cls = (
                report.lesion_segmentation.classes.get(key)
                if report.lesion_segmentation
                else None
            )
            if cls and cls.available:
                avail = "Available"
                det = "Detected" if cls.detected else "Not detected"
                cov = (
                    f"{cls.coverage_percent:.2f}%"
                    if cls.coverage_percent is not None
                    else "—"
                )
            else:
                avail = "Unavailable"
                det = "Unavailable"
                cov = "—"
            lesion_rows.append([label, avail, det, cov])

        lesion_table = Table(lesion_rows, colWidths=[50 * mm, 40 * mm, 50 * mm, 38 * mm])
        lesion_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1D5B9B")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        elements.append(lesion_table)

        # Visual Previews (Original + Grad-CAM / Combined Overlay)
        elements.append(Paragraph("3. Visual Reference & Explainability", section_style))
        img_cells = []
        img_captions = []

        orig_rl = self._load_rl_image(doc.get("uploaded_image_path"))
        if orig_rl:
            img_cells.append(orig_rl)
            img_captions.append("Submitted Fundus Image")

        grad_rl = self._load_rl_image(viz.get("gradcam_overlay_path") or doc.get("gradcam_path"))
        if grad_rl:
            img_cells.append(grad_rl)
            img_captions.append("Grad-CAM Attention Overlay (Non-Diagnostic)")

        combined_rl = self._load_rl_image(viz.get("combined_overlay_path"))
        if combined_rl and len(img_cells) < 2:
            img_cells.append(combined_rl)
            img_captions.append("Combined Lesion Segmentation Overlay")

        if img_cells:
            img_table = Table([img_captions, img_cells], colWidths=[88 * mm] * len(img_cells))
            img_table.setStyle(
                TableStyle(
                    [
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                        ("PADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            elements.append(img_table)
        else:
            elements.append(Paragraph("Visualization images unavailable for this screening.", body_style))

        elements.extend(
            [
                Spacer(1, 10),
                Paragraph(f"<b>Research-Use Disclaimer:</b> {RESEARCH_DISCLAIMER}", disclaimer_style),
            ]
        )

        pdf_doc.build(elements)
        return buffer.getvalue()

    def _load_rl_image(self, rel_path: Optional[str]) -> Optional[RLImage]:
        if not rel_path:
            return None
        try:
            abs_path: Path = safe_resolve_storage_path(
                self.settings.resolved_storage_dir, *rel_path.split("/")
            )
            if not abs_path.exists():
                return None

            # Convert RGBA overlays onto dark slate background so ReportLab renders cleanly
            with PILImage.open(abs_path) as im:
                if im.mode == "RGBA":
                    bg = PILImage.new("RGB", im.size, (15, 23, 42))
                    bg.paste(im, mask=im.split()[3])
                    rgb = bg
                else:
                    rgb = im.convert("RGB")
                rgb.thumbnail((600, 600), PILImage.Resampling.LANCZOS)
                tmp_buf = BytesIO()
                rgb.save(tmp_buf, format="PNG")
                tmp_buf.seek(0)
                return RLImage(tmp_buf, width=62 * mm, height=62 * mm, kind="proportional")
        except Exception:
            return None
