"""
pdf_export.py
-------------
Generates a downloadable PDF report containing:
    - The uploaded image
    - The English caption
    - The translated caption (and target language)
    - A generation timestamp

Built with ReportLab, which produces PDFs directly from Python without
any external binary dependencies (unlike wkhtmltopdf-based approaches).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from utils import current_timestamp_str, get_logger, get_output_path

logger = get_logger(__name__)

# Maximum displayed image dimensions inside the PDF (in cm).
MAX_IMAGE_WIDTH_CM = 12.0
MAX_IMAGE_HEIGHT_CM = 9.0


@dataclass
class PDFResult:
    """Simple container for a PDF export result."""

    pdf_path: Path


def _scaled_image_dimensions(image_path: Path) -> tuple[float, float]:
    """Compute PDF-friendly image dimensions preserving aspect ratio.

    Args:
        image_path: Path to the source image file.

    Returns:
        A (width, height) tuple in points, scaled to fit within the
        maximum bounds while preserving the original aspect ratio.
    """
    with PILImage.open(image_path) as img:
        orig_width, orig_height = img.size

    max_width_pt = MAX_IMAGE_WIDTH_CM * cm
    max_height_pt = MAX_IMAGE_HEIGHT_CM * cm

    width_ratio = max_width_pt / orig_width
    height_ratio = max_height_pt / orig_height
    scale = min(width_ratio, height_ratio)

    return orig_width * scale, orig_height * scale


def generate_pdf_report(
    image_path: Path,
    english_caption: str,
    translated_caption: str,
    target_language: str,
) -> PDFResult:
    """Create a PDF report summarizing the captioning + translation result.

    Args:
        image_path: Path to the (temporary) uploaded image file on disk.
        english_caption: The generated English caption.
        translated_caption: The translated caption text.
        target_language: Human-readable name of the target language.

    Returns:
        A ``PDFResult`` containing the path to the generated PDF file.

    Raises:
        ValueError: If required inputs are missing.
        RuntimeError: If PDF generation fails unexpectedly.
    """
    if not image_path or not Path(image_path).exists():
        raise ValueError("A valid image file is required to generate the PDF report.")
    if not english_caption or not english_caption.strip():
        raise ValueError("An English caption is required to generate the PDF report.")
    if not translated_caption or not translated_caption.strip():
        raise ValueError("A translated caption is required to generate the PDF report.")

    output_path = get_output_path(prefix="caption_report", extension="pdf")

    try:
        logger.info("Generating PDF report -> %s", output_path.name)

        doc = SimpleDocTemplate(
            str(output_path),
            pagesize=A4,
            topMargin=2 * cm,
            bottomMargin=2 * cm,
            leftMargin=2 * cm,
            rightMargin=2 * cm,
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "ReportTitle",
            parent=styles["Title"],
            fontSize=20,
            textColor=colors.HexColor("#1F2937"),
            spaceAfter=6,
        )
        heading_style = ParagraphStyle(
            "SectionHeading",
            parent=styles["Heading2"],
            fontSize=13,
            textColor=colors.HexColor("#374151"),
            spaceBefore=12,
            spaceAfter=6,
        )
        body_style = ParagraphStyle(
            "Body",
            parent=styles["BodyText"],
            fontSize=11,
            leading=16,
            textColor=colors.HexColor("#111827"),
        )
        meta_style = ParagraphStyle(
            "Meta",
            parent=styles["BodyText"],
            fontSize=9,
            textColor=colors.HexColor("#6B7280"),
        )

        story = []

        # --- Title -----------------------------------------------------
        story.append(Paragraph("Multilingual Image Caption Report", title_style))
        story.append(Paragraph(f"Generated on: {current_timestamp_str()}", meta_style))
        story.append(Spacer(1, 14))

        # --- Image -------------------------------------------------------
        width_pt, height_pt = _scaled_image_dimensions(Path(image_path))
        story.append(Paragraph("Uploaded Image", heading_style))
        story.append(RLImage(str(image_path), width=width_pt, height=height_pt))
        story.append(Spacer(1, 10))

        # --- Captions table ----------------------------------------------
        story.append(Paragraph("Caption Details", heading_style))

        table_data = [
            [Paragraph("<b>Field</b>", body_style), Paragraph("<b>Value</b>", body_style)],
            [Paragraph("English Caption", body_style), Paragraph(english_caption, body_style)],
            [Paragraph("Target Language", body_style), Paragraph(target_language, body_style)],
            [Paragraph("Translated Caption", body_style), Paragraph(translated_caption, body_style)],
            [Paragraph("Timestamp", body_style), Paragraph(current_timestamp_str(), body_style)],
        ]

        table = Table(table_data, colWidths=[4.5 * cm, 10.5 * cm])
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E5E7EB")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D1D5DB")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(table)
        story.append(Spacer(1, 16))

        story.append(
            Paragraph(
                "Generated by the Multilingual Image Caption Generator "
                "(BLIP + NLLB-200, powered by Hugging Face Transformers).",
                meta_style,
            )
        )

        doc.build(story)
        logger.info("PDF report generated successfully.")
        return PDFResult(pdf_path=output_path)

    except (ValueError,):
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("PDF generation failed.")
        raise RuntimeError("Failed to generate the PDF report. Please try again.") from exc
