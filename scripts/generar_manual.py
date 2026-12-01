#!/usr/bin/env python3
"""Genera el manual técnico DOCX de PatentePredict.

Uso:
    .venv/bin/python scripts/generar_manual.py

Requiere:
    pip install -r requirements-docs.txt
"""
from __future__ import annotations

import json
import tempfile
import textwrap
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
IMG = DOCS / "img"
OUT = DOCS / "Manual_Tecnico_PatentePredict.docx"
METRICS = json.loads((ROOT / "models" / "metrics.json").read_text(encoding="utf-8"))
TMP = Path(tempfile.mkdtemp(prefix="patentepredict_manual_"))

# Paleta del producto
NAVY = "111827"
INK = "1F2937"
PURPLE = "6D28D9"
PURPLE_DARK = "4C1D95"
BLUE = "2563EB"
GREEN = "059669"
AMBER = "B45309"
GRAY = "64748B"
SLATE = "475569"
LIGHT = "F8FAFC"
LIGHT_PURPLE = "F5F3FF"
LIGHT_BLUE = "EFF6FF"
LIGHT_GREEN = "ECFDF5"
LIGHT_AMBER = "FFFBEB"
BORDER = "D8DEE9"
WHITE = "FFFFFF"

FONT_BODY = "Arial"
FONT_CODE = "Consolas"

# Los números se actualizan al final del proceso de maquetación.
TOC_ENTRIES = [
    ("1. Resumen ejecutivo", "3"),
    ("2. Guía rápida de operación", "4"),
    ("3. Descripción general del proyecto", "5"),
    ("4. Arquitectura de la solución", "6"),
    ("5. Datos y preparación", "8"),
    ("6. Modelo de machine learning", "10"),
    ("7. Aplicación Streamlit", "12"),
    ("8. Integración con Groq", "14"),
    ("9. Despliegue", "16"),
    ("10. Pruebas y calidad", "17"),
    ("11. Seguridad, privacidad y ética", "18"),
    ("12. Mantenimiento y solución de problemas", "19"),
    ("13. Conclusiones y trabajo futuro", "20"),
    ("Anexo A. Comandos esenciales", "21"),
    ("Anexo B. Estructura del repositorio", "21"),
    ("Anexo C. Glosario", "21"),
    ("Anexo D. Referencias", "22"),
]


# ---------------------------------------------------------------------------
# Utilidades de imágenes
# ---------------------------------------------------------------------------
def _font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    if mono:
        name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    else:
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textlength(candidate, font=font) <= width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def crear_portada() -> Path:
    """Banner editorial para la portada del manual."""
    width, height = 1800, 760
    image = Image.new("RGB", (width, height), f"#{NAVY}")
    draw = ImageDraw.Draw(image)

    # Degradado vertical y halos abstractos.
    for y in range(height):
        ratio = y / height
        r = int(11 + (49 - 11) * ratio)
        g = int(13 + (18 - 13) * ratio)
        b = int(20 + (78 - 20) * ratio)
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.ellipse((-220, -260, 620, 500), fill=(139, 92, 246, 80))
    od.ellipse((1180, -220, 1800, 380), fill=(37, 99, 235, 62))
    od.ellipse((1060, 420, 1580, 940), fill=(16, 185, 129, 34))
    image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(image)

    # Marca gráfica
    draw.rounded_rectangle((92, 88, 188, 184), radius=24, outline=(196, 181, 253), width=3)
    draw.text((111, 103), "PP", font=_font(42, bold=True), fill=(245, 243, 255))

    draw.text((92, 232), "MANUAL TÉCNICO", font=_font(30, bold=True), fill=(196, 181, 253))
    draw.text((92, 286), "PatentePredict", font=_font(96, bold=True), fill=(255, 255, 255))
    draw.text(
        (92, 404),
        "Clasificación del estado de solicitudes de patente con datos abiertos,",
        font=_font(28),
        fill=(203, 213, 225),
    )
    draw.text(
        (92, 446),
        "machine learning e inteligencia artificial generativa.",
        font=_font(28),
        fill=(203, 213, 225),
    )

    draw.line((92, 530, 748, 530), fill=(139, 92, 246), width=5)
    draw.text((92, 572), "Cómputo en la Nube · ISOF CLASS", font=_font(24, bold=True), fill=(147, 197, 253))
    draw.text((92, 612), "Proyecto final · Noviembre 2026", font=_font(22), fill=(148, 163, 184))
    draw.text((92, 670), "Alan · Sarahi", font=_font(26, bold=True), fill=(255, 255, 255))
    draw.text((430, 670), "Datos, modelo, aplicación, Groq y despliegue", font=_font(22), fill=(148, 163, 184))

    # Panel derecho con mini arquitectura.
    panel = (1090, 190, 1690, 590)
    draw.rounded_rectangle(panel, radius=34, fill=(17, 24, 39), outline=(71, 85, 105), width=2)
    labels = [
        ("IMPI", "datos abiertos"),
        ("Python", "extracción + modelo"),
        ("Streamlit", "producto"),
        ("Groq", "recomendación"),
    ]
    y = 238
    for i, (title, subtitle) in enumerate(labels, 1):
        draw.rounded_rectangle((1130, y, 1650, y + 64), radius=16, fill=(30, 41, 59), outline=(76, 29, 149), width=2)
        draw.text((1154, y + 11), f"0{i}", font=_font(20, bold=True), fill=(196, 181, 253))
        draw.text((1210, y + 8), title, font=_font(25, bold=True), fill=(255, 255, 255))
        draw.text((1380, y + 14), subtitle, font=_font(19), fill=(148, 163, 184))
        y += 84

    path = TMP / "portada_manual.png"
    image.save(path, quality=95)
    return path


def crear_diagrama() -> Path:
    """Diagrama limpio del flujo de datos y producto para el manual."""
    width, height = 1900, 760
    image = Image.new("RGB", (width, height), f"#{LIGHT}")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((28, 28, width - 28, height - 28), radius=24, fill=(255, 255, 255), outline=(226, 232, 240), width=2)

    draw.text((66, 58), "Flujo de la solución", font=_font(34, bold=True), fill=f"#{NAVY}")
    draw.text((66, 102), "Datos y machine learning", font=_font(21), fill=f"#{GRAY}")

    boxes = [
        ("01", "IMPI", "PatentesLibres.xml", "7.4 MB", "ECD7F7"),
        ("02", "Extracción", "limpieza + features", "src/extraction.py", "EDE9FE"),
        ("03", "Dataset", "3,004 fichas", "2,781 con IPC", "DBEAFE"),
        ("04", "Modelo", "Gradient Boosting", "model.pkl", "D1FAE5"),
        ("05", "App", "Streamlit", "app.py", "FEF3C7"),
        ("06", "IA", "Groq API", "recomendación", "FCE7F3"),
    ]
    x0, y0 = 58, 290
    box_w, box_h, gap = 276, 270, 35
    for idx, (num, title, line1, line2, color) in enumerate(boxes):
        x = x0 + idx * (box_w + gap)
        draw.rounded_rectangle((x, y0, x + box_w, y0 + box_h), radius=20, fill=f"#{color}", outline=(203, 213, 225), width=2)
        draw.text((x + 22, y0 + 22), num, font=_font(22, bold=True), fill=f"#{PURPLE_DARK}")
        draw.text((x + 22, y0 + 66), title, font=_font(30, bold=True), fill=f"#{NAVY}")
        draw.text((x + 22, y0 + 122), line1, font=_font(21), fill=f"#{SLATE}")
        draw.text((x + 22, y0 + 158), line2, font=_font(19), fill=f"#{GRAY}")
        if idx < len(boxes) - 1:
            ax = x + box_w + 7
            ay = y0 + box_h // 2
            draw.line((ax, ay, ax + gap - 14, ay), fill=f"#{PURPLE}", width=5)
            draw.polygon(
                [(ax + gap - 16, ay - 11), (ax + gap - 2, ay), (ax + gap - 16, ay + 11)],
                fill=f"#{PURPLE}",
            )

    draw.rounded_rectangle((58, 622, 900, 698), radius=14, fill=(245, 243, 255), outline=(196, 181, 253), width=2)
    draw.text((82, 642), "Producción: solo artefactos versionados. No se descarga el XML.", font=_font(22), fill=f"#{PURPLE_DARK}")
    draw.rounded_rectangle((930, 622, 1842, 698), radius=14, fill=(236, 253, 245), outline=(167, 243, 208), width=2)
    draw.text((954, 642), "La app conserva la predicción aunque Groq falle o no haya clave.", font=_font(22), fill=f"#{GREEN}")

    path = TMP / "arquitectura_manual.png"
    image.save(path, quality=95)
    return path


# ---------------------------------------------------------------------------
# Utilidades de DOCX
# ---------------------------------------------------------------------------
def rgb(hex_color: str) -> RGBColor:
    return RGBColor.from_string(hex_color)


def set_cell_shading(cell, color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), color)


def set_cell_margins(cell, top: int = 90, bottom: int = 90, left: int = 130, right: int = 130) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_cell_border(cell, **kwargs) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_borders = tc_pr.first_child_found_in("w:tcBorders")
    if tc_borders is None:
        tc_borders = OxmlElement("w:tcBorders")
        tc_pr.append(tc_borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        if edge not in kwargs:
            continue
        edge_data = kwargs.get(edge)
        tag = f"w:{edge}"
        element = tc_borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            tc_borders.append(element)
        for key in ("val", "sz", "space", "color"):
            if key in edge_data:
                element.set(qn(f"w:{key}"), str(edge_data[key]))


def add_page_field(paragraph, field: str = "PAGE") -> None:
    run = paragraph.add_run()
    fld_char_begin = OxmlElement("w:fldChar")
    fld_char_begin.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = f" {field} "
    fld_char_sep = OxmlElement("w:fldChar")
    fld_char_sep.set(qn("w:fldCharType"), "separate")
    fld_char_end = OxmlElement("w:fldChar")
    fld_char_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char_begin)
    run._r.append(instr_text)
    run._r.append(fld_char_sep)
    run._r.append(fld_char_end)


def add_toc_field(document: Document) -> None:
    paragraph = document.add_paragraph()
    run = paragraph.add_run()
    fld_char = OxmlElement("w:fldChar")
    fld_char.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = ' TOC \\o "1-2" \\h \\z \\u '
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "separate")
    fld_char3 = OxmlElement("w:fldChar")
    fld_char3.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char)
    run._r.append(instr_text)
    run._r.append(fld_char2)
    run._r.append(fld_char3)


def setup_styles(document: Document) -> None:
    styles = document.styles

    normal = styles["Normal"]
    normal.font.name = FONT_BODY
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = rgb(INK)
    normal.paragraph_format.line_spacing = 1.16
    normal.paragraph_format.space_after = Pt(5)

    for name, size, color, before, after in (
        ("Title", 30, NAVY, 0, 10),
        ("Heading 1", 20, PURPLE_DARK, 18, 8),
        ("Heading 2", 14, NAVY, 14, 5),
        ("Heading 3", 11.5, PURPLE, 10, 4),
    ):
        style = styles[name]
        style.font.name = FONT_BODY
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = rgb(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    styles["Caption"].font.name = FONT_BODY
    styles["Caption"].font.size = Pt(8.5)
    styles["Caption"].font.italic = True
    styles["Caption"].font.color.rgb = rgb(GRAY)

    settings = document.settings.element
    update = OxmlElement("w:updateFields")
    update.set(qn("w:val"), "true")
    settings.append(update)


def configure_section(section) -> None:
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(1.8)
    section.left_margin = Cm(2.1)
    section.right_margin = Cm(2.1)
    section.header_distance = Cm(0.8)
    section.footer_distance = Cm(0.8)
    section.different_first_page_header_footer = True

    header = section.header
    paragraph = header.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.tab_stops.add_tab_stop(Cm(16.8), WD_TAB_ALIGNMENT.RIGHT)
    run = paragraph.add_run("PatentePredict · Manual técnico")
    run.font.name = FONT_BODY
    run.font.size = Pt(8)
    run.font.bold = True
    run.font.color.rgb = rgb(PURPLE_DARK)
    run = paragraph.add_run("\tISOF CLASS · v1.0")
    run.font.name = FONT_BODY
    run.font.size = Pt(8)
    run.font.color.rgb = rgb(GRAY)
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), BORDER)
    p_bdr.append(bottom)
    p_pr.append(p_bdr)

    footer = section.footer
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("Documento técnico · Página ")
    run.font.name = FONT_BODY
    run.font.size = Pt(8)
    run.font.color.rgb = rgb(GRAY)
    add_page_field(paragraph, "PAGE")
    run = paragraph.add_run(" de ")
    run.font.name = FONT_BODY
    run.font.size = Pt(8)
    run.font.color.rgb = rgb(GRAY)
    add_page_field(paragraph, "NUMPAGES")


def add_paragraph(document: Document, text: str, bold_lead: str | None = None, style: str | None = None):
    paragraph = document.add_paragraph(style=style)
    if bold_lead and text.startswith(bold_lead):
        run = paragraph.add_run(bold_lead)
        run.bold = True
        paragraph.add_run(text[len(bold_lead):])
    else:
        paragraph.add_run(text)
    return paragraph


def add_bullets(document: Document, items: Iterable[str]) -> None:
    for item in items:
        paragraph = document.add_paragraph(style="List Bullet")
        paragraph.paragraph_format.left_indent = Cm(0.65)
        paragraph.paragraph_format.first_line_indent = Cm(-0.3)
        paragraph.paragraph_format.space_after = Pt(3)
        paragraph.add_run(item)


def add_numbered(document: Document, items: Iterable[str]) -> None:
    for item in items:
        paragraph = document.add_paragraph(style="List Number")
        paragraph.paragraph_format.left_indent = Cm(0.7)
        paragraph.paragraph_format.first_line_indent = Cm(-0.3)
        paragraph.paragraph_format.space_after = Pt(3)
        paragraph.add_run(item)


def add_note(document: Document, title: str, text: str, color: str = PURPLE, fill: str = LIGHT_PURPLE) -> None:
    table = document.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    cell = table.cell(0, 0)
    set_cell_shading(cell, fill)
    set_cell_margins(cell, top=140, bottom=140, left=180, right=180)
    set_cell_border(
        cell,
        top={"val": "single", "sz": "4", "color": BORDER},
        bottom={"val": "single", "sz": "4", "color": BORDER},
        right={"val": "single", "sz": "4", "color": BORDER},
        left={"val": "single", "sz": "24", "color": color},
    )
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(2)
    run = paragraph.add_run(title)
    run.bold = True
    run.font.color.rgb = rgb(color)
    run.font.size = Pt(9.5)
    paragraph = cell.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run(text)
    run.font.size = Pt(9)
    run.font.color.rgb = rgb(INK)
    document.add_paragraph().paragraph_format.space_after = Pt(0)


def add_code(document: Document, code: str) -> None:
    table = document.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.cell(0, 0)
    set_cell_shading(cell, "F3F4F6")
    set_cell_margins(cell, top=120, bottom=120, left=170, right=170)
    set_cell_border(
        cell,
        top={"val": "single", "sz": "4", "color": BORDER},
        bottom={"val": "single", "sz": "4", "color": BORDER},
        left={"val": "single", "sz": "4", "color": BORDER},
        right={"val": "single", "sz": "4", "color": BORDER},
    )
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.0
    lines = code.splitlines()
    for i, line in enumerate(lines):
        run = paragraph.add_run(line)
        run.font.name = FONT_CODE
        run.font.size = Pt(8.2)
        run.font.color.rgb = rgb(INK)
        if i < len(lines) - 1:
            run.add_break()
    document.add_paragraph().paragraph_format.space_after = Pt(0)


def add_table(
    document: Document,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    widths: Sequence[float] | None = None,
    font_size: float = 8.8,
    align: str = "left",
) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    hdr = table.rows[0].cells
    for i, header in enumerate(headers):
        hdr[i].text = ""
        paragraph = hdr[i].paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        run = paragraph.add_run(header)
        run.bold = True
        run.font.size = Pt(font_size)
        run.font.color.rgb = rgb(WHITE)
        set_cell_shading(hdr[i], PURPLE_DARK)
        set_cell_margins(hdr[i], top=95, bottom=95, left=100, right=100)
        hdr[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    for row_index, row in enumerate(rows):
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ""
            paragraph = cells[i].paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT if align == "left" else WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_after = Pt(2)
            run = paragraph.add_run(str(value))
            run.font.size = Pt(font_size)
            run.font.color.rgb = rgb(INK)
            if i == 0:
                run.bold = True
            if row_index % 2 == 0:
                set_cell_shading(cells[i], LIGHT)
            set_cell_margins(cells[i], top=80, bottom=80, left=100, right=100)
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    if widths:
        total = sum(widths)
        usable = 16.8
        for row in table.rows:
            for i, width in enumerate(widths):
                row.cells[i].width = Cm(usable * width / total)
    document.add_paragraph().paragraph_format.space_after = Pt(0)


def add_figure(document: Document, path: Path, caption: str, width_cm: float = 16.4) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(3)
    run = paragraph.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    caption_p = document.add_paragraph(caption, style="Caption")
    caption_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_p.paragraph_format.space_after = Pt(8)


def add_heading(document: Document, text: str, level: int = 1) -> None:
    heading = document.add_heading(text, level=level)
    if level == 1:
        p_pr = heading._p.get_or_add_pPr()
        p_bdr = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "12")
        bottom.set(qn("w:space"), "5")
        bottom.set(qn("w:color"), "C4B5FD")
        p_bdr.append(bottom)
        p_pr.append(p_bdr)
    return heading


def page_break(document: Document) -> None:
    document.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ---------------------------------------------------------------------------
# Construcción del manual
# ---------------------------------------------------------------------------
def build_manual() -> None:
    cover = crear_portada()
    architecture = crear_diagrama()
    document = Document()
    setup_styles(document)
    configure_section(document.sections[0])
    document.core_properties.title = "Manual técnico de PatentePredict"
    document.core_properties.subject = "Clasificación del estado de solicitudes de patente con datos abiertos e IA"
    document.core_properties.author = "Alan y Sarahi"
    document.core_properties.keywords = "IMPI, patentes, machine learning, Streamlit, Groq, datos abiertos"
    document.core_properties.comments = "Manual técnico del proyecto final de Cómputo en la Nube."

    # Portada
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    p.add_run().add_picture(str(cover), width=Cm(16.8))

    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(8)
    run = p.add_run("Manual técnico y operativo")
    run.font.size = Pt(19)
    run.font.bold = True
    run.font.color.rgb = rgb(NAVY)

    p = document.add_paragraph()
    run = p.add_run("PatentePredict")
    run.font.size = Pt(34)
    run.font.bold = True
    run.font.color.rgb = rgb(PURPLE_DARK)

    p = document.add_paragraph()
    run = p.add_run(
        "Guía completa de arquitectura, datos, modelo, aplicación, integración con Groq, "
        "despliegue y mantenimiento."
    )
    run.font.size = Pt(11.5)
    run.font.color.rgb = rgb(SLATE)

    document.add_paragraph()
    add_table(
        document,
        ["Dato", "Detalle"],
        [
            ["Proyecto", "PatentePredict · clasificación del estado de solicitudes de patente"],
            ["Curso", "Cómputo en la Nube · ISOF CLASS"],
            ["Equipo", "Alan (datos y modelo) · Sarahi (app, Groq, despliegue y documentación)"],
            ["Docente", "Dra. Aiblis Susej Herrera Palafox"],
            ["Versión", "1.0 · noviembre de 2026"],
            ["Audiencia", "Equipo del proyecto, docente y personas que despliegan o mantienen la app"],
        ],
        widths=[1.2, 4.8],
        font_size=9.0,
    )

    add_note(
        document,
        "Alcance del documento",
        "Este manual explica cómo está construido y cómo se opera PatentePredict. La app es una "
        "herramienta de orientación analítica: no emite dictámenes legales ni sustituye la revisión "
        "del IMPI o de un especialista en propiedad industrial.",
    )

    page_break(document)

    # Control y contenido
    add_heading(document, "Control del documento", level=1)
    add_table(
        document,
        ["Versión", "Fecha", "Responsable", "Cambio"],
        [
            ["1.0", "Noviembre 2026", "Sarahi", "Manual técnico inicial, alineado con la app y el modelo entregados."],
        ],
        widths=[0.7, 1.2, 1.2, 4.0],
    )
    add_heading(document, "Contenido", level=1)
    add_table(
        document,
        ["Sección", "Página"],
        TOC_ENTRIES,
        widths=[5.0, 0.7],
        font_size=8.8,
    )

    page_break(document)

    # 1. Resumen ejecutivo
    add_heading(document, "1. Resumen ejecutivo", level=1)
    add_paragraph(
        document,
        "PatentePredict estima si una solicitud de patente terminará en la clase "
        "Otorgada-caduca o No otorgada a partir de datos abiertos del Instituto Mexicano "
        "de la Propiedad Industrial (IMPI). El sistema combina un pipeline de scikit-learn "
        "con una aplicación Streamlit que explica el resultado y genera una recomendación "
        "estratégica con la API de Groq.",
    )
    add_paragraph(
        document,
        "El modelo final es un Gradient Boosting con TF-IDF. Alcanza una accuracy de "
        "99.6% y una balanced accuracy de 99.0% en el conjunto de prueba, además de "
        "99.2% de accuracy en validación cruzada de cinco folds. Con ello supera con "
        "holgura el criterio del proyecto de accuracy mayor o igual a 0.80.",
    )
    add_bullets(
        document,
        [
            "Fuente: catálogo de patentes de uso libre e invenciones del dominio público del IMPI.",
            "Dataset: 3,004 fichas limpias; 2,781 con IPC se usan para entrenar.",
            "Variables: año de solicitud, sección técnica, tipo de solicitante y texto del título más resumen.",
            "Producto: app Streamlit con tres pestañas y un flujo guiado de evaluación.",
            "IA generativa: Groq detecta el modelo de chat activo, hace fallback y aplica reglas anti-inyección.",
            "Despliegue: Streamlit Community Cloud con Python 3.12 y secretos fuera del repositorio.",
        ],
    )
    add_note(
        document,
        "Hallazgo principal",
        "El año de solicitud concentra cerca del 90% de la importancia del modelo porque, en este "
        "snapshot, las clases se separan por cohortes de publicación. El proyecto lo mide con una "
        "ablación y lo muestra en la app con la gráfica de sensibilidad al año. Es una limitación "
        "del dato, no una relación causal.",
        color=AMBER,
        fill=LIGHT_AMBER,
    )

    # 2. Guía rápida
    page_break(document)
    add_heading(document, "2. Guía rápida de operación", level=1)
    add_paragraph(
        document,
        "Esta sección permite ejecutar y usar la aplicación en pocos minutos. Está pensada "
        "para la exposición, para una revisión del docente o para una persona que recibe el "
        "repositorio por primera vez.",
    )
    add_heading(document, "2.1 Puesta en marcha", level=2)
    add_numbered(
        document,
        [
            "Instala Python 3.12 y abre una terminal en la raíz del repositorio.",
            "Crea el entorno virtual e instala las dependencias de requirements.txt.",
            "Copia .streamlit/secrets.toml.example a .streamlit/secrets.toml y coloca la clave de Groq.",
            "Ejecuta streamlit run app.py y abre http://localhost:8501.",
            "Pulsa un ejemplo rápido o completa el formulario 2x2 y pulsa Analizar viabilidad.",
            "Revisa el estado probable, las dos probabilidades, la confianza y la recomendación generada con Groq.",
        ],
    )
    add_code(
        document,
        """python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# edita secrets.toml y coloca tu GROQ_API_KEY
streamlit run app.py""",
    )

    add_heading(document, "2.2 Qué hace cada pestaña", level=2)
    add_table(
        document,
        ["Pestaña", "Uso principal", "Resultado esperado"],
        [
            ["Evaluar Solicitud", "Elegir un ejemplo, capturar los datos y analizar la viabilidad.", "Estado probable, dos probabilidades, gráfica y recomendación de Groq."],
            ["Explorar Datos (IMPI)", "Filtrar el catálogo por año, sección, solicitante y estado.", "KPIs, gráficas, tabla y descarga CSV."],
            ["Modelo y Métricas", "Revisar el desempeño, las limitaciones y la metodología.", "Accuracy, matriz de confusión, importancia, ablación y expander de metodología."],
        ],
        widths=[1.5, 2.8, 2.7],
    )
    add_note(
        document,
        "Regla de interpretación",
        "La predicción es una señal de riesgo, no una sentencia. La recomendación de Groq es "
        "orientación estratégica y debe contrastarse con un especialista y con la información "
        "oficial del IMPI.",
    )

    # 3. Descripción general
    page_break(document)
    add_heading(document, "3. Descripción general del proyecto", level=1)
    add_heading(document, "3.1 Problema", level=2)
    add_paragraph(
        document,
        "El trámite de una patente es largo, costoso y con incertidumbre. Un inventor o una "
        "pequeña empresa necesita estimar, antes de invertir más recursos, qué tan probable es "
        "que su solicitud prospere y qué hacer si el resultado probable no es favorable. "
        "PatentePredict convierte el catálogo público del IMPI en una herramienta de orientación "
        "para esa decisión.",
    )
    add_paragraph(
        document,
        "El problema se formula como una clasificación supervisada binaria. La entrada X está "
        "formada por el año de solicitud, la sección técnica, el tipo de solicitante y el texto "
        "técnico. La salida y es una de dos clases: Otorgada-caduca o No otorgada.",
    )
    add_heading(document, "3.2 Objetivos", level=2)
    add_bullets(
        document,
        [
            "Limpiar y estructurar el catálogo de patentes de uso libre del IMPI.",
            "Construir variables interpretables y reproducibles a partir del XML.",
            "Entrenar y evaluar un clasificador con accuracy mayor o igual a 0.80.",
            "Exportar el pipeline completo y sus codificadores para producción.",
            "Construir una app Streamlit con predicción, explorador y ficha técnica.",
            "Integrar Groq con detección dinámica del modelo activo y manejo de errores.",
            "Documentar limitaciones, despliegue, pruebas y operación.",
        ],
    )
    add_heading(document, "3.3 Alcance y decisiones", level=2)
    add_paragraph(
        document,
        "La especificación original pedía distinguir otorgada, abandonada y negada. En el XML "
        "del IMPI, las solicitudes abandonadas, desistidas, desechadas, retiradas y negadas "
        "llegan agrupadas en una sola sección. Separarlas exigiría expedientes individuales con "
        "resolución, que no forman parte de este dataset. Por ello se usa una clase positiva "
        "(Otorgada-caduca) y una negativa (No otorgada) que agrupa las causas no favorables.",
    )
    add_table(
        document,
        ["Clase del modelo", "Interpretación", "Conteo en el catálogo"],
        [
            ["Otorgada-caduca", "Solicitud concedida que ya caducó por falta de pago o término de vigencia.", "2,517"],
            ["No otorgada", "Agrupa abandonadas, desistidas, desechadas, retiradas o negadas.", "487"],
        ],
        widths=[1.5, 4.1, 1.4],
    )
    add_note(
        document,
        "Transparencia",
        "La app explica esta agrupación en cada resultado. No se inventa una separación que el "
        "dato no contiene. Esta decisión es una de las principales contribuciones éticas del proyecto.",
    )

    # 4. Arquitectura
    page_break(document)
    add_heading(document, "4. Arquitectura de la solución", level=1)
    add_paragraph(
        document,
        "La solución separa el pipeline de datos y machine learning del producto web. La app "
        "consume artefactos versionados, por lo que no necesita descargar el XML de 7.4 MB en "
        "producción. Esta separación reduce el tiempo de arranque, los puntos de fallo y la "
        "dependencia de la red del IMPI.",
    )
    add_figure(document, architecture, "Figura 1. Flujo de datos, modelo, aplicación e integración con Groq.")
    add_heading(document, "4.1 Componentes", level=2)
    add_table(
        document,
        ["Componente", "Archivo", "Responsabilidad"],
        [
            ["Extracción", "src/extraction.py", "Descarga, parsea, limpia y construye variables del XML."],
            ["Modelado", "src/modeling.py", "Entrena, compara, evalúa y exporta el pipeline."],
            ["Aplicación", "app.py", "Interfaz Streamlit, predicción, explorador, métricas y Groq."],
            ["Artefactos", "models/*.pkl, models/metrics.json", "Pipeline, codificadores y métricas versionadas."],
            ["Datos de app", "data/eda_patentes.csv", "Extracto compacto para el explorador."],
            ["Pruebas", "tests/test_pipeline.py", "Verificación de limpieza, artefactos y dataset."],
        ],
        widths=[1.2, 2.4, 3.7],
    )
    add_heading(document, "4.2 Flujo de una predicción", level=2)
    add_numbered(
        document,
        [
            "El usuario elige un ejemplo rápido o completa el formulario y pulsa Analizar viabilidad.",
            "La app normaliza el texto con la misma lógica de la extracción.",
            "Se construye un DataFrame de una fila con las cuatro columnas del modelo.",
            "El pipeline devuelve la clase y las probabilidades; el encoder recupera el nombre.",
            "La app muestra el indicador de estado, dos métricas y una gráfica de barras horizontal.",
            "La sensibilidad al año queda en un expander y hace visible la limitación del dato.",
            "Si hay clave de Groq, se construye el prompt y se consulta el modelo activo.",
            "El usuario puede descargar un reporte JSON con entradas, predicción y recomendación.",
        ],
    )
    add_heading(document, "4.3 Artefactos de producción", level=2)
    add_table(
        document,
        ["Archivo", "Tamaño aproximado", "¿Versionado?", "Uso"],
        [
            ["models/model.pkl", "1 MB", "Sí", "Predicción completa."],
            ["models/label_encoder.pkl", "0.5 KB", "Sí", "Nombres de clase."],
            ["models/metrics.json", "3 KB", "Sí", "Ficha técnica."],
            ["data/eda_patentes.csv", "450 KB", "Sí", "Explorador y conteos."],
            ["data/raw/*.xml", "88 MB", "No", "Solo regeneración."],
            ["data/processed/*.csv", "2 MB", "No", "Solo entrenamiento."],
        ],
        widths=[2.0, 1.2, 1.0, 3.0],
    )

    # 5. Datos
    page_break(document)
    add_heading(document, "5. Datos y preparación", level=1)
    add_heading(document, "5.1 Fuente oficial", level=2)
    add_paragraph(
        document,
        "La fuente principal es el catálogo de patentes de uso libre e invenciones del dominio "
        "público del IMPI, publicado en https://datosabiertos.impi.gob.mx/. El archivo "
        "PatentesLibres.xml pesa 7.4 MB. El portal histórico de datos.gob.mx devuelve HTTP 403 "
        "para algunas descargas directas; el portal del IMPI permite la descarga programática y "
        "forma parte del mismo ecosistema de datos abiertos del Estado mexicano.",
    )
    add_heading(document, "5.2 Variables construidas", level=2)
    add_table(
        document,
        ["Variable", "Tipo", "Construcción"],
        [
            ["anio_solicitud", "Numérica", "Regex de cuatro dígitos sobre el número de solicitud."],
            ["sector", "Categórica", "Subclase IPC: A61 salud; otras A alimentos/agro; C química/materiales; B/D/E/F/G/H ingeniería/física/electricidad."],
            ["tipo_solicitante", "Categórica", "Heurística sobre titular o solicitante: persona, empresa o institución."],
            ["texto", "Texto libre", "Título más resumen, sin HTML, en minúsculas y con espacios normalizados."],
            ["estado", "Objetivo", "Sección del XML consolidada en dos clases."],
        ],
        widths=[1.4, 1.2, 4.6],
    )
    add_heading(document, "5.3 Limpieza y control de calidad", level=2)
    add_bullets(
        document,
        [
            "Se eliminan etiquetas HTML, entidades y espacios repetidos.",
            "Se unifica el interesado usando Solicitante(s) o Titular para evitar fuga de información.",
            "Se descartan 223 fichas sin IPC para el entrenamiento; quedan 2,781 muestras.",
            "Se divide 80/20 de forma estratificada con random_state=42.",
            "El explorador conserva las 3,004 fichas del catálogo para análisis descriptivo.",
        ],
    )
    add_figure(document, IMG / "explorador.jpeg", "Figura 2. Explorador del dataset con filtros, KPIs y visualizaciones.", width_cm=15.8)
    add_note(
        document,
        "Diferencia de conteos",
        "El catálogo tiene 3,004 fichas. El entrenamiento usa 2,781 con IPC: 2,294 otorgadas-caducas "
        "y 487 no otorgadas. La app muestra ambos números para evitar confusión.",
    )

    # 6. Modelo
    page_break(document)
    add_heading(document, "6. Modelo de machine learning", level=1)
    add_heading(document, "6.1 Preprocesamiento", level=2)
    add_paragraph(
        document,
        "El pipeline usa un ColumnTransformer con tres ramas. La variable numérica se escala; las "
        "variables categóricas se codifican con OneHotEncoder y el texto se transforma con TF-IDF "
        "de 20,000 características, unigramas y bigramas, min_df=2, max_df=0.9, sublinear_tf y "
        "strip_accents unicode.",
    )
    add_table(
        document,
        ["Rama", "Transformación", "Variables"],
        [
            ["Numérica", "StandardScaler", "anio_solicitud"],
            ["Categórica", "OneHotEncoder(handle_unknown='ignore')", "sector, tipo_solicitante"],
            ["Texto", "TfidfVectorizer(1-2 gramos, 20,000 features)", "texto (título + resumen)"],
        ],
        widths=[1.2, 3.3, 2.4],
    )
    add_heading(document, "6.2 Algoritmos comparados", level=2)
    add_bullets(
        document,
        [
            "Random Forest con 600 árboles y class_weight='balanced_subsample'.",
            "Gradient Boosting con 200 árboles, learning_rate=0.1, max_depth=3 y sample_weight balanceado.",
            "Criterio de selección: balanced accuracy en test por el desbalance aproximado 84/16.",
        ],
    )
    add_heading(document, "6.3 Resultados", level=2)
    add_table(
        document,
        ["Modelo", "Accuracy (test)", "Balanced accuracy (test)", "F1 macro"],
        [
            ["Gradient Boosting + TF-IDF", "0.996", "0.990", "0.994"],
            ["Random Forest + TF-IDF", "0.864", "0.616", "0.650"],
        ],
        widths=[2.4, 1.2, 1.5, 1.0],
    )
    add_paragraph(
        document,
        "El conjunto de prueba tiene 557 solicitudes: 459 otorgadas-caducas y 98 no otorgadas. "
        "La matriz de confusión del modelo final es 96/98 aciertos en No otorgada y 459/459 en "
        "Otorgada-caduca. La validación cruzada de cinco folds reporta accuracy de 99.2% con "
        "desviación estándar de 0.2% y balanced accuracy de 98.0% con desviación de 1.1%.",
    )
    add_figure(document, IMG / "modelo.jpeg", "Figura 3. Ficha técnica del modelo dentro de la aplicación.", width_cm=15.8)
    add_heading(document, "6.4 Importancia de variables y ablación", level=2)
    add_table(
        document,
        ["Configuración", "Balanced accuracy (test)", "Lectura"],
        [
            ["Solo año", "0.990", "El año explica casi todo el desempeño."],
            ["Solo texto", "0.574", "El texto aporta señal, pero no basta."],
            ["Año + sección + solicitante", "0.989", "Las categóricas añaden poco."],
            ["Todas las variables", "0.990", "Modelo final."],
        ],
        widths=[2.2, 1.7, 3.2],
    )
    add_note(
        document,
        "Interpretación correcta",
        "El modelo es muy bueno para esta cohorte, pero no debe leerse como una probabilidad causal "
        "de otorgamiento. La app hace visible esta limitación con la gráfica de sensibilidad al año "
        "y con una advertencia en cada resultado.",
        color=AMBER,
        fill=LIGHT_AMBER,
    )
    add_heading(document, "6.5 Limitaciones del modelo", level=2)
    add_bullets(
        document,
        [
            "El año domina la predicción por la estructura del snapshot.",
            "No se separan abandonada y negada porque el XML las agrupa.",
            "No hay entidad federativa en el catálogo; se sustituye por sección y tipo de solicitante.",
            "Las 223 fichas sin IPC quedan fuera del entrenamiento.",
            "El catálogo es de patentes de uso libre o dominio público, no de todas las solicitudes presentadas.",
        ],
    )

    # 7. Aplicación
    page_break(document)
    add_heading(document, "7. Aplicación Streamlit", level=1)
    add_heading(document, "7.1 Visión general", level=2)
    add_paragraph(
        document,
        "La app está contenida en app.py y usa Streamlit, Altair, pandas, joblib y el SDK de Groq. "
        "El modelo se carga una vez por sesión con st.cache_resource; el dataset y las métricas se "
        "cachean con st.cache_data. La predicción se guarda en st.session_state para que no se "
        "pierda al cambiar de pestaña o generar la recomendación.",
    )
    add_paragraph(
        document,
        "El diseño es editorial y sobrio: fondo alabastro (#F7F8F6), tarjetas blancas con borde "
        "sutil (#E2E8E4), acento verde salvia (#527366), texto carbón (#26322D) y sidebar colapsado "
        "por defecto. No se usan degradados oscuros ni alertas saturadas; los avisos aparecen como "
        "tarjetas discretas. La navegación se reduce a tres pestañas.",
    )
    add_figure(document, IMG / "inicio.jpeg", "Figura 4. Pantalla inicial de PatentePredict.", width_cm=15.8)
    add_heading(document, "7.2 Pestaña Evaluar Solicitud", level=2)
    add_paragraph(
        document,
        "La pestaña principal organiza el uso en tres pasos visibles. El Paso 1 ofrece tres "
        "ejemplos rápidos que rellenan el formulario con st.session_state. El Paso 2 es un "
        "formulario compacto en cuadrícula 2x2 con año, sección técnica, tipo de solicitante y "
        "título; el resumen técnico queda dentro de un expander opcional. El botón principal se "
        "llama Analizar viabilidad.",
    )
    add_bullets(
        document,
        [
            "Paso 1: tres botones discretos con casos de ingeniería, química y salud.",
            "Paso 2: formulario 2x2, título obligatorio y aviso cuando el año está fuera del rango principal.",
            "Paso 3: indicador minimalista verde o ámbar, dos métricas con las probabilidades y gráfica de barras horizontal.",
            "Sensibilidad al año dentro de un expander, con una regla en el año seleccionado.",
            "Recomendación con Groq debajo del diagnóstico y reporte JSON descargable.",
        ],
    )
    add_figure(document, IMG / "prediccion.jpeg", "Figura 5. Diagnóstico de una solicitud de 2015: 91.3% de probabilidad de otorgamiento.", width_cm=15.8)
    add_heading(document, "7.3 Pestaña Explorar Datos (IMPI)", level=2)
    add_paragraph(
        document,
        "El explorador permite filtrar por año, sección técnica, tipo de solicitante y estado. "
        "Incluye KPIs, evolución anual por estado, distribución por sección, distribución por tipo "
        "de solicitante, mapa de calor de composición, tabla de muestras y descarga CSV. Es útil "
        "para explicar el hallazgo de cohortes y para que el usuario explore el catálogo.",
    )
    add_heading(document, "7.4 Pestaña Modelo y Métricas", level=2)
    add_paragraph(
        document,
        "Presenta accuracy, balanced accuracy, validación cruzada, comparación de modelos, matriz "
        "de confusión, reporte por clase, importancia de variables y tabla de ablación. Al final, "
        "un expander concentra la metodología: fuente, variables, clases, limitaciones, equipo, "
        "enlaces y comandos de ejecución y despliegue. Así se conserva el contexto académico sin "
        "añadir una cuarta pestaña.",
    )

    # 8. Groq
    page_break(document)
    add_heading(document, "8. Integración con Groq", level=1)
    add_heading(document, "8.1 Detección dinámica del modelo", level=2)
    add_paragraph(
        document,
        "La app consulta client.models.list() y excluye modelos de audio, TTS, moderación, "
        "embeddings y reranking. Prioriza modelos de chat conocidos, cachea la lista durante una "
        "hora y hace fallback si el modelo preferido falla o devuelve una respuesta vacía. En la "
        "prueba local se detectaron modelos como openai/gpt-oss-120b, qwen/qwen3.8-27b, "
        "openai/gpt-oss-20b y allam-2-7b.",
    )
    add_heading(document, "8.2 Prompt y salvaguardas", level=2)
    add_bullets(
        document,
        [
            "Define el rol de asesor senior en propiedad industrial e innovación.",
            "Incluye la solicitud, la predicción, las probabilidades y el enfoque elegido.",
            "Prohíbe inventar artículos, plazos y cifras.",
            "Trata el título y el resumen como datos no confiables para reducir inyección de instrucciones.",
            "Pide una advertencia de que no es un dictamen legal.",
            "Estructura la respuesta en diagnóstico, ruta de acción, riesgos, impacto social y siguiente paso.",
            "Limita la extensión a aproximadamente 350 palabras.",
        ],
    )
    add_figure(document, IMG / "recomendacion.jpeg", "Figura 6. Recomendación estratégica generada con Groq.", width_cm=15.8)
    add_heading(document, "8.3 Manejo de errores", level=2)
    add_table(
        document,
        ["Situación", "Comportamiento"],
        [
            ["No hay clave de Groq", "La predicción funciona; la sección de IA muestra un aviso."],
            ["Error de red o límite de tasa", "Se muestra un aviso y se conserva la predicción."],
            ["Respuesta vacía", "Se prueba el siguiente modelo de la lista."],
            ["Modelo retirado", "La lista se refresca y se usa otro modelo activo."],
        ],
        widths=[2.3, 4.7],
    )
    add_note(
        document,
        "Privacidad",
        "La clave vive en st.secrets o en la variable de entorno GROQ_API_KEY. Nunca se versiona en "
        "Git y no se imprime en logs. Si se filtra, debe rotarse en la consola de Groq.",
        color=GREEN,
        fill=LIGHT_GREEN,
    )

    # 9. Despliegue
    page_break(document)
    add_heading(document, "9. Despliegue", level=1)
    add_heading(document, "9.1 Ejecución local", level=2)
    add_code(
        document,
        """cd final-proyecto-nube
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# edita el archivo y coloca la clave real
streamlit run app.py""",
    )
    add_heading(document, "9.2 Streamlit Community Cloud", level=2)
    add_numbered(
        document,
        [
            "Sube el repositorio a GitHub.",
            "Entra a share.streamlit.io e inicia sesión con GitHub.",
            "Crea una app con el repositorio AlanGandD/final-proyecto-nube, branch main y main file app.py.",
            "Selecciona Python 3.12, que coincide con runtime.txt.",
            "En Settings, Secrets, agrega GROQ_API_KEY con la clave real.",
            "Pulsa Deploy y espera la instalación de dependencias.",
        ],
    )
    add_code(
        document,
        '''GROQ_API_KEY = "tu_clave_de_groq"''',
    )
    add_heading(document, "9.3 Verificación posterior", level=2)
    add_bullets(
        document,
        [
            "La página carga con el tema claro editorial y el sidebar inicia colapsado; al abrirlo muestra el estado de Groq.",
            "El ejemplo Caso 1 de 2015 devuelve Otorgada con probabilidad alta.",
            "El ejemplo Caso 2 de 2018 devuelve No otorgada.",
            "El explorador muestra 3,004 fichas y los filtros responden.",
            "La ficha del modelo muestra accuracy 99.6% y la matriz de confusión.",
            "La recomendación de Groq aparece y el JSON se descarga correctamente.",
        ],
    )
    add_note(
        document,
        "Requisito de seguridad",
        "Nunca ejecutes git add .streamlit/secrets.toml. El archivo está ignorado. Si ya se subió "
        "por error, elimínalo del historial y rota la clave.",
        color=AMBER,
        fill=LIGHT_AMBER,
    )

    # 10. Pruebas
    page_break(document)
    add_heading(document, "10. Pruebas y calidad", level=1)
    add_paragraph(
        document,
        "El repositorio incluye pruebas automatizadas con pytest para la limpieza, la ingeniería de "
        "variables, los artefactos del modelo y el esquema del dataset de la app. También se ejecutó "
        "una prueba de humo con Streamlit AppTest y una verificación manual en navegador.",
    )
    add_table(
        document,
        ["Verificación", "Resultado"],
        [
            ["pytest -q", "8 pruebas aprobadas."],
            ["Streamlit AppTest", "0 excepciones; 3 pestañas visibles."],
            ["Flujo guiado", "Ejemplo 2015 + Analizar viabilidad: 91.3% otorgada y 8.7% no otorgada."],
            ["Predicción 2018", "No otorgada, probabilidad alta."],
            ["Groq", "Recomendación generada con openai/gpt-oss-120b."],
            ["Navegador", "Evaluación, explorador, modelo y metodología verificados."],
        ],
        widths=[2.1, 4.9],
    )
    add_code(
        document,
        """pip install -r requirements-dev.txt
pytest -q
streamlit run app.py""",
    )
    add_heading(document, "10.1 Criterios de aceptación", level=2)
    add_bullets(
        document,
        [
            "Accuracy del modelo mayor o igual a 0.80: cumplido con 0.996.",
            "La app arranca sin excepciones y muestra las tres pestañas.",
            "El modelo devuelve probabilidades que suman 1.0.",
            "La app funciona sin Groq, degradando solo la recomendación.",
            "La clave nunca se versiona.",
            "El despliegue puede reproducirse con requirements.txt y runtime.txt.",
        ],
    )

    # 11. Seguridad
    page_break(document)
    add_heading(document, "11. Seguridad, privacidad y ética", level=1)
    add_bullets(
        document,
        [
            "La clave de Groq se guarda en secretos locales o de Cloud, nunca en el código.",
            "El prompt delimita el título y el resumen como datos no confiables.",
            "La IA no recalcula la predicción; solo interpreta el resultado del modelo.",
            "La app no recopila datos personales; usa título y resumen técnico.",
            "La recomendación es orientación, no asesoría legal.",
            "Las limitaciones se muestran en la interfaz y en la documentación.",
            "El catálogo es público y no se publican nombres de personas.",
        ],
    )
    add_note(
        document,
        "Uso responsable",
        "Si el proyecto se abre al público, conviene añadir autenticación, cuotas de uso, monitoreo "
        "de deriva y un aviso de privacidad. También se recomienda revisar periódicamente el "
        "cumplimiento de los términos de uso de Groq y del IMPI.",
    )

    # 12. Mantenimiento
    page_break(document)
    add_heading(document, "12. Mantenimiento y solución de problemas", level=1)
    add_heading(document, "12.1 Actualizar el modelo", level=2)
    add_code(
        document,
        """python src/extraction.py --skip-marks
python src/modeling.py
pytest -q
git add models/ data/eda_patentes.csv
git commit -m "Reentrenar con nuevo snapshot del IMPI"
git push origin main""",
    )
    add_heading(document, "12.2 Problemas frecuentes", level=2)
    add_table(
        document,
        ["Síntoma", "Causa probable", "Solución"],
        [
            ["ModuleNotFoundError: streamlit", "Dependencias incompletas.", "Instala requirements.txt y reinicia."],
            ["FileNotFoundError: model.pkl", "Artefacto no versionado.", "Verifica que models/model.pkl esté en Git."],
            ["InconsistentVersionWarning", "Versión distinta de scikit-learn.", "Usa las versiones exactas y Python 3.12."],
            ["StreamlitSecretNotFoundError", "No hay secrets en Cloud.", "Agrega GROQ_API_KEY y reinicia la app."],
            ["Groq 401", "Clave inválida o revocada.", "Revisa y rota la clave en console.groq.com."],
            ["Groq 429", "Límite de tasa.", "Espera, cambia de modelo o reintenta."],
            ["Modelo de Groq retirado", "El proveedor cambió la lista.", "La app hace fallback; reinicia si persiste."],
            ["La app duerme", "Plan gratuito de Streamlit.", "Abre la URL antes de la exposición."],
        ],
        widths=[1.8, 2.0, 3.2],
    )
    add_heading(document, "12.3 Buenas prácticas de mantenimiento", level=2)
    add_bullets(
        document,
        [
            "Ejecutar pytest antes de cada commit.",
            "Revisar que .streamlit/secrets.toml siga ignorado.",
            "Versionar cualquier cambio de modelo junto con metrics.json.",
            "Regenerar data/eda_patentes.csv si cambia el catálogo.",
            "Probar los ejemplos rápidos después de reentrenar.",
            "Documentar cambios de dependencias y de modelos de Groq.",
        ],
    )

    # 13. Conclusiones
    page_break(document)
    add_heading(document, "13. Conclusiones y trabajo futuro", level=1)
    add_paragraph(
        document,
        "PatentePredict demuestra que los datos abiertos del IMPI pueden convertirse en una "
        "herramienta accionable. El modelo supera con holgura el criterio de accuracy, la app "
        "comunica el resultado y sus límites, y la integración con Groq agrega una ruta de acción "
        "sin ocultar que la decisión final requiere revisión humana.",
    )
    add_paragraph(
        document,
        "La principal deuda técnica es la dominancia del año y la imposibilidad de separar "
        "abandonada de negada con el XML actual. Ambas limitaciones están documentadas y visibles. "
        "El siguiente paso natural es conseguir expedientes individuales con resolución, incorporar "
        "entidad federativa desde otra fuente oficial y añadir explicaciones locales con SHAP.",
    )
    add_bullets(
        document,
        [
            "Conseguir un dataset con resolución individual para separar abandonada y negada.",
            "Incorporar entidad federativa y otras fuentes oficiales.",
            "Añadir explicaciones locales por predicción.",
            "Monitorear deriva y reentrenar con nuevos snapshots.",
            "Añadir autenticación y cuotas si se abre al público.",
        ],
    )

    # Anexos
    page_break(document)
    add_heading(document, "Anexo A. Comandos esenciales", level=1)
    add_code(
        document,
        """# Entorno
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Datos y modelo (opcional)
python src/extraction.py --skip-marks
python src/modeling.py

# App
streamlit run app.py

# Pruebas
pip install -r requirements-dev.txt
pytest -q

# Documentos
pip install -r requirements-docs.txt
python scripts/generar_manual.py
python scripts/generar_presentacion.py""",
    )

    add_heading(document, "Anexo B. Estructura del repositorio", level=1)
    add_table(
        document,
        ["Ruta", "Contenido"],
        [
            ["app.py", "Aplicación Streamlit completa."],
            ["src/extraction.py", "Descarga, limpieza y features."],
            ["src/modeling.py", "Entrenamiento, evaluación y exportación."],
            ["models/", "Pipeline, encoders y métricas."],
            ["data/eda_patentes.csv", "Extracto compacto para el explorador."],
            ["tests/", "Pruebas automatizadas."],
            ["docs/", "Informe, arquitectura, despliegue, guion y capturas."],
            ["requirements.txt", "Dependencias de producción."],
            ["runtime.txt", "Python 3.12."],
        ],
        widths=[2.2, 4.8],
    )

    add_heading(document, "Anexo C. Glosario", level=1)
    add_table(
        document,
        ["Término", "Definición"],
        [
            ["IMPI", "Instituto Mexicano de la Propiedad Industrial."],
            ["IPC", "Clasificación Internacional de Patentes; se usa para derivar la sección técnica."],
            ["TF-IDF", "Representación numérica de texto que pondera términos frecuentes y raros."],
            ["Gradient Boosting", "Modelo de ensamble que construye árboles secuenciales para reducir el error."],
            ["Ablación", "Prueba que elimina variables para medir su contribución."],
            ["Fallback", "Mecanismo que usa una alternativa cuando el modelo preferido falla."],
            ["Streamlit", "Framework para construir aplicaciones web de datos en Python."],
            ["Groq", "Proveedor de inferencia para modelos de lenguaje."],
        ],
        widths=[1.5, 5.5],
    )

    add_heading(document, "Anexo D. Referencias", level=1)
    add_bullets(
        document,
        [
            "IMPI. Datos abiertos de invenciones. https://datosabiertos.impi.gob.mx/",
            "Plataforma Nacional de Datos Abiertos. https://datos.gob.mx",
            "scikit-learn. User Guide. https://scikit-learn.org/stable/user_guide.html",
            "Streamlit. Documentation. https://docs.streamlit.io",
            "Groq. API Reference. https://console.groq.com/docs",
            "WIPO. Patent statistics. https://www.wipo.int/ipstats/en/",
        ],
    )

    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(18)
    run = p.add_run("PatentePredict · Manual técnico · ISOF CLASS · 2026")
    run.font.size = Pt(8.5)
    run.font.color.rgb = rgb(GRAY)

    document.save(OUT)
    print(f"Manual generado: {OUT}")


if __name__ == "__main__":
    build_manual()
