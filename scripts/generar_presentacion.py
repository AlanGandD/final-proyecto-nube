#!/usr/bin/env python3
"""Genera la presentación PPTX de PatentePredict.

Uso:
    .venv/bin/python scripts/generar_presentacion.py

Requiere:
    pip install -r requirements-docs.txt
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
IMG = DOCS / "img"
OUT = DOCS / "Presentacion_PatentePredict.pptx"
METRICS = json.loads((ROOT / "models" / "metrics.json").read_text(encoding="utf-8"))
EDA = pd.read_csv(ROOT / "data" / "eda_patentes.csv")
TMP = Path(tempfile.mkdtemp(prefix="patentepredict_presentacion_"))

# Paleta
NAVY = "0B0D14"
CARD = "141724"
CARD_2 = "1B2030"
BORDER = "2A3045"
WHITE = "FFFFFF"
TEXT = "E2E8F0"
MUTED = "94A3B8"
PURPLE = "8B5CF6"
PURPLE_LIGHT = "C4B5FD"
BLUE = "60A5FA"
GREEN = "34D399"
AMBER = "FBBF24"
PINK = "F472B6"

FONT = "Arial"
SLIDE_W = 13.333
SLIDE_H = 7.5


def rgb(hex_color: str) -> RGBColor:
    return RGBColor.from_string(hex_color)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


def crear_fondo() -> Path:
    width, height = 1920, 1080
    image = Image.new("RGB", (width, height), f"#{NAVY}")
    draw = ImageDraw.Draw(image)

    for y in range(height):
        ratio = y / height
        r = int(9 + 12 * ratio)
        g = int(11 + 8 * ratio)
        b = int(18 + 25 * ratio)
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.ellipse((-430, -460, 780, 640), fill=(139, 92, 246, 58))
    od.ellipse((1320, -380, 2150, 500), fill=(37, 99, 235, 42))
    od.ellipse((980, 760, 1750, 1400), fill=(16, 185, 129, 22))
    image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(image)

    # Retícula técnica muy sutil.
    for x in range(0, width, 80):
        draw.line([(x, 0), (x, height)], fill=(18, 22, 38), width=1)
    for y in range(0, height, 80):
        draw.line([(0, y), (width, y)], fill=(18, 22, 38), width=1)

    # Línea de acento inferior.
    draw.rectangle((0, height - 5, width, height), fill=(109, 40, 217))

    path = TMP / "fondo_presentacion.png"
    image.save(path, quality=95)
    return path


# ---------------------------------------------------------------------------
# Utilidades de PowerPoint
# ---------------------------------------------------------------------------
def add_bg(slide, background: Path) -> None:
    slide.shapes.add_picture(str(background), 0, 0, width=Inches(SLIDE_W), height=Inches(SLIDE_H))


def add_text(
    slide,
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    size: float = 14,
    color: str = TEXT,
    bold: bool = False,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    line_spacing: float = 1.0,
    margins: float = 0.0,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(margins)
    tf.margin_right = Inches(margins)
    tf.margin_top = Inches(margins)
    tf.margin_bottom = Inches(margins)
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(color)
    return box


def add_paragraphs(
    slide,
    lines: list[tuple[str, float, str, bool]],
    x: float,
    y: float,
    w: float,
    h: float,
    space_after: float = 7,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for i, (text, size, color, bold) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.08
        run = p.add_run()
        run.text = text
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = rgb(color)
    return box


def add_bullets(
    slide,
    items: list[str],
    x: float,
    y: float,
    w: float,
    h: float,
    size: float = 13,
    color: str = TEXT,
    bullet_color: str = PURPLE_LIGHT,
    space_after: float = 7,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.08
        r1 = p.add_run()
        r1.text = "•  "
        r1.font.name = FONT
        r1.font.size = Pt(size)
        r1.font.bold = True
        r1.font.color.rgb = rgb(bullet_color)
        r2 = p.add_run()
        r2.text = item
        r2.font.name = FONT
        r2.font.size = Pt(size)
        r2.font.color.rgb = rgb(color)
    return box


def rounded_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str = CARD,
    line: str = BORDER,
    radius: float = 0.10,
    line_width: float = 1.0,
):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.adjustments[0] = radius
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    shape.line.color.rgb = rgb(line)
    shape.line.width = Pt(line_width)
    shape.shadow.inherit = False
    shape.text_frame.text = ""
    return shape


def add_rect(slide, x: float, y: float, w: float, h: float, fill: str, line: str | None = None):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = rgb(line)
        shape.line.width = Pt(0.8)
    shape.shadow.inherit = False
    return shape


def add_arrow(slide, x: float, y: float, w: float, h: float, color: str = PURPLE):
    shape = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(color)
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def add_pill(slide, text: str, x: float, y: float, w: float, color: str = PURPLE, fill: str = "241B45"):
    shape = rounded_rect(slide, x, y, w, 0.32, fill=fill, line=color, radius=0.5, line_width=0.8)
    add_text(slide, text, x + 0.12, y + 0.05, w - 0.24, 0.22, size=9.5, color=color, bold=True)


def add_slide_title(slide, kicker: str, title: str, subtitle: str | None = None) -> None:
    add_text(slide, kicker.upper(), 0.78, 0.45, 10.8, 0.28, size=10.5, color=PURPLE_LIGHT, bold=True)
    add_text(slide, title, 0.78, 0.78, 11.8, 0.68, size=31, color=WHITE, bold=True)
    add_rect(slide, 0.78, 1.48, 0.72, 0.045, PURPLE)
    if subtitle:
        add_text(slide, subtitle, 0.78, 1.65, 11.7, 0.55, size=13.5, color=MUTED)


def add_footer(slide, number: int, total: int = 12) -> None:
    add_text(slide, "PatentePredict · ISOF CLASS", 0.78, 7.12, 5.0, 0.2, size=8.5, color=MUTED)
    add_text(slide, f"{number:02d} / {total:02d}", 11.85, 7.12, 0.7, 0.2, size=8.5, color=MUTED, align=PP_ALIGN.RIGHT)


def add_image_fit(slide, path: Path, x: float, y: float, w: float, h: float, border: bool = True):
    with Image.open(path) as im:
        iw, ih = im.size
    aspect = iw / ih
    box_aspect = w / h
    if aspect > box_aspect:
        pw = w
        ph = w / aspect
    else:
        ph = h
        pw = h * aspect
    px = x + (w - pw) / 2
    py = y + (h - ph) / 2
    pic = slide.shapes.add_picture(str(path), Inches(px), Inches(py), width=Inches(pw), height=Inches(ph))
    if border:
        pic.line.color.rgb = rgb(BORDER)
        pic.line.width = Pt(1)
    return pic


def add_kpi(slide, x: float, y: float, w: float, h: float, value: str, label: str, color: str = WHITE, accent: str = PURPLE):
    rounded_rect(slide, x, y, w, h, fill=CARD, line=BORDER, radius=0.12)
    add_rect(slide, x, y, w, 0.055, accent)
    add_text(slide, value, x + 0.18, y + 0.22, w - 0.36, 0.55, size=28, color=color, bold=True)
    add_text(slide, label, x + 0.18, y + 0.86, w - 0.36, 0.42, size=10, color=MUTED)


def add_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    number: str | None = None,
    accent: str = PURPLE,
    fill: str = CARD,
):
    rounded_rect(slide, x, y, w, h, fill=fill, line=BORDER, radius=0.10)
    add_rect(slide, x, y, 0.055, h, accent)
    if number:
        add_text(slide, number, x + 0.2, y + 0.15, 0.55, 0.28, size=10, color=accent, bold=True)
        add_text(slide, title, x + 0.2, y + 0.5, w - 0.4, 0.52, size=15, color=WHITE, bold=True)
        add_text(slide, body, x + 0.2, y + 1.12, w - 0.4, h - 1.28, size=11, color=MUTED)
    else:
        add_text(slide, title, x + 0.2, y + 0.2, w - 0.4, 0.35, size=13.5, color=WHITE, bold=True)
        add_text(slide, body, x + 0.2, y + 0.64, w - 0.4, h - 0.8, size=11, color=MUTED)


def add_table(
    slide,
    headers: list[str],
    rows: list[list[str]],
    x: float,
    y: float,
    w: float,
    h: float,
    col_widths: list[float],
    font_size: float = 10,
    first_col_color: str = PURPLE_LIGHT,
):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    table = shape.table
    total = sum(col_widths)
    for i, width in enumerate(col_widths):
        table.columns[i].width = Inches(w * width / total)

    for i, header in enumerate(headers):
        cell = table.cell(0, i)
        cell.text = ""
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(PURPLE)
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(0.04)
        cell.margin_bottom = Inches(0.04)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        run = p.add_run()
        run.text = header
        run.font.name = FONT
        run.font.size = Pt(font_size)
        run.font.bold = True
        run.font.color.rgb = rgb(WHITE)

    for r, row in enumerate(rows, start=1):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.text = ""
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(CARD if r % 2 else CARD_2)
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            run = p.add_run()
            run.text = str(value)
            run.font.name = FONT
            run.font.size = Pt(font_size)
            run.font.bold = c == 0
            run.font.color.rgb = rgb(first_col_color if c == 0 else TEXT)
    return table


def add_chart_bars(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    categories: list[str],
    series: list[tuple[str, list[float], str]],
    chart_type=XL_CHART_TYPE.COLUMN_CLUSTERED,
    number_format: str = "0.0%",
    legend: bool = True,
    max_value: float | None = None,
):
    data = CategoryChartData()
    data.categories = categories
    for name, values, _ in series:
        data.add_series(name, values)
    chart = slide.shapes.add_chart(chart_type, Inches(x), Inches(y), Inches(w), Inches(h), data).chart
    chart.font.name = FONT
    chart.font.size = Pt(9)
    chart.font.color.rgb = rgb(MUTED)
    chart.has_title = False
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.TOP
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(9)
    chart.plots[0].gap_width = 55
    chart.plots[0].overlap = -10
    chart.value_axis.has_major_gridlines = False
    chart.value_axis.visible = False
    if max_value is not None:
        chart.value_axis.maximum_scale = max_value
    chart.category_axis.format.line.color.rgb = rgb(BORDER)
    chart.category_axis.tick_labels.font.size = Pt(9)
    for idx, (_, values, color) in enumerate(series):
        s = chart.series[idx]
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = rgb(color)
        s.format.line.fill.background()
        s.has_data_labels = True
        s.data_labels.font.size = Pt(8)
        s.data_labels.font.color.rgb = rgb(TEXT)
        s.data_labels.number_format = number_format
        s.data_labels.number_format_is_linked = False
    return chart


def add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text.strip()


# ---------------------------------------------------------------------------
# Diapositivas
# ---------------------------------------------------------------------------
def build_presentation() -> None:
    background = crear_fondo()
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    blank = prs.slide_layouts[6]

    # 1. Portada
    slide = prs.slides.add_slide(blank)
    add_bg(slide, background)
    add_pill(slide, "PROYECTO FINAL · ISOF CLASS", 0.8, 0.88, 2.55)
    add_text(slide, "PatentePredict", 0.78, 1.38, 6.3, 1.0, size=50, color=WHITE, bold=True)
    add_text(
        slide,
        "Clasificación del estado de solicitudes de patente con datos abiertos, machine learning e IA generativa.",
        0.8,
        2.55,
        6.05,
        1.0,
        size=18,
        color=MUTED,
        line_spacing=1.12,
    )
    add_pill(slide, "IMPI · DATOS ABIERTOS", 0.8, 3.85, 2.2, color=GREEN, fill="102A24")
    add_pill(slide, "STREAMLIT", 3.12, 3.85, 1.38, color=BLUE, fill="132238")
    add_pill(slide, "GROQ API", 4.62, 3.85, 1.35, color=AMBER, fill="2B2314")
    add_text(slide, "Alan", 0.8, 5.25, 0.7, 0.25, size=11, color=PURPLE_LIGHT, bold=True)
    add_text(slide, "Datos y modelo", 1.52, 5.24, 2.2, 0.28, size=12, color=TEXT)
    add_text(slide, "Sarahi", 0.8, 5.62, 0.7, 0.25, size=11, color=PURPLE_LIGHT, bold=True)
    add_text(slide, "App, Groq y despliegue", 1.52, 5.61, 2.8, 0.28, size=12, color=TEXT)
    add_text(slide, "Dra. Aiblis Susej Herrera Palafox · Noviembre 2026", 0.8, 6.55, 5.9, 0.3, size=10.5, color=MUTED)

    rounded_rect(slide, 7.25, 1.05, 5.45, 5.35, fill="121624", line="353B52", radius=0.06)
    add_image_fit(slide, IMG / "prediccion.jpeg", 7.45, 1.26, 5.05, 4.35, border=True)
    add_text(slide, "Vista de Evaluar Solicitud", 7.45, 5.72, 5.05, 0.25, size=9, color=MUTED, align=PP_ALIGN.CENTER)

    add_notes(
        slide,
        "Abrir con una pregunta: si una persona presenta una solicitud de patente, puede saber de antemano "
        "qué tan probable es que prospere. PatentePredict usa datos abiertos del IMPI, un modelo de machine learning "
        "y una capa de IA generativa para responder esa pregunta y sugerir qué hacer después. "
        "Alan construyó datos y modelo; Sarahi, la aplicación, Groq y el despliegue.",
    )

    # 2. Problema
    slide = prs.slides.add_slide(blank)
    add_bg(slide, background)
    add_slide_title(
        slide,
        "El problema",
        "Una solicitud de patente no es una certeza",
        "El inventor invierte tiempo y dinero antes de saber si su solicitud prosperará. El catálogo del IMPI permite estimar ese riesgo.",
    )
    add_card(
        slide,
        0.78,
        2.55,
        3.75,
        2.55,
        "Datos abiertos",
        "Catálogo de patentes de uso libre e invenciones del dominio público del IMPI. Es público, verificable y reproducible.",
        "01",
        PURPLE,
    )
    add_card(
        slide,
        4.78,
        2.55,
        3.75,
        2.55,
        "Predicción binaria",
        "El modelo estima si la solicitud terminará en Otorgada-caduca o No otorgada a partir de cuatro señales.",
        "02",
        BLUE,
    )
    add_card(
        slide,
        8.78,
        2.55,
        3.75,
        2.55,
        "Ruta de acción",
        "La app traduce la probabilidad en recomendaciones de comercialización, financiamiento, impacto y riesgos.",
        "03",
        GREEN,
    )
    rounded_rect(slide, 0.78, 5.55, 11.75, 0.9, fill="102A24", line="1F6B57", radius=0.10)
    add_text(
        slide,
        "La app no promete resultados ni sustituye al IMPI: orienta la decisión con probabilidad, contexto y transparencia.",
        1.02,
        5.78,
        11.25,
        0.42,
        size=13,
        color="BBF7D0",
        bold=True,
    )
    add_notes(
        slide,
        "El problema no es solo predecir: es reducir incertidumbre antes de invertir. "
        "El catálogo del IMPI tiene desenlaces observables. Lo convertimos en una clasificación binaria y en una recomendación accionable. "
        "Dejar claro desde el inicio que es orientación, no un dictamen legal.",
    )

    # 3. Datos
    slide = prs.slides.add_slide(blank)
    add_bg(slide, background)
    add_slide_title(
        slide,
        "Datos",
        "Del catálogo del IMPI a un dataset de trabajo",
        "3,004 fichas limpias. El entrenamiento usa 2,781 con IPC; las 223 sin sección técnica se excluyen.",
    )
    add_kpi(slide, 0.78, 2.08, 2.78, 1.22, "3,004", "fichas del catálogo", accent=PURPLE)
    add_kpi(slide, 3.75, 2.08, 2.78, 1.22, "2,781", "muestras de entrenamiento", accent=BLUE)
    add_kpi(slide, 6.72, 2.08, 2.78, 1.22, "2,517", "otorgadas-caducas", color=GREEN, accent=GREEN)
    add_kpi(slide, 9.69, 2.08, 2.78, 1.22, "487", "no otorgadas", color=AMBER, accent=AMBER)

    years = [str(y) for y in range(2014, 2022)]
    pivot = EDA.groupby(["anio_solicitud", "estado"]).size().unstack(fill_value=0)
    otorgadas = [int(pivot.loc[int(y), "Otorgada-caduca"]) if int(y) in pivot.index else 0 for y in years]
    no_otorgadas = [int(pivot.loc[int(y), "No otorgada"]) if int(y) in pivot.index else 0 for y in years]
    add_text(slide, "Solicitudes por año y estado", 0.82, 3.55, 4.5, 0.3, size=12, color=WHITE, bold=True)
    add_chart_bars(
        slide,
        0.72,
        3.88,
        7.45,
        2.65,
        years,
        [("Otorgada-caduca", otorgadas, GREEN), ("No otorgada", no_otorgadas, AMBER)],
        chart_type=XL_CHART_TYPE.COLUMN_STACKED,
        number_format="0",
        max_value=None,
    )

    rounded_rect(slide, 8.48, 3.55, 4.05, 2.95, fill="201A12", line="7C5A1C", radius=0.10)
    add_text(slide, "Hallazgo del snapshot", 8.72, 3.78, 3.55, 0.3, size=12, color=AMBER, bold=True)
    add_text(
        slide,
        "Las solicitudes no otorgadas se concentran en 2017-2020; las otorgadas-caducas, en 2014-2016.",
        8.72,
        4.18,
        3.55,
        1.05,
        size=12,
        color=TEXT,
    )
    add_text(
        slide,
        "Eso explica por qué el año domina el modelo. No es causalidad: es la cohorte del catálogo.",
        8.72,
        5.25,
        3.55,
        0.8,
        size=10.5,
        color=MUTED,
    )
    add_text(slide, "Fuente: IMPI · PatentesLibres.xml · datos abiertos", 0.82, 6.72, 6.0, 0.25, size=9, color=MUTED)
    add_notes(
        slide,
        "Los números clave: 3,004 fichas en el catálogo; 2,781 con IPC para entrenar; 2,517 otorgadas-caducas y 487 no otorgadas. "
        "El gráfico muestra la separación por cohortes: 2014-2016 se concentran las otorgadas; 2017-2020, las no otorgadas. "
        "Ese hallazgo es la limitación principal y la explicamos con transparencia.",
    )

    # 4. Arquitectura
    slide = prs.slides.add_slide(blank)
    add_bg(slide, background)
    add_slide_title(
        slide,
        "Arquitectura",
        "Cómo funciona: un pipeline reproducible",
        "Datos y modelo se preparan una vez; la app consume artefactos versionados y no descarga el XML en producción.",
    )
    stages = [
        ("01", "IMPI", "PatentesLibres.xml", "7.4 MB", PURPLE),
        ("02", "Extracción", "limpieza + features", "src/extraction.py", "A78BFA"),
        ("03", "Dataset", "3,004 fichas", "2,781 con IPC", BLUE),
        ("04", "Modelo", "Gradient Boosting", "model.pkl", GREEN),
        ("05", "App", "Streamlit", "app.py", AMBER),
        ("06", "IA", "Groq API", "recomendación", PINK),
    ]
    x = 0.56
    y = 2.02
    w = 1.86
    h = 1.92
    for i, (num, title, line1, line2, accent) in enumerate(stages):
        rounded_rect(slide, x, y, w, h, fill=CARD, line=BORDER, radius=0.10)
        add_text(slide, num, x + 0.16, y + 0.14, 0.5, 0.22, size=9, color=accent, bold=True)
        add_text(slide, title, x + 0.16, y + 0.45, w - 0.32, 0.35, size=15, color=WHITE, bold=True)
        add_text(slide, line1, x + 0.16, y + 0.96, w - 0.32, 0.28, size=9, color=TEXT)
        add_text(slide, line2, x + 0.16, y + 1.3, w - 0.32, 0.3, size=8.5, color=MUTED)
        if i < len(stages) - 1:
            add_arrow(slide, x + w + 0.04, y + h / 2 - 0.09, 0.18, 0.18, color=PURPLE)
        x += w + 0.22

    rounded_rect(slide, 0.78, 4.48, 5.7, 1.55, fill="121624", line=BORDER, radius=0.10)
    add_text(slide, "Datos y machine learning", 1.0, 4.68, 3.0, 0.3, size=12, color=PURPLE_LIGHT, bold=True)
    add_text(
        slide,
        "Scripts reproducibles: descarga, limpieza, features, entrenamiento, evaluación y exportación.",
        1.0,
        5.08,
        5.1,
        0.7,
        size=11,
        color=TEXT,
    )
    rounded_rect(slide, 6.85, 4.48, 5.7, 1.55, fill="102A24", line="1F6B57", radius=0.10)
    add_text(slide, "Producto", 7.07, 4.68, 3.0, 0.3, size=12, color=GREEN, bold=True)
    add_text(
        slide,
        "Streamlit + Groq. La predicción sigue disponible si no hay clave o si la API falla.",
        7.07,
        5.08,
        5.1,
        0.7,
        size=11,
        color=TEXT,
    )
    add_text(slide, "Producción: models/*.pkl + metrics.json + data/eda_patentes.csv", 0.82, 6.55, 8.0, 0.28, size=9.5, color=MUTED)
    add_notes(
        slide,
        "Recorrer el flujo de izquierda a derecha. La parte de datos y modelo es de Alan; la app y Groq, de Sarahi. "
        "Lo importante es que producción no descarga el XML: usa el modelo exportado y un CSV compacto. "
        "Eso hace que la app sea rápida, barata y menos frágil.",
    )

    # 5. Modelo
    slide = prs.slides.add_slide(blank)
    add_bg(slide, background)
    add_slide_title(
        slide,
        "Modelo",
        "Un pipeline, cuatro señales",
        "Variables numéricas, categóricas y texto libre se transforman juntas y alimentan un Gradient Boosting.",
    )
    inputs = [
        ("Año de solicitud", "Numérica · la señal dominante", PURPLE),
        ("Sección técnica", "Categórica · derivada del IPC", BLUE),
        ("Tipo de solicitante", "Categórica · persona, empresa, institución", GREEN),
        ("Texto técnico", "Título + resumen · TF-IDF", AMBER),
    ]
    positions = [(0.78, 2.02), (0.78, 3.08), (0.78, 4.14), (0.78, 5.2)]
    for (title, body, accent), (x, y) in zip(inputs, positions):
        rounded_rect(slide, x, y, 4.05, 0.86, fill=CARD, line=BORDER, radius=0.10)
        add_rect(slide, x, y, 0.055, 0.86, accent)
        add_text(slide, title, x + 0.2, y + 0.12, 3.55, 0.28, size=12, color=WHITE, bold=True)
        add_text(slide, body, x + 0.2, y + 0.45, 3.55, 0.28, size=9.5, color=MUTED)

    add_arrow(slide, 4.98, 3.75, 0.42, 0.32, color=PURPLE)
    rounded_rect(slide, 5.55, 2.02, 3.0, 4.04, fill="121624", line="4C3A85", radius=0.10)
    add_text(slide, "Preprocesamiento", 5.78, 2.25, 2.55, 0.3, size=12, color=PURPLE_LIGHT, bold=True)
    add_bullets(
        slide,
        [
            "StandardScaler para el año",
            "OneHotEncoder para sección y solicitante",
            "TF-IDF de 20,000 features y 1-2 gramos",
        ],
        5.78,
        2.75,
        2.52,
        2.0,
        size=10.5,
        space_after=10,
    )
    add_text(slide, "ColumnTransformer", 5.78, 5.35, 2.5, 0.28, size=9.5, color=MUTED)
    add_arrow(slide, 8.67, 3.75, 0.42, 0.32, color=GREEN)
    rounded_rect(slide, 9.22, 2.02, 3.32, 4.04, fill="102A24", line="1F6B57", radius=0.10)
    add_text(slide, "Gradient Boosting", 9.45, 2.25, 2.85, 0.35, size=13, color=GREEN, bold=True)
    add_text(slide, "200 árboles · learning_rate 0.1 · max_depth 3", 9.45, 2.7, 2.8, 0.5, size=9.5, color=MUTED)
    add_text(slide, "Split 80/20 estratificado", 9.45, 3.42, 2.8, 0.3, size=10, color=TEXT)
    add_text(slide, "Validación cruzada 5-fold", 9.45, 3.82, 2.8, 0.3, size=10, color=TEXT)
    add_text(slide, "Salida: probabilidad por clase", 9.45, 4.35, 2.8, 0.55, size=10.5, color=GREEN, bold=True)
    add_text(slide, "La app muestra la clase más probable y la confianza.", 9.45, 5.0, 2.8, 0.6, size=9.5, color=MUTED)
    add_notes(
        slide,
        "El modelo no recibe una foto ni un expediente completo: recibe cuatro señales construidas. "
        "El año, la sección, el tipo de solicitante y el texto. El ColumnTransformer las trata de forma distinta y las une. "
        "Gradient Boosting fue el mejor de los dos modelos comparados.",
    )

    # 6. Resultados
    slide = prs.slides.add_slide(blank)
    add_bg(slide, background)
    add_slide_title(
        slide,
        "Resultados",
        "El criterio se supera con holgura",
        "Test: 557 solicitudes. El modelo final acierta 96 de 98 no otorgadas y las 459 otorgadas-caducas.",
    )
    add_kpi(slide, 0.78, 2.02, 2.75, 1.15, "99.6%", "accuracy en test", color=GREEN, accent=GREEN)
    add_kpi(slide, 3.74, 2.02, 2.75, 1.15, "99.0%", "balanced accuracy", accent=PURPLE)
    add_kpi(slide, 6.7, 2.02, 2.75, 1.15, "99.2%", "CV accuracy · 5-fold", color=BLUE, accent=BLUE)
    add_kpi(slide, 9.66, 2.02, 2.75, 1.15, "98.0%", "CV balanced accuracy", color=AMBER, accent=AMBER)

    add_text(slide, "Comparación de modelos", 0.82, 3.5, 5.0, 0.3, size=12, color=WHITE, bold=True)
    add_table(
        slide,
        ["Modelo", "Accuracy", "Balanced"],
        [
            ["Gradient Boosting", "0.996", "0.990"],
            ["Random Forest", "0.864", "0.616"],
        ],
        0.78,
        3.87,
        5.75,
        1.3,
        [2.8, 1.1, 1.1],
        font_size=10,
    )
    add_text(slide, "Criterio del proyecto: accuracy >= 0.80. Cumplido.", 0.82, 5.45, 5.3, 0.3, size=10, color=GREEN, bold=True)

    add_text(slide, "Matriz de confusión · test", 7.0, 3.5, 4.0, 0.3, size=12, color=WHITE, bold=True)
    rounded_rect(slide, 7.0, 3.9, 5.4, 2.0, fill=CARD, line=BORDER, radius=0.08)
    add_text(slide, "Real / Predicho", 7.18, 4.05, 1.2, 0.25, size=8.5, color=MUTED, bold=True)
    add_text(slide, "No otorgada", 8.7, 4.05, 1.2, 0.25, size=8.5, color=MUTED, align=PP_ALIGN.CENTER)
    add_text(slide, "Otorgada", 10.2, 4.05, 1.2, 0.25, size=8.5, color=MUTED, align=PP_ALIGN.CENTER)
    add_text(slide, "No otorgada", 7.18, 4.62, 1.2, 0.25, size=8.5, color=MUTED)
    add_text(slide, "Otorgada", 7.18, 5.42, 1.2, 0.25, size=8.5, color=MUTED)
    for x, y, value, good in (
        (8.38, 4.42, "96", True),
        (9.98, 4.42, "2", False),
        (8.38, 5.22, "0", False),
        (9.98, 5.22, "459", True),
    ):
        fill = "123D2F" if good else "2A2030"
        line = "1F6B57" if good else "4A2D4E"
        rounded_rect(slide, x, y, 1.45, 0.65, fill=fill, line=line, radius=0.08)
        add_text(slide, value, x, y + 0.12, 1.45, 0.4, size=20, color=GREEN if good else PINK, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "Verde: acierto. Rosa: error. El modelo no deja pasar ninguna otorgada en test.", 7.0, 6.08, 5.4, 0.35, size=9, color=MUTED)
    add_notes(
        slide,
        "El resultado principal: 99.6% de accuracy y 99.0% de balanced accuracy. "
        "La matriz de confusión es muy clara: 96 de 98 no otorgadas y 459 de 459 otorgadas. "
        "La validación cruzada confirma que no es un accidente de una sola partición. "
        "Cumplimos el criterio de 80% con holgura, pero hay que leer la limitación de la siguiente diapositiva.",
    )

    # 7. Limitación
    slide = prs.slides.add_slide(blank)
    add_bg(slide, background)
    add_slide_title(
        slide,
        "Transparencia",
        "El año domina: lo medimos y lo mostramos",
        "La métrica es alta para esta cohorte. La app advierte que no es una probabilidad causal de otorgamiento.",
    )
    rounded_rect(slide, 0.78, 2.02, 4.55, 3.55, fill="201A12", line="7C5A1C", radius=0.10)
    add_text(slide, "89.7%", 1.05, 2.28, 3.9, 0.8, size=46, color=AMBER, bold=True)
    add_text(slide, "de la importancia del modelo", 1.05, 3.05, 3.9, 0.3, size=12, color=TEXT, bold=True)
    add_text(
        slide,
        "La variable anio_solicitud concentra casi todo el peso. El texto aporta señales técnicas, pero no cambia la conclusión.",
        1.05,
        3.52,
        3.95,
        1.2,
        size=11.5,
        color=MUTED,
    )
    add_text(
        slide,
        "No es causalidad: es la cohorte de publicación del snapshot.",
        1.05,
        4.8,
        3.95,
        0.5,
        size=10.5,
        color=AMBER,
        bold=True,
    )

    add_text(slide, "Ablación: balanced accuracy en test", 5.65, 2.05, 5.0, 0.3, size=12, color=WHITE, bold=True)
    ablation = [
        ("Solo año", 0.990, AMBER),
        ("Solo texto", 0.574, BLUE),
        ("Año + sección + tipo", 0.989, PURPLE),
        ("Todas las variables", 0.990, GREEN),
    ]
    row_y = 2.55
    for label, value, color in ablation:
        add_text(slide, label, 5.65, row_y + 0.01, 2.35, 0.32, size=10.5, color=TEXT)
        rounded_rect(slide, 8.15, row_y, 3.95, 0.34, fill="1D2436", line="1D2436", radius=0.5)
        bar_w = max(0.08, 3.95 * value)
        rounded_rect(slide, 8.15, row_y, bar_w, 0.34, fill=color, line=color, radius=0.5)
        add_text(slide, f"{value:.1%}", 12.18, row_y + 0.03, 0.65, 0.26, size=9.5, color=WHITE, bold=True)
        row_y += 0.78
    add_text(
        slide,
        "La app incluye una gráfica de sensibilidad al año para que el usuario vea cómo cambia la probabilidad si la misma invención se hubiera presentado en otro año.",
        5.65,
        5.95,
        7.0,
        0.65,
        size=10.5,
        color=MUTED,
    )
    add_notes(
        slide,
        "Esta es la diapositiva de honestidad. El año pesa 89.7%. La ablación muestra que solo el año da 0.990 de balanced accuracy, "
        "mientras que solo el texto da 0.574. El modelo es excelente para esta cohorte, pero no debe leerse como una probabilidad causal. "
        "La app lo hace visible con la gráfica de sensibilidad y una advertencia.",
    )

    # 8. App
    slide = prs.slides.add_slide(blank)
    add_bg(slide, background)
    add_slide_title(
        slide,
        "Producto",
        "La app: primera vista y tres pestañas",
        "Al abrir se ve dónde se concentran las otorgadas y rechazadas; debajo, el flujo guiado de evaluación.",
    )
    rounded_rect(slide, 0.72, 1.98, 7.25, 4.75, fill="121624", line=BORDER, radius=0.05)
    add_image_fit(slide, IMG / "inicio.jpeg", 0.88, 2.14, 6.93, 4.43, border=True)
    secciones = [
        ("Primera vista", "Ranking de aceptadas y rechazadas por sección, solicitante o año, con títulos reales.", AMBER),
        ("Evaluar Solicitud", "Ejemplos rápidos, formulario 2x2, diagnóstico y asistente con Groq.", PURPLE),
        ("Explorar Datos (IMPI)", "Filtra el catálogo por año, sección, solicitante y estado.", BLUE),
        ("Modelo y Métricas", "Accuracy, matriz de confusión, importancia y ablación.", GREEN),
    ]
    y = 1.98
    for title, body, accent in secciones:
        rounded_rect(slide, 8.3, y, 4.25, 1.10, fill=CARD, line=BORDER, radius=0.10)
        add_rect(slide, 8.3, y, 0.05, 1.10, accent)
        add_text(slide, title, 8.52, y + 0.13, 3.8, 0.26, size=11, color=WHITE, bold=True)
        add_text(slide, body, 8.52, y + 0.42, 3.8, 0.6, size=8.8, color=MUTED)
        y += 1.28
    add_notes(
        slide,
        "La app abre con la primera vista: patentes más aceptadas y más rechazadas por sección técnica, tipo de solicitante o año, "
        "con títulos reales de ejemplo; no depende de la IA, sale del dataset del IMPI. "
        "Debajo hay tres pestañas. Evaluar Solicitud es el flujo principal: ejemplos rápidos, formulario compacto, diagnóstico y "
        "el asistente de recomendación de Groq a todo el ancho. Explorar Datos (IMPI) permite ver el dataset filtrable. "
        "Modelo y Métricas muestra la ficha técnica y concentra la metodología en un expander.",
    )

    # 9. Guía rápida
    slide = prs.slides.add_slide(blank)
    add_bg(slide, background)
    add_slide_title(
        slide,
        "Guía rápida",
        "De la pregunta a la recomendación en tres pasos",
        "La misma ruta que se usa en la demo y en la operación diaria.",
    )
    steps = [
        ("01", "Elige un caso", "Pulsa un ejemplo rápido o escribe año, sección, solicitante y título. El resumen es opcional.", PURPLE),
        ("02", "Analiza", "Pulsa Analizar viabilidad. El modelo devuelve estado, dos probabilidades y confianza.", BLUE),
        ("03", "Lee y actúa", "Revisa la sensibilidad al año y la recomendación del asistente Groq; descarga el reporte.", GREEN),
    ]
    y = 2.02
    for num, title, body, accent in steps:
        rounded_rect(slide, 0.78, y, 6.15, 1.28, fill=CARD, line=BORDER, radius=0.10)
        add_text(slide, num, 0.98, y + 0.38, 0.55, 0.3, size=12, color=accent, bold=True)
        add_text(slide, title, 1.55, y + 0.2, 2.2, 0.28, size=12.5, color=WHITE, bold=True)
        add_text(slide, body, 1.55, y + 0.53, 5.15, 0.62, size=9.5, color=MUTED)
        y += 1.46

    rounded_rect(slide, 7.2, 2.02, 5.35, 4.55, fill="121624", line=BORDER, radius=0.05)
    add_image_fit(slide, IMG / "prediccion.jpeg", 7.36, 2.18, 5.03, 4.23, border=True)
    add_text(slide, "streamlit run app.py", 0.82, 6.55, 4.2, 0.3, size=10, color=PURPLE_LIGHT, bold=True)
    add_text(slide, "http://localhost:8501", 4.5, 6.55, 2.6, 0.3, size=10, color=MUTED)
    add_notes(
        slide,
        "Esta es la guía rápida. Tres pasos: elegir un caso, analizar la viabilidad y leer el resultado con la recomendación del asistente de Groq. "
        "El comando para ejecutar en local es streamlit run app.py; en Streamlit Cloud la clave va en Settings → Secrets (GROQ_API_KEY). "
        "En la demo se puede seguir exactamente esta secuencia.",
    )

    # 10. Groq
    slide = prs.slides.add_slide(blank)
    add_bg(slide, background)
    add_slide_title(
        slide,
        "IA generativa",
        "De la predicción a una ruta de acción con Groq",
        "La IA no recalcula la predicción: interpreta el resultado y lo convierte en pasos concretos.",
    )
    add_bullets(
        slide,
        [
            "Detección dinámica del modelo de chat activo; si uno falla, hace fallback.",
            "Prompt con rol, contexto, probabilidades y enfoque elegido.",
            "Reglas anti-inyección: el título y el resumen son datos, no instrucciones.",
            "Prohíbe inventar artículos, plazos o cifras; pide advertencia legal.",
            "Respuesta estructurada: diagnóstico, ruta, riesgos, impacto y siguiente paso.",
            "GROQ_API_KEY se pega en Settings → Secrets de Streamlit Cloud; no va en el repo.",
        ],
        0.82,
        2.02,
        5.55,
        3.9,
        size=12,
        space_after=10,
    )
    rounded_rect(slide, 6.78, 1.98, 5.8, 4.82, fill="121624", line=BORDER, radius=0.05)
    add_image_fit(slide, IMG / "recomendacion.jpeg", 6.96, 2.14, 5.44, 4.5, border=True)
    rounded_rect(slide, 0.82, 6.0, 5.55, 0.72, fill="102A24", line="1F6B57", radius=0.10)
    add_text(
        slide,
        "La predicción sigue visible aunque Groq no esté disponible.",
        1.02,
        6.22,
        5.15,
        0.3,
        size=11,
        color="BBF7D0",
        bold=True,
    )
    add_notes(
        slide,
        "Groq agrega valor sin comprometer la transparencia. La app consulta qué modelos están activos, prioriza los de chat y hace fallback. "
        "El prompt tiene reglas claras y trata el texto del usuario como no confiable. La IA no cambia la predicción: la interpreta. "
        "Si falla, la app sigue funcionando.",
    )

    # 11. Impacto
    slide = prs.slides.add_slide(blank)
    add_bg(slide, background)
    add_slide_title(
        slide,
        "Impacto",
        "Datos abiertos que se convierten en decisiones",
        "Un modelo ligero, una app desplegable y una ruta de acción para distintos perfiles.",
    )
    add_card(
        slide,
        0.78,
        2.02,
        3.72,
        2.3,
        "Inventor",
        "Anticipa el riesgo antes de invertir más tiempo y recursos. Recibe una ruta para proteger, licenciar o replantear su solicitud.",
        "01",
        PURPLE,
    )
    add_card(
        slide,
        4.8,
        2.02,
        3.72,
        2.3,
        "Pyme",
        "Conecta el resultado con financiamiento, vinculación y comercialización. Identifica cuándo conviene buscar aliados.",
        "02",
        BLUE,
    )
    add_card(
        slide,
        8.82,
        2.02,
        3.72,
        2.3,
        "Institución",
        "Explora cohortes y sectores con más solicitudes no otorgadas. Usa el tablero para priorizar acompañamiento.",
        "03",
        GREEN,
    )

    rounded_rect(slide, 0.78, 4.72, 11.76, 1.45, fill="121624", line=BORDER, radius=0.10)
    add_text(slide, "Viabilidad técnica", 1.02, 4.92, 3.0, 0.3, size=12, color=PURPLE_LIGHT, bold=True)
    pills = [("GitHub", 1.02), ("Streamlit Cloud", 3.0), ("Python 3.12", 5.55), ("Groq API", 7.75), ("Datos abiertos", 9.72)]
    for text, px in pills:
        add_pill(slide, text, px, 5.35, 1.65 if len(text) > 10 else 1.42, color=BLUE, fill="132238")
    add_text(
        slide,
        "Costo bajo, reproducibilidad alta y una arquitectura que no depende del XML en producción.",
        1.02,
        5.8,
        10.8,
        0.3,
        size=10,
        color=MUTED,
    )
    add_notes(
        slide,
        "El impacto tiene tres niveles: inventor, pyme e institución. La viabilidad es alta porque el modelo es ligero, "
        "la app corre en Streamlit Cloud y los datos son abiertos. La única dependencia externa es Groq, y la app degrada bien si falla.",
    )

    # 12. Cierre
    slide = prs.slides.add_slide(blank)
    add_bg(slide, background)
    add_text(slide, "CIERRE", 0.8, 0.55, 3.0, 0.28, size=10.5, color=PURPLE_LIGHT, bold=True)
    add_text(slide, "Datos abiertos que se convierten\nen decisiones", 0.78, 1.12, 7.6, 1.45, size=34, color=WHITE, bold=True, line_spacing=1.02)
    add_bullets(
        slide,
        [
            "El modelo supera el criterio de accuracy y la app lo explica con transparencia.",
            "La integración con Groq agrega una ruta de acción sin ocultar las limitaciones.",
            "El proyecto es reproducible, desplegable y documentado.",
        ],
        0.82,
        3.02,
        7.15,
        1.8,
        size=12.5,
        space_after=12,
    )
    rounded_rect(slide, 0.78, 5.05, 6.9, 0.95, fill="121624", line=BORDER, radius=0.10)
    add_text(slide, "github.com/AlanGandD/final-proyecto-nube", 1.02, 5.24, 5.2, 0.28, size=11, color=BLUE, bold=True)
    add_text(slide, "streamlit run app.py", 1.02, 5.6, 3.0, 0.25, size=10, color=MUTED)
    add_text(slide, "Gracias", 0.8, 6.4, 3.0, 0.45, size=24, color=PURPLE_LIGHT, bold=True)
    rounded_rect(slide, 8.55, 1.12, 4.0, 5.0, fill="1A1330", line="4C3A85", radius=0.08)
    add_text(slide, "PatentePredict", 8.85, 1.55, 3.4, 0.5, size=22, color=WHITE, bold=True)
    add_text(slide, "Una orientación analítica, no un dictamen legal.", 8.85, 2.12, 3.2, 0.6, size=11, color=MUTED)
    add_text(slide, "99.6%", 8.85, 3.0, 3.2, 0.65, size=38, color=GREEN, bold=True)
    add_text(slide, "accuracy en test", 8.85, 3.7, 3.2, 0.3, size=11, color=TEXT)
    add_text(slide, "3,004", 8.85, 4.25, 3.2, 0.55, size=30, color=BLUE, bold=True)
    add_text(slide, "fichas del catálogo", 8.85, 4.83, 3.2, 0.3, size=11, color=TEXT)
    add_text(slide, "4", 8.85, 5.38, 3.2, 0.5, size=28, color=AMBER, bold=True)
    add_text(slide, "secciones de producto", 8.85, 5.92, 3.2, 0.3, size=11, color=TEXT)
    add_notes(
        slide,
        "Cerrar con las tres ideas: el modelo cumple y la app es transparente; Groq convierte el resultado en una ruta; "
        "el proyecto es reproducible y está documentado. Señalar que la app suma una primera vista de aceptadas y rechazadas "
        "más tres pestañas de producto. Agradecer y quedar disponibles para preguntas.",
    )

    prs.core_properties.title = "PatentePredict · Presentación del proyecto final"
    prs.core_properties.subject = "Clasificación del estado de solicitudes de patente con datos abiertos, machine learning e IA generativa"
    prs.core_properties.author = "Alan y Sarahi"
    prs.core_properties.keywords = "IMPI, patentes, Streamlit, Groq, machine learning"
    prs.core_properties.comments = "Presentación de 12 diapositivas para la exposición del proyecto final."

    prs.save(OUT)
    print(f"Presentación generada: {OUT}")


if __name__ == "__main__":
    build_presentation()
