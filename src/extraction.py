#!/usr/bin/env python3
"""Descarga, limpia y exporta los datos abiertos del IMPI.

Fuentes:
  - PatentesLibres.xml  -> patentes de dominio público / solicitudes de uso libre
  - SignosDistintivos.xml -> solicitudes de marcas (signos distintivos)

Salidas:
  - data/processed/patentes_limpias.csv
  - data/processed/marcas_limpias.csv
  - data/processed/resumen.json

Uso:
  python src/extraction.py
  python src/extraction.py --force-download
  python src/extraction.py --skip-marks
"""
from __future__ import annotations

import argparse
import html
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

SOURCES = {
    "patentes": (
        "https://datosabiertos.impi.gob.mx/Descargas/PatentesLibres.xml",
        "PatentesLibres.xml",
    ),
    "marcas": (
        "https://datosabiertos.impi.gob.mx/Descargas/SignosDistintivos.xml",
        "SignosDistintivos.xml",
    ),
}

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
IPC_RE = re.compile(r"\b([A-H]\d{2}[A-Z]?)\b")
YEAR_RE = re.compile(r"/(\d{4})/")


def clean_text(value: str | None) -> str:
    """Quita HTML, entidades y espacios repetidos."""
    if not value:
        return ""
    text = html.unescape(str(value))
    text = TAG_RE.sub(" ", text)
    text = WS_RE.sub(" ", text)
    return text.strip()


def extract_ipc(value: str | None) -> str:
    """Extrae el primer código IPC (p. ej. A61K) de una cadena con HTML."""
    text = clean_text(value).upper()
    match = IPC_RE.search(text)
    return match.group(1) if match else ""


def sector_from_ipc(ipc: str) -> str:
    """Mapea la subclase IPC a una de las cuatro áreas tecnológicas."""
    if not ipc:
        return ""
    if ipc.startswith("A61"):
        return "Salud"
    if ipc[0] == "A":
        return "Alimentos/agro"
    if ipc[0] == "C":
        return "Química/materiales"
    return "Ingeniería/física/electricidad"


def anio_from_solicitud(numero: str) -> int | None:
    """Extrae el año embebido en el número de solicitud (p. ej. MX/a/2014/…)."""
    match = YEAR_RE.search(numero or "")
    return int(match.group(1)) if match else None


def tipo_solicitante(solicitante: str) -> str:
    """Clasifica al solicitante en 'institucion', 'empresa' o 'persona'.

    Heurística de palabras clave sobre el nombre del solicitante. El orden importa:
    se revisa institución antes que empresa para no confundir, p. ej.,
    "INSTITUTO NACIONAL … S.A. de C.V.".
    """
    if not solicitante:
        return "desconocido"

    s = solicitante.upper()

    instituciones = (
        "UNIVERSIDAD", "UNIVERSITY", "COLLEGE", "INSTITUTO", "INSTITUTE",
        "CENTRO DE INVESTIGACION", "REGENTS", "TECNOLOGICO", "TECNOLÓGICO",
        "POLITECNICO", "POLITÉCNICO", "ESCUELA", "COLEGIO", "CINVESTAV",
        "CIATEQ", "ACADEMY", "FACULTAD", "CONACYT",
    )
    if any(token in s for token in instituciones):
        return "institucion"

    empresas = (
        "S.A.", "S. A.", "S.A DE", "S. DE R.L.", "S DE R.L.", "SAPI",
        "S.R.L.", "S. R.L.", "S.P.A.", "B.V.", "N.V.", "A/S", "GMBH",
        " KG", "COMPANY", "CORPORATION", "CORPORATED", "CORP", "HOLDINGS",
        "LIMITED", " LTD", " LLC", " INC", "INDUSTRIES", "INTERNATIONAL",
        "TECHNOLOGIES", "SYSTEMS", "LABORATORIOS", "PHARMA", "CO.,",
        " & CO", "GROUP",
    )
    if any(token in s for token in empresas):
        return "empresa"

    return "persona"


def estado_from_seccion(seccion: str) -> str:
    """Mapea la sección del XML a un estado binario de la solicitud.

    El campo `seccion` de PatentesLibres.xml agrupa el desenlace:
      - "Solicitudes de uso libre: … negada su concesión" → la solicitud NO se otorgó.
      - el resto son patentes/registros caducos por falta de pago o término → sí se otorgó.
    """
    if "negada su concesión" in seccion:
        return "No otorgada"
    return "Otorgada-caduca"


def download(url: str, dest: Path) -> None:
    """Descarga un archivo si no existe (o si está vacío)."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.name} ya existe ({dest.stat().st_size:,} bytes)")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[down] {url}")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=180) as response:
        with open(dest, "wb") as handle:
            while chunk := response.read(1024 * 1024):
                handle.write(chunk)
    print(f"[ok]   {dest.name} ({dest.stat().st_size:,} bytes)")


def parse_patents(path: Path) -> pd.DataFrame:
    """Parsea el XML de patentes y devuelve un DataFrame limpio."""
    tree = ET.parse(path)
    root = tree.getroot()
    rows: list[dict[str, str]] = []

    for seccion in root.findall("seccion"):
        seccion_nombre = clean_text(seccion.get("nombre", ""))
        for ficha in seccion.findall("ficha"):
            fields: dict[str, str] = {}
            for campo in ficha.findall("campo"):
                clave = clean_text(campo.findtext("clave"))
                valor = campo.findtext("valor") or ""
                if clave:
                    fields[clave] = valor

            titulo = clean_text(fields.get("Título", ""))
            if not titulo:
                continue

            resumen = clean_text(fields.get("Resumen", ""))
            ipc = extract_ipc(fields.get("Clasificación CIP", ""))
            numero_solicitud = clean_text(fields.get("Número de solicitud", ""))
            solicitante = clean_text(fields.get("Solicitante(s)", ""))
            titular = clean_text(fields.get("Titular", ""))
            # Las secciones "caducas" traen "Titular" (no "Solicitante(s)") y
            # viceversa; se unifica para que el tipo de interesado no dependa
            # de la sección (evita fuga de datos con el estado).
            interesado = solicitante or titular
            rows.append(
                {
                    "seccion": seccion_nombre,
                    "numero_solicitud": numero_solicitud,
                    "anio_solicitud": anio_from_solicitud(numero_solicitud),
                    "titulo": titulo,
                    "resumen": resumen,
                    "texto": f"{titulo} {resumen}".strip().lower(),
                    "ipc": ipc,
                    "sector": sector_from_ipc(ipc),
                    "tipo_solicitante": tipo_solicitante(interesado),
                    "estado": estado_from_seccion(seccion_nombre),
                    "solicitante": solicitante,
                    "titular": titular,
                    "interesado": interesado,
                }
            )

    return pd.DataFrame(rows)


def parse_marks(path: Path) -> pd.DataFrame:
    """Parsea el XML de signos distintivos con iterparse (archivo grande)."""
    rows: list[dict[str, str]] = []
    for _, elem in ET.iterparse(path, events=("end",)):
        if elem.tag != "expediente":
            continue

        denominacion = clean_text(elem.findtext("denominacion"))
        if not denominacion:
            elem.clear()
            continue

        rows.append(
            {
                "expediente": clean_text(elem.findtext("expediente")),
                "denominacion": denominacion,
                "tipo_marca": clean_text(elem.findtext("tipoMarcaDesc")),
                "tipo_solicitud": clean_text(elem.findtext("tipoSolicitudDesc")),
                "fecha_presentacion": clean_text(elem.findtext("fechaPresentacion")),
                "nombre_interesado": clean_text(elem.findtext("nombreInteresado")),
            }
        )
        elem.clear()

    return pd.DataFrame(rows)


def build_summary(patentes: pd.DataFrame, marcas: pd.DataFrame | None) -> dict:
    """Resumen numérico para documentación y exposición."""
    con_ipc = patentes[patentes["ipc"].ne("")]
    resumen = {
        "patentes_total": int(len(patentes)),
        "patentes_con_ipc": int(len(con_ipc)),
        "patentes_sin_ipc": int(len(patentes) - len(con_ipc)),
        "patentes_por_sector": {
            key: int(value)
            for key, value in con_ipc["sector"].value_counts().items()
        },
        "patentes_por_seccion": {
            key: int(value) for key, value in patentes["seccion"].value_counts().items()
        },
        "patentes_por_estado": {
            key: int(value) for key, value in patentes["estado"].value_counts().items()
        },
        "patentes_por_tipo_solicitante": {
            key: int(value)
            for key, value in patentes["tipo_solicitante"].value_counts().items()
        },
    }
    if marcas is not None:
        resumen["marcas_total"] = int(len(marcas))
        resumen["marcas_por_tipo"] = {
            key: int(value) for key, value in marcas["tipo_marca"].value_counts().items()
        }
        resumen["marcas_por_solicitud"] = {
            key: int(value)
            for key, value in marcas["tipo_solicitud"].value_counts().items()
        }
    return resumen


def main() -> None:
    parser = argparse.ArgumentParser(description="Limpieza de datos abiertos del IMPI")
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Vuelve a descargar los XML aunque ya existan.",
    )
    parser.add_argument(
        "--skip-marks",
        action="store_true",
        help="Omite el XML de signos distintivos (más rápido).",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for key, (url, filename) in SOURCES.items():
        if key == "marcas" and args.skip_marks:
            continue
        dest = RAW_DIR / filename
        if args.force_download and dest.exists():
            dest.unlink()
        download(url, dest)

    print("\n[parse] patentes ...")
    patentes_path = RAW_DIR / SOURCES["patentes"][1]
    patentes = parse_patents(patentes_path)
    patentes.to_csv(PROCESSED_DIR / "patentes_limpias.csv", index=False)
    print(f"[ok]    patentes_limpias.csv: {len(patentes):,} filas")

    marcas: pd.DataFrame | None = None
    if not args.skip_marks:
        print("[parse] marcas ...")
        marcas_path = RAW_DIR / SOURCES["marcas"][1]
        marcas = parse_marks(marcas_path)
        marcas.to_csv(PROCESSED_DIR / "marcas_limpias.csv", index=False)
        print(f"[ok]    marcas_limpias.csv: {len(marcas):,} filas")

    resumen = build_summary(patentes, marcas)
    with open(PROCESSED_DIR / "resumen.json", "w", encoding="utf-8") as handle:
        json.dump(resumen, handle, ensure_ascii=False, indent=2)
    print(f"[ok]    resumen.json")
    print(json.dumps(resumen, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
