#!/usr/bin/env python3
"""Pruebas del pipeline de datos, artefactos y dataset de la app."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.extraction import (  # noqa: E402
    anio_from_solicitud,
    clean_text,
    sector_from_ipc,
    tipo_solicitante,
)

MODEL_PATH = ROOT / "models" / "model.pkl"
ENCODER_PATH = ROOT / "models" / "label_encoder.pkl"
METRICS_PATH = ROOT / "models" / "metrics.json"
EDA_PATH = ROOT / "data" / "eda_patentes.csv"


def test_clean_text_normaliza_html_y_espacios() -> None:
    # `clean_text` conserva mayúsculas; el modelo aplica `.lower()` al construir
    # la columna `texto` (título + resumen).
    assert clean_text("<p>HOLA</p>   mundo &amp; <b>todo</b>") == "HOLA mundo & todo"
    assert clean_text(None) == ""
    assert clean_text("  ") == ""


def test_sector_from_ipc() -> None:
    assert sector_from_ipc("A61K") == "Salud"
    assert sector_from_ipc("A23L") == "Alimentos/agro"
    assert sector_from_ipc("C08F") == "Química/materiales"
    assert sector_from_ipc("H04L") == "Ingeniería/física/electricidad"
    assert sector_from_ipc("") == ""


def test_anio_from_solicitud() -> None:
    assert anio_from_solicitud("MX/a/2014/007341") == 2014
    assert anio_from_solicitud("MX/a/2020/000001") == 2020
    assert anio_from_solicitud("sin-formato") is None


def test_tipo_solicitante() -> None:
    assert tipo_solicitante("UNIVERSIDAD NACIONAL AUTÓNOMA DE MÉXICO") == "institucion"
    assert tipo_solicitante("ACME INDUSTRIES S.A. de C.V.") == "empresa"
    assert tipo_solicitante("JUAN PÉREZ LÓPEZ") == "persona"
    assert tipo_solicitante("") == "desconocido"


@pytest.fixture(scope="module")
def artefactos():
    assert MODEL_PATH.exists(), "Falta models/model.pkl"
    assert ENCODER_PATH.exists(), "Falta models/label_encoder.pkl"
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    return model, encoder


def test_clases_del_encoder(artefactos) -> None:
    _, encoder = artefactos
    assert list(encoder.classes_) == ["No otorgada", "Otorgada-caduca"]


def test_prediccion_y_probabilidades(artefactos) -> None:
    model, encoder = artefactos
    entrada = pd.DataFrame(
        [
            {
                "anio_solicitud": 2019,
                "sector": "Ingeniería/física/electricidad",
                "tipo_solicitante": "empresa",
                "texto": "sistema de control automático para procesos industriales",
            }
        ]
    )
    prediccion = model.predict(entrada)
    probabilidades = model.predict_proba(entrada)

    assert prediccion.shape == (1,)
    assert probabilidades.shape == (1, 2)
    assert abs(float(probabilidades.sum()) - 1.0) < 1e-9
    assert str(encoder.inverse_transform(prediccion)[0]) in {"No otorgada", "Otorgada-caduca"}


def test_metricas_cumplen_criterio() -> None:
    assert METRICS_PATH.exists(), "Falta models/metrics.json"
    with open(METRICS_PATH, encoding="utf-8") as handle:
        metricas = json.load(handle)
    assert metricas["best_model"] in {"gradient_boosting", "random_forest"}
    assert metricas["models"][metricas["best_model"]]["accuracy"] >= 0.80


def test_eda_tiene_esquema_esperado() -> None:
    assert EDA_PATH.exists(), "Falta data/eda_patentes.csv"
    df = pd.read_csv(EDA_PATH)
    esperadas = {
        "anio_solicitud",
        "sector",
        "tipo_solicitante",
        "estado",
        "seccion",
        "ipc",
        "titulo",
    }
    assert esperadas.issubset(df.columns)
    assert len(df) == 3004
    assert set(df["estado"].unique()) == {"Otorgada-caduca", "No otorgada"}
    assert df["anio_solicitud"].between(1980, 2030).all()
