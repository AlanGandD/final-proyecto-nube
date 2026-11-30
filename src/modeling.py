#!/usr/bin/env python3
"""Entrena y exporta el clasificador del estado de una patente.

Objetivo:
  Predecir el desenlace de una solicitud de patente (No otorgada /
  Otorgada-caduca) para orientar a inventores.

Entrada:
  - data/processed/patentes_limpias.csv

Variables:
  - X: anio_solicitud (numérico), sector (categórico),
       tipo_solicitante (categórico) y texto (título + resumen).
  - y: estado (binario, derivado del campo `seccion` del IMPI).

Salidas:
  - models/model.pkl              (pipeline ColumnTransformer + mejor clasificador)
  - models/label_encoder.pkl      (LabelEncoder de `estado`)
  - models/onehot_encoder.pkl     (OneHotEncoder de las variables categóricas)
  - models/tfidf_vectorizer.pkl   (vectorizador TF-IDF del texto)
  - models/metrics.json           (accuracy, balanced accuracy, reporte, CV)

Uso:
  python src/modeling.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed" / "patentes_limpias.csv"
MODELS = ROOT / "models"
RANDOM_STATE = 42

FEATURE_COLUMNS = ["anio_solicitud", "sector", "tipo_solicitante", "texto"]
TARGET_COLUMN = "estado"

TFIDF_KWARGS = dict(
    max_features=20_000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.9,
    sublinear_tf=True,
    strip_accents="unicode",
)


def build_preprocessor() -> ColumnTransformer:
    """Une numéricas, categóricas y texto en un solo transformador."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["anio_solicitud"]),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                ["sector", "tipo_solicitante"],
            ),
            ("txt", TfidfVectorizer(**TFIDF_KWARGS), "texto"),
        ]
    )


def build_random_forest() -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocessor()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=600,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_gradient_boosting() -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocessor()),
            (
                "clf",
                GradientBoostingClassifier(
                    n_estimators=200,
                    learning_rate=0.1,
                    max_depth=3,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    if not PROCESSED.exists():
        raise SystemExit(
            f"No existe {PROCESSED}. Ejecuta primero: python src/extraction.py"
        )

    df = pd.read_csv(PROCESSED)
    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
    df = df[df["texto"].astype(str).str.strip().ne("")]
    df = df[df[TARGET_COLUMN].astype(str).str.strip().ne("")]

    if df.empty:
        raise SystemExit("El dataset limpio está vacío.")

    X = df[FEATURE_COLUMNS].copy()
    X["texto"] = X["texto"].astype(str)
    y = df[TARGET_COLUMN].astype(str)
    return X, y


def main() -> None:
    X, y = load_dataset()

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_encoded,
    )

    # Pesos por clase para el GradientBoosting (no tiene `class_weight`).
    sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)

    candidates = {
        "random_forest": build_random_forest(),
        "gradient_boosting": build_gradient_boosting(),
    }

    metrics: dict[str, object] = {
        "n_samples": int(len(X)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "classes": label_encoder.classes_.tolist(),
        "class_distribution": {
            str(key): int(value) for key, value in y.value_counts().items()
        },
        "models": {},
    }

    best_name = ""
    best_balanced_accuracy = -1.0
    best_model: Pipeline | None = None

    for name, model in candidates.items():
        print(f"[train] {name} ...")
        if name == "gradient_boosting":
            model.fit(X_train, y_train, clf__sample_weight=sample_weight)
        else:
            model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        accuracy = float(accuracy_score(y_test, predictions))
        balanced_accuracy = float(balanced_accuracy_score(y_test, predictions))
        print(f"        accuracy          = {accuracy:.4f}")
        print(f"        balanced accuracy = {balanced_accuracy:.4f}")

        metrics["models"][name] = {
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "classification_report": classification_report(
                y_test,
                predictions,
                target_names=label_encoder.classes_,
                output_dict=True,
                zero_division=0,
            ),
            "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        }

        if balanced_accuracy > best_balanced_accuracy:
            best_name = name
            best_balanced_accuracy = balanced_accuracy
            best_model = model

    if best_model is None:
        raise SystemExit("No se pudo entrenar ningún modelo.")

    print(f"\n[best] {best_name} (balanced accuracy = {best_balanced_accuracy:.4f})")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_fit_params = (
        {"clf__sample_weight": compute_sample_weight(class_weight="balanced", y=y_encoded)}
        if best_name == "gradient_boosting"
        else {}
    )
    cv_accuracy = cross_val_score(
        best_model,
        X,
        y_encoded,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        params=cv_fit_params,
    )
    cv_balanced = cross_val_score(
        best_model,
        X,
        y_encoded,
        cv=cv,
        scoring="balanced_accuracy",
        n_jobs=-1,
        params=cv_fit_params,
    )
    print(f"[cv]   accuracy          = {cv_accuracy.mean():.4f} ± {cv_accuracy.std():.4f}")
    print(
        f"[cv]   balanced accuracy = {cv_balanced.mean():.4f} ± {cv_balanced.std():.4f}"
    )

    metrics["best_model"] = best_name
    metrics["best_balanced_accuracy"] = best_balanced_accuracy
    metrics["cv_accuracy_mean"] = float(cv_accuracy.mean())
    metrics["cv_accuracy_std"] = float(cv_accuracy.std())
    metrics["cv_balanced_accuracy_mean"] = float(cv_balanced.mean())
    metrics["cv_balanced_accuracy_std"] = float(cv_balanced.std())
    metrics["cv_accuracy_scores"] = [float(score) for score in cv_accuracy]
    metrics["cv_balanced_accuracy_scores"] = [float(score) for score in cv_balanced]

    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS / "model.pkl")
    joblib.dump(label_encoder, MODELS / "label_encoder.pkl")

    preprocessor = best_model.named_steps["prep"]
    joblib.dump(preprocessor.named_transformers_["cat"], MODELS / "onehot_encoder.pkl")
    joblib.dump(preprocessor.named_transformers_["txt"], MODELS / "tfidf_vectorizer.pkl")

    with open(MODELS / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)

    print(f"[ok]   modelo guardado en {MODELS / 'model.pkl'}")
    print(f"[ok]   encoder guardado en {MODELS / 'label_encoder.pkl'}")
    print(f"[ok]   OneHotEncoder guardado en {MODELS / 'onehot_encoder.pkl'}")
    print(f"[ok]   TF-IDF guardado en {MODELS / 'tfidf_vectorizer.pkl'}")
    print(f"[ok]   métricas guardadas en {MODELS / 'metrics.json'}")


if __name__ == "__main__":
    main()
