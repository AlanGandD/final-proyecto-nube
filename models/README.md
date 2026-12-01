# Modelo

Artefactos generados por `python src/modeling.py`:

| Archivo | Descripción |
|---|---|
| `model.pkl` | Pipeline completo: `ColumnTransformer` + `GradientBoostingClassifier` |
| `label_encoder.pkl` | `LabelEncoder` que mapea `estado` a enteros |
| `onehot_encoder.pkl` | `OneHotEncoder` de `sector` y `tipo_solicitante` |
| `tfidf_vectorizer.pkl` | Vectorizador TF-IDF del texto (título + resumen) |
| `metrics.json` | Accuracy, balanced accuracy, reporte, matriz de confusión y CV |

> Estos artefactos NO se versionan en Git salvo `model.pkl`, `label_encoder.pkl`,
> `onehot_encoder.pkl`, `tfidf_vectorizer.pkl` y `metrics.json` (ver `.gitignore`).

## Uso rápido

El pipeline recibe un **DataFrame con 4 columnas**: `anio_solicitud` (numérica),
`sector` (categórica), `tipo_solicitante` (categórica) y `texto` (texto libre). El
`ColumnTransformer` ya está incluido en `model.pkl`, así que **no** hace falta
transformar manualmente.

```python
import joblib
import pandas as pd

model = joblib.load("models/model.pkl")
encoder = joblib.load("models/label_encoder.pkl")

nueva = pd.DataFrame([{
    "anio_solicitud": 2019,
    "sector": "Ingeniería/física/electricidad",
    "tipo_solicitante": "empresa",
    "texto": "sistema de control automático para procesos industriales",
}])

pred = model.predict(nueva)[0]
proba = model.predict_proba(nueva)[0]

print(encoder.inverse_transform([pred])[0])          # -> "No otorgada"
for clase, p in zip(encoder.classes_, proba):
    print(f"{clase}: {p:.3f}")
```

## Clases

`label_encoder.classes_` = `['No otorgada', 'Otorgada-caduca']`.

## Métricas del snapshot de entrenamiento

- 2,781 muestras (2,224 entrenamiento / 557 prueba).
- Gradient Boosting: accuracy 0.996, balanced accuracy 0.990.
- Validación cruzada 5-fold: accuracy 0.992 ± 0.002; balanced accuracy 0.980 ± 0.011.
- Cumple `accuracy_score >= 0.80`.

## Integración con la app

`app.py` carga `model.pkl`, `label_encoder.pkl` y `metrics.json` con
`st.cache_resource`. La app normaliza el texto con la misma lógica de
`src/extraction.py` (sin HTML, minúsculas, espacios colapsados) y construye un
`DataFrame` de una fila con los nombres exactos de columna. Muestra
`predict_proba()` como porcentaje por clase.

## Nota de versiones

El `.pkl` se generó con **scikit-learn 1.9.1**. Para evitar
`InconsistentVersionWarning` o errores de deserialización, usa las versiones exactas
de `requirements.txt` y Python 3.12 (`runtime.txt`).
