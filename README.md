# Proyecto Final — Cómputo en la Nube

## Soluciones Predictivas con Datos Abiertos (datos.gob.mx) + IA

Pipeline de **ingeniería de datos y machine learning** sobre datos abiertos del IMPI:
limpieza de patentes y marcas, construcción de un clasificador del **estado de una
solicitud de patente** (No otorgada / Otorgada-caduca) y exportación del modelo para la
aplicación web del equipo.

### Equipo

| Integrante | Responsabilidad |
|---|---|
| **Alan** | Extracción y limpieza de datos, entrenamiento y exportación del modelo, repositorio |
| **Sarahi** | Aplicación Streamlit, integración con Groq API, despliegue en Streamlit Cloud |

> Este repositorio cubre la parte de Alan. La app de Sarahi consume el modelo exportado
> en `models/model.pkl`.

### Estructura

```
final-proyecto-nube/
├── data/
│   ├── raw/                 # XML crudos (no versionados, ~88 MB)
│   └── processed/           # CSV limpios y resumen.json (no versionados)
├── docs/
│   └── presentacion.md      # Guion de la exposición (minutos 1 y 2)
├── models/
│   ├── model.pkl            # Pipeline ColumnTransformer + GradientBoosting
│   ├── label_encoder.pkl    # LabelEncoder de `estado`
│   ├── onehot_encoder.pkl   # OneHotEncoder de sector y tipo_solicitante
│   ├── tfidf_vectorizer.pkl # Vectorizador TF-IDF del texto
│   └── metrics.json         # Métricas, reporte y validación cruzada
├── src/
│   ├── extraction.py        # Descarga, limpieza y exportación
│   └── modeling.py          # Entrenamiento, evaluación y exportación
├── requirements.txt         # Dependencias del núcleo (Alan)
├── requirements-app.txt     # Dependencias de la app (Sarahi)
└── README.md
```

### Inicio rápido

```bash
git clone git@github.com:AlanGandD/final-proyecto-nube.git
cd final-proyecto-nube

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1) Descargar y limpiar los XML del IMPI
python src/extraction.py

# 2) Entrenar, evaluar y exportar el modelo
python src/modeling.py
```

### Datos

- **PatentesLibres.xml** — 7.4 MB, 3,008 fichas; 2,781 con código IPC.
- **SignosDistintivos.xml** — 81 MB, 17,025 solicitudes de marcas.
- Fuente: [datosabiertos.impi.gob.mx](https://datosabiertos.impi.gob.mx/).
- El portal histórico de `datos.gob.mx` bloquea el acceso directo (HTTP 403); el portal
  del IMPI permite la descarga.

### Variables

- **y**: `estado` — binario, consolidado del campo `seccion`:
  - `No otorgada` ← "Solicitudes de uso libre (abandonadas, desistidas, desechadas,
    retiradas o negada su concesión)" (487).
  - `Otorgada-caduca` ← patentes otorgadas que caducaron por falta de pago o término de
    vigencia (2,294).
- **X** — 4 columnas:
  - `anio_solicitud` (numérica): año extraído del "Número de solicitud".
  - `sector` (categórica): sección técnica desde la subclase IPC
    (`A61` → Salud; otras `A` → Alimentos/agro; `C` → Química/materiales;
    `B/D/E/F/G/H` → Ingeniería/física/electricidad).
  - `tipo_solicitante` (categórica): persona / empresa / institución, derivado del
    interesado unificado (`Solicitante(s)` o `Titular`).
  - `texto` (texto libre): título + resumen normalizado.

### Resultados

Entrenamiento con 2,224 muestras y prueba con 557 (80/20 estratificado, `random_state=42`).

| Modelo | Accuracy (test) | Balanced accuracy (test) |
|---|---|---|
| Random Forest + TF-IDF | 0.864 | 0.616 |
| **Gradient Boosting + TF-IDF** | **0.996** | **0.990** |

- **Modelo final**: `GradientBoostingClassifier` (200 árboles, `learning_rate=0.1`) sobre
  un `ColumnTransformer` (StandardScaler + OneHotEncoder + TF-IDF word 1–2 gramas), con
  pesos por clase para compensar el desbalance 84/16.
- **Validación cruzada 5-fold**: accuracy **0.992 ± 0.002**, balanced accuracy
  **0.980 ± 0.011**.
- **`predict_proba`** verificado: devuelve `(1, 2)` con probabilidades que suman 1.0.
- **Cumple** el criterio de `accuracy_score >= 0.80`.

### Uso del modelo

El pipeline recibe un **DataFrame con las 4 columnas** `anio_solicitud`, `sector`,
`tipo_solicitante` y `texto`:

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

### Limitaciones

- **El año domina la predicción.** Una ablaación muestra que `anio_solicitud` solo ya da
  balanced accuracy ≈ 0.99, mientras que `texto` solo ≈ 0.57. En este snapshot del IMPI
  las solicitudes "no otorgadas" publicadas caen en 2017–2020 y las "caducas" en
  2005–2016, así que el modelo captura la cohorte de publicación más que un criterio
  técnico generalizable. Es una limitación del dato, no del modelo, y se reporta
  explícitamente.
- La clase 3-vías (otorgada / abandonada / negada) no es separable: "abandonada" y
  "negada" llegan agrupadas en una sola sección del XML.
- Solo se entrenan patentes con código IPC; 223 fichas no lo tienen.
- El dataset de marcas no incluye la clase de Niza en texto, por lo que no se usa como
  etiqueta en el modelo principal.

### Repositorio

https://github.com/AlanGandD/final-proyecto-nube
