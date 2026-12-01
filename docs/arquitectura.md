# Arquitectura del proyecto

## 1. Vista general

PatentePredict separa claramente **datos/ML** (parte de Alan) de **producto/IA**
(parte de Sarahi). La app consume artefactos versionados, así que no necesita el XML
de 7.4 MB en producción.

```mermaid
flowchart TB
    subgraph Fuente["Fuente oficial"]
        XML["PatentesLibres.xml<br/>IMPI · datos abiertos<br/>7.4 MB"]
    end

    subgraph Datos["Pipeline de datos (Alan)"]
        EXT["src/extraction.py"]
        RAW["data/raw/ (no versionado)"]
        PROC["data/processed/patentes_limpias.csv"]
        EDA["data/eda_patentes.csv<br/>extracto compacto versionado"]
    end

    subgraph Modelo["Pipeline de ML (Alan)"]
        MOD["src/modeling.py"]
        PKL["models/model.pkl<br/>Pipeline ColumnTransformer + GradientBoosting"]
        ENC["label_encoder.pkl<br/>onehot_encoder.pkl<br/>tfidf_vectorizer.pkl"]
        MET["metrics.json"]
    end

    subgraph App["Producto (Sarahi)"]
        ST["app.py · Streamlit"]
        UI["Formulario + tarjetas + gráficas<br/>explorador + ficha del modelo"]
        GROQ["Groq API<br/>detección dinámica del modelo activo"]
    end

    XML --> EXT
    EXT --> RAW
    EXT --> PROC
    PROC --> EDA
    PROC --> MOD
    MOD --> PKL
    MOD --> ENC
    MOD --> MET
    PKL --> ST
    ENC --> ST
    MET --> ST
    EDA --> ST
    ST --> UI
    UI --> GROQ
    GROQ --> UI
```

## 2. Componentes

### 2.1 Extracción (`src/extraction.py`)

- Descarga `PatentesLibres.xml` desde el portal del IMPI con `urllib` y un
  `User-Agent` de navegador.
- Parsea cada `<seccion>` y `<ficha>` con `xml.etree.ElementTree`.
- Limpia HTML, entidades y espacios; extrae el IPC, el año y el tipo de solicitante.
- Exporta `patentes_limpias.csv`, `marcas_limpias.csv` y `resumen.json`.
- Es idempotente: si el XML ya existe, no lo vuelve a descargar (salvo
  `--force-download`).

### 2.2 Modelado (`src/modeling.py`)

- Lee el CSV limpio y descarta filas sin las 4 variables o sin etiqueta.
- Construye un `ColumnTransformer`:
  - `StandardScaler` para `anio_solicitud`.
  - `OneHotEncoder(handle_unknown="ignore")` para `sector` y `tipo_solicitante`.
  - `TfidfVectorizer` (20,000 features, 1–2 gramos, `sublinear_tf`) para `texto`.
- Compara Random Forest y Gradient Boosting con split 80/20 estratificado.
- Elige el mejor por balanced accuracy, calcula validación cruzada 5-fold y guarda
  el pipeline completo, el `LabelEncoder`, el OneHotEncoder, el TF-IDF y las métricas.

### 2.3 Aplicación (`app.py`)

```mermaid
flowchart LR
    U["Usuario"] --> F["Formulario<br/>año · sección · tipo · título · resumen"]
    F --> C["limpiar_texto()<br/>misma normalización del entrenamiento"]
    C --> P["model.predict_proba()"]
    P --> R["Resultado<br/>clase + probabilidad + confianza"]
    R --> V["Gráfica Altair<br/>sensibilidad al año"]
    R --> G["Prompt con contexto"]
    G --> API["Groq API"]
    API --> A["Recomendación<br/>diagnóstico · ruta · riesgos · impacto"]
    R --> D["Reporte JSON descargable"]
```

- **Carga cacheada:** `st.cache_resource` para el pipeline y `st.cache_data` para
  métricas y dataset. El modelo se carga una vez por sesión.
- **Estado:** la predicción se guarda en `st.session_state`, de modo que no se pierde
  al cambiar de pestaña o generar la recomendación.
- **Detección de Groq:** `client.models.list()` → se excluyen modelos de audio, TTS,
  moderación y embeddings → se priorizan modelos de chat → *fallback* si uno falla.
- **Manejo de errores:** si falta la clave, la app sigue operando; si Groq falla, se
  muestra un aviso y la predicción se conserva.
- **Privacidad:** la clave vive en `st.secrets` o en `GROQ_API_KEY`; nunca en el
  repositorio.

### 2.4 Datos de producción

| Archivo | Tamaño | ¿Versionado? | Uso |
|---|---|---|---|
| `models/model.pkl` | ~1 MB | Sí | Predicción |
| `models/label_encoder.pkl` | ~0.5 KB | Sí | Nombres de clase |
| `models/metrics.json` | ~3 KB | Sí | Ficha técnica |
| `data/eda_patentes.csv` | ~450 KB | Sí | Explorador y conteos |
| `data/raw/*.xml` | ~88 MB | No | Solo regeneración |
| `data/processed/*.csv` | ~2 MB | No | Solo entrenamiento |

Esta separación permite desplegar en Streamlit Cloud con un repositorio ligero y
reproducible.

## 3. Flujo de una predicción

1. El usuario elige un ejemplo rápido o completa el formulario y pulsa **Analizar viabilidad**.
2. La app normaliza el texto con la misma función que la extracción
   (`html.unescape`, elimina etiquetas, colapsa espacios, minúsculas).
3. Construye un `DataFrame` de una fila con las 4 columnas exactas:
   `anio_solicitud`, `sector`, `tipo_solicitante`, `texto`.
4. `model.predict()` devuelve el entero de la clase; `model.predict_proba()` las
   probabilidades. `label_encoder.inverse_transform()` recupera el nombre.
5. La app muestra `st.metric`, una gráfica de barras y una tarjeta interpretativa.
6. Genera la gráfica de sensibilidad al año (17 predicciones adicionales, < 100 ms).
7. Si hay clave de Groq, construye un prompt con la solicitud, la predicción y el
   enfoque elegido; llama al modelo activo y muestra la respuesta en markdown.
8. El usuario puede descargar un JSON con entradas, predicción, probabilidades y
   recomendación.

## 4. Decisiones de diseño

| Decisión | Alternativa descartada | Motivo |
|---|---|---|
| Pipeline completo en `model.pkl` | Guardar transformadores por separado y rearmar en la app | Menos puntos de fallo y consistencia entre entrenamiento y producción |
| Dataset compacto versionado | Descargar el XML en cada arranque | Streamlit Cloud no debe descargar 7.4 MB ni depender de la red del IMPI |
| Clases binarias | Forzar 3 clases (otorgada / abandonada / negada) | El XML agrupa las causas no favorables; separarlas sin etiquetas sería inventar |
| Groq con detección dinámica | Hardcodear `llama-3.3-70b` | Los modelos se retiran y cambian; la lista se consulta cada hora |
| Recomendación con *fallback* | Un solo modelo | Mayor disponibilidad ante límites de tasa o retiros |
| Advertencias visibles | Ocultar la limitación del año | Ética y transparencia: el usuario debe saber que el año domina |

## 5. Despliegue

```mermaid
flowchart LR
    GH["GitHub<br/>AlanGandD/final-proyecto-nube"] --> SC["Streamlit Community Cloud"]
    SC --> INST["pip install -r requirements.txt<br/>Python 3.12"]
    INST --> RUN["streamlit run app.py"]
    RUN --> SEC["st.secrets<br/>GROQ_API_KEY"]
    SEC --> API["Groq API"]
```

- `requirements.txt` contiene las dependencias completas y las versiones exactas del
  núcleo (`numpy`, `pandas`, `scikit-learn`, `joblib`) para que el `.pkl` se
  deserialice sin incompatibilidades.
- `runtime.txt` fija Python 3.12.
- `.streamlit/secrets.toml` está en `.gitignore`; en Cloud se configura desde el
  panel de la app.
- `models/*.pkl`, `models/metrics.json` y `data/eda_patentes.csv` deben estar
  versionados para que la app arranque sin ejecutar el pipeline.

## 6. Riesgos técnicos y mitigación

| Riesgo | Impacto | Mitigación |
|---|---|---|
| Versión de scikit-learn distinta | `InconsistentVersionWarning` o error al deserializar | Versiones exactas en `requirements.txt` |
| Modelo de Groq retirado | La recomendación falla | Detección dinámica + *fallback* |
| Límite de tasa de Groq | Respuesta 429 | Aviso claro, reintento manual y predicción siempre disponible |
| XML del IMPI cambia de esquema | La extracción falla | Script tolerante a campos faltantes; el modelo y la app no dependen del XML en producción |
| Sesgo por año | Predicciones poco generalizables | Ablación, sensibilidad al año y advertencia explícita |
| Clave filtrada | Uso indebido del crédito | `.gitignore`, `.example`, rotación de la clave |

## 7. Extensiones posibles

- Reentrenar con un dataset de expedientes individuales que sí distinga
  “abandonada” de “negada”.
- Incorporar entidad federativa desde otra fuente oficial y medir su aporte.
- Añadir *shap values* por predicción para explicaciones locales.
- Guardar predicciones anónimas para analítica de uso.
- Añadir autenticación y cuotas si se abre al público.
