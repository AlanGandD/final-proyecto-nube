# PatentePredict

**Proyecto final — Cómputo en la Nube (ISOF CLASS)**

Clasificador del estado de una solicitud de patente a partir de datos abiertos del
IMPI, con una aplicación **Streamlit** y recomendaciones estratégicas generadas con
la **API de Groq**.

> **Pregunta del proyecto:** ¿una solicitud de patente terminará otorgada o no
> otorgada? La respuesta orienta a inventores y emprendedores sobre su ruta de
> protección, comercialización y búsqueda de financiamiento.

![Vista de evaluación](docs/img/prediccion.jpeg)

---

## 1. Problema y propuesta

México publica el catálogo de patentes de uso libre e invenciones del dominio
público a través de los datos abiertos del **IMPI**. Ese catálogo mezcla solicitudes
que fueron concedidas y después caducaron con solicitudes que nunca se otorgaron
(abandonadas, desistidas, desechadas, retiradas o negadas).

El proyecto convierte ese catálogo en una herramienta de orientación:

1. **Limpia** los XML oficiales y construye variables interpretables.
2. **Entrena** un clasificador supervisado (`scikit-learn`) y lo exporta como
   `models/model.pkl`.
3. **Despliega** una app Streamlit con formulario, tarjetas, gráficas, explorador
   del dataset y ficha técnica del modelo.
4. **Genera** una recomendación estratégica y de impacto social con **Groq**,
   detectando dinámicamente el modelo de chat activo.

> **Aviso:** la app es una orientación analítica. No es un dictamen legal ni
> sustituye la revisión de un especialista o del IMPI.

---

## 2. Equipo

| Integrante | Responsabilidad |
|---|---|
| **Alan** | Extracción y limpieza de datos, entrenamiento, evaluación y exportación del modelo |
| **Sarahi** | Aplicación Streamlit, integración con Groq API, despliegue, documentación y pruebas |
| **Docente** | Dra. Aiblis Susej Herrera Palafox |

---

## 3. Funcionalidades de la app

| Pestaña | Qué hace |
|---|---|
| **Primera vista (antes de las pestañas)** | «Patentes más aceptadas y más rechazadas»: ranking con barra de la tasa de otorgamiento por sección técnica, tipo de solicitante o año (mínimo 20 solicitudes), con ejemplos reales de títulos otorgados y no otorgados. |
| **Evaluar Solicitud** | Flujo guiado en 3 pasos: ejemplos rápidos, formulario compacto 2x2 y panel de diagnóstico con estado, dos probabilidades, gráfica de barras. El asistente de Groq se muestra en su propia tarjeta a todo el ancho, con el modelo activo en un badge. |
| **Explorar Datos (IMPI)** | Filtros por año, sección, solicitante y estado; KPIs, evolución anual, distribución por sección, composición porcentual, tabla y descarga CSV. |
| **Modelo y Métricas** | Accuracy, balanced accuracy, validación cruzada, comparación Random Forest vs. Gradient Boosting, matriz de confusión, reporte por clase, importancia de variables y ablación. La metodología, limitaciones y operación están en un expander al final. |

La interfaz usa una paleta editorial clara (fondo alabastro, tarjetas blancas y acento
verde salvia), sidebar colapsado por defecto y avisos sobrios en lugar de alertas
saturadas. Los documentos y capturas se mantienen alineados con este diseño.

![Vista de evaluación](docs/img/prediccion.jpeg)

### Guía rápida de uso

1. **Elige un caso.** Pulsa uno de los tres ejemplos rápidos o captura año, sección
   técnica, tipo de solicitante y título. El resumen técnico está en un expander
   opcional.
2. **Analiza.** Pulsa **Analizar viabilidad**. La app muestra el estado probable,
   las probabilidades de otorgada y no otorgada, y la confianza.
3. **Lee el resultado.** Revisa el indicador de color, las métricas y la gráfica de
   barras. La sensibilidad al año está en un expander de transparencia.
4. **Genera la ruta.** Elige un enfoque (comercialización, financiamiento, impacto
   social o riesgos legales) y descarga el reporte JSON con la recomendación de Groq.

La misma ruta se explica con capturas en el manual técnico y en la presentación.

---

## 4. Arquitectura

```mermaid
flowchart LR
    A[IMPI · datos abiertos<br/>PatentesLibres.xml] --> B[src/extraction.py<br/>limpieza y features]
    B --> C[data/processed/<br/>patentes_limpias.csv]
    C --> D[src/modeling.py<br/>ColumnTransformer + Gradient Boosting]
    D --> E[models/model.pkl<br/>label_encoder.pkl<br/>metrics.json]
    C --> F[data/eda_patentes.csv<br/>dataset compacto versionado]
    E --> G[app.py · Streamlit]
    F --> G
    G --> H[Groq API<br/>modelo de chat activo]
    G --> I[Usuario final<br/>inventor / emprendedor]
```

Más detalle en [`docs/arquitectura.md`](docs/arquitectura.md).

---

## 5. Datos

### Fuente

- **Catálogo de patentes de uso libre e invenciones del dominio público** del IMPI:
  <https://datosabiertos.impi.gob.mx/Descargas/PatentesLibres.xml> (7.4 MB).
- Portal de datos abiertos: <https://datosabiertos.impi.gob.mx/>.
- El portal histórico de `datos.gob.mx` bloquea la descarga directa (HTTP 403); el
  catálogo del IMPI permite la descarga programática. Es el mismo ecosistema de
  datos abiertos del Estado mexicano.

El XML se descarga y limpia con `python src/extraction.py`. Los archivos crudos y
procesados **no se versionan** (~88 MB); se regeneran con el script. Para que la app
funcione en Streamlit Cloud sin descargar el XML, se versiona un extracto compacto
con las variables del modelo: `data/eda_patentes.csv` (3,004 filas, ~450 KB).

### Variables

| Variable | Tipo | Origen |
|---|---|---|
| `anio_solicitud` | Numérica | Año extraído del “Número de solicitud” con regex |
| `sector` | Categórica | Sección técnica derivada de la subclase IPC: `A61` → Salud; otras `A` → Alimentos/agro; `C` → Química/materiales; `B/D/E/F/G/H` → Ingeniería/física/electricidad |
| `tipo_solicitante` | Categórica | Heurística sobre el titular/solicitante: persona, empresa o institución |
| `texto` | Texto libre | Título + resumen, sin HTML, en minúsculas y con espacios normalizados |
| `estado` (`y`) | Objetivo | Sección del XML del IMPI |

### Clases

| Clase del modelo | Interpretación | Conteo en el dataset |
|---|---|---|
| **Otorgada-caduca** | La solicitud fue concedida; la patente ya caducó por falta de pago o término de vigencia. | 2,517 |
| **No otorgada** | Agrupa solicitudes abandonadas, desistidas, desechadas, retiradas o negadas. | 487 |

> **Alcance de clases.** La especificación original pedía *otorgada / abandonada /
> negada*. En el XML del IMPI, “abandonada”, “desistida”, “desechada”, “retirada” y
> “negada su concesión” llegan **agrupadas en una sola sección**; no hay un campo de
> resolución por ficha. Separarlas exigiría expedientes individuales, fuera de este
> dataset. Por eso el modelo usa dos clases y la app explica la limitación en todo
> momento. Esta decisión está documentada y es la que el dato soporta con certeza.

---

## 6. Modelo y resultados

Entrenamiento con **2,224** muestras y prueba con **557** (80/20 estratificado,
`random_state=42`). Se compararon dos clasificadores:

| Modelo | Accuracy (test) | Balanced accuracy (test) |
|---|---|---|
| Random Forest + TF-IDF | 0.864 | 0.616 |
| **Gradient Boosting + TF-IDF** | **0.996** | **0.990** |

- **Modelo final:** `GradientBoostingClassifier` (200 árboles, `learning_rate=0.1`)
  sobre un `ColumnTransformer` (`StandardScaler` + `OneHotEncoder` + TF-IDF word
  1–2 gramos), con pesos por clase para compensar el desbalance 84/16.
- **Validación cruzada 5-fold:** accuracy **0.992 ± 0.002**; balanced accuracy
  **0.980 ± 0.011**.
- **`predict_proba()`** devuelve `(1, 2)` con probabilidades que suman 1.0.
- **Cumple** el criterio del proyecto: `accuracy_score >= 0.80`.

### Limitación principal: el año domina

La importancia de variables muestra que `anio_solicitud` concentra ~90% del peso.
En este snapshot, las solicitudes “no otorgadas” caen en **2017–2020** y las
“otorgadas-caducas” en **2005–2016**. El modelo captura la cohorte de publicación más
que un criterio técnico generalizable:

| Configuración | Balanced accuracy (test) |
|---|---|
| Solo `anio_solicitud` | 0.990 |
| Solo `texto` | 0.574 |
| Año + sección + solicitante | 0.989 |
| Todas las variables (modelo final) | 0.990 |

La app lo hace visible con la gráfica **“Sensibilidad al año”**, que muestra cómo
cambiaría la probabilidad si la misma invención se hubiera presentado en otro año.
Es una limitación del dato, no del modelo, y se reporta explícitamente.

![Ficha del modelo](docs/img/modelo.jpeg)

### Nota sobre el snapshot

`models/metrics.json` corresponde al entrenamiento de Alan (2,781 muestras con IPC:
2,294 otorgadas-caducas + 487 no otorgadas). El `data/eda_patentes.csv` actual tiene
3,004 fichas porque incluye 223 sin IPC, que se excluyen del entrenamiento. Si se
quiere recalcular con el snapshot más reciente:

```bash
python src/extraction.py --skip-marks
python src/modeling.py
```

---

## 7. Aplicación: Streamlit + Groq

- **Streamlit** `>=1.50,<2`: formulario, `st.metric`, Altair, pestañas, filtros,
  descarga de reportes y `st.secrets`.
- **Groq** `>=0.11,<2`: la app consulta `client.models.list()` y elige un modelo de
  chat activo, excluyendo modelos de audio, TTS y moderación. Si el modelo preferido
  falla, hace *fallback* automático entre los disponibles.
- **Detección dinámica:** no hay un nombre de modelo hardcodeado como única opción;
  la lista se actualiza cada hora. En la prueba local se detectaron y usaron
  `openai/gpt-oss-120b` y `qwen/qwen3.8-27b`.
- **Prompt con salvaguardas:** el título y el resumen se tratan como datos no
  confiables; el prompt pide no inventar plazos, artículos ni cifras y aclarar que
  no es un dictamen legal.
- **Sin clave:** la predicción y el explorador siguen funcionando; solo se desactiva
  la recomendación de IA.

### Configurar la clave

Crea `.streamlit/secrets.toml` (ignorado por Git):

```toml
GROQ_API_KEY = "gsk_tu_clave_aqui"
```

También se puede usar la variable de entorno `GROQ_API_KEY`. La plantilla está en
`.streamlit/secrets.toml.example`.

---

## 8. Ejecución local

Requisitos: Python 3.12.

```bash
git clone https://github.com/AlanGandD/final-proyecto-nube.git
cd final-proyecto-nube

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Opcional: regenerar datos y modelo desde el XML del IMPI
python src/extraction.py --skip-marks
python src/modeling.py

# Configurar la clave de Groq
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# edita .streamlit/secrets.toml con tu clave

# Levantar la app
streamlit run app.py
```

Abre <http://localhost:8501>. Verificado en local con Python 3.12.3,
scikit-learn 1.9.1 y Streamlit 1.67.0.

### Pruebas rápidas

```bash
pip install -r requirements-dev.txt
pytest -q
```

Las pruebas validan la carga del pipeline, las probabilidades, las funciones de
limpieza y el esquema del dataset compacto.

### Generar el manual y la presentación

```bash
pip install -r requirements-docs.txt
make docs
# equivalente a:
python scripts/generar_manual.py
python scripts/generar_presentacion.py
```

Los documentos se escriben en `docs/Manual_Tecnico_PatentePredict.docx` y
`docs/Presentacion_PatentePredict.pptx`. Ambos se construyen desde
`models/metrics.json`, `data/eda_patentes.csv` y las capturas de `docs/img/`, por lo
que se regeneran sin edición manual.

---

## 9. Despliegue

La guía completa está en [`docs/despliegue.md`](docs/despliegue.md). Resumen:

1. Sube el repositorio a GitHub (sin `.streamlit/secrets.toml`).
2. En <https://share.streamlit.io>, crea una app apuntando a `app.py`.
3. En **Settings → Secrets**, agrega:
   ```toml
   GROQ_API_KEY = "gsk_tu_clave_aqui"
   ```
4. Deploy. Streamlit Cloud instala `requirements.txt` y usa `runtime.txt`
   (Python 3.12).
5. Verifica la predicción, el explorador y la recomendación de Groq.

> La app incluye `models/*.pkl`, `models/metrics.json` y `data/eda_patentes.csv`,
> que son los únicos artefactos necesarios en producción. No se descarga el XML en
> Cloud.

---

## 10. Estructura del repositorio

```
final-proyecto-nube/
├── app.py                     # Aplicación Streamlit + Groq
├── data/
│   ├── eda_patentes.csv       # Extracto compacto versionado (3,004 filas)
│   ├── raw/                   # XML crudos (no versionados)
│   └── processed/             # CSV limpios (no versionados)
├── docs/
│   ├── arquitectura.md        # Diagrama y decisiones técnicas
│   ├── despliegue.md          # Guía paso a paso de Streamlit Cloud
│   ├── informe.md             # Informe del proyecto
│   ├── presentacion.md        # Guion de exposición de 4 minutos
│   ├── Manual_Tecnico_PatentePredict.docx     # Manual técnico generado
│   ├── Presentacion_PatentePredict.pptx       # Presentación generada
│   └── img/                   # Capturas de la app
├── models/
│   ├── model.pkl              # Pipeline completo
│   ├── label_encoder.pkl
│   ├── onehot_encoder.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── metrics.json
│   └── README.md
├── src/
│   ├── extraction.py          # Descarga, limpieza y exportación
│   └── modeling.py            # Entrenamiento y exportación
├── scripts/
│   ├── generar_manual.py      # Genera el manual DOCX
│   └── generar_presentacion.py # Genera la presentación PPTX
├── tests/                     # Pruebas de pipeline y artefactos
├── .streamlit/
│   ├── config.toml            # Tema claro editorial (salvia)
│   └── secrets.toml.example   # Plantilla (la clave real no se versiona)
├── requirements.txt           # Dependencias completas (Cloud)
├── requirements-app.txt       # Capa de app (referencia)
├── requirements-dev.txt       # Pruebas
├── requirements-docs.txt      # Manual DOCX y presentación PPTX
├── Makefile                   # Atajos: app, test, docs, data, model
├── runtime.txt                # Python 3.12
└── README.md
```

---

## 11. Limitaciones y ética

- **No separa abandonada de negada**: el XML las agrupa. La app lo dice en cada
  resultado.
- **El año domina**: mide la cohorte de publicación, no una causalidad técnica. Se
  reporta con ablación y con la gráfica de sensibilidad.
- **Sin entidad federativa**: el dataset del IMPI no la incluye; se sustituye por
  sección técnica y tipo de solicitante.
- **223 fichas sin IPC** quedan fuera del entrenamiento.
- **No es un dictamen legal**: la recomendación de IA es orientación y puede contener
  imprecisiones; el usuario debe consultar a un especialista y al IMPI.
- **Datos personales**: el dataset es público y no se usan nombres de personas en la
  app; el texto se limita a título y resumen técnico.

---

## 12. Documentación

| Documento | Contenido |
|---|---|
| [`docs/Manual_Tecnico_PatentePredict.docx`](docs/Manual_Tecnico_PatentePredict.docx) | Manual técnico de 22 páginas: guía rápida, arquitectura, datos, modelo, app, Groq, despliegue, pruebas, seguridad, mantenimiento y anexos |
| [`docs/Presentacion_PatentePredict.pptx`](docs/Presentacion_PatentePredict.pptx) | Presentación de 12 diapositivas para la exposición, con notas del expositor y guía rápida |
| [`docs/informe.md`](docs/informe.md) | Informe completo: problema, datos, metodología, resultados, arquitectura, ética y conclusiones |
| [`docs/arquitectura.md`](docs/arquitectura.md) | Diagrama de componentes, flujo de datos y decisiones de diseño |
| [`docs/despliegue.md`](docs/despliegue.md) | Despliegue en Streamlit Community Cloud, secretos y solución de problemas |
| [`docs/presentacion.md`](docs/presentacion.md) | Guion de exposición de 4 minutos y preguntas frecuentes |
| [`models/README.md`](models/README.md) | Artefactos y uso del modelo |
| [`data/README.md`](data/README.md) | Fuentes y salidas de la limpieza |

---

## 13. Créditos y enlaces

- Repositorio: <https://github.com/AlanGandD/final-proyecto-nube>
- Datos abiertos del IMPI: <https://datosabiertos.impi.gob.mx/>
- Plataforma Nacional de Datos Abiertos: <https://datos.gob.mx>
- Streamlit: <https://streamlit.io> · Groq: <https://groq.com>
- Proyecto académico de **Cómputo en la Nube · ISOF CLASS**.
