# Guion de exposición — 4 minutos

## PatentePredict · Soluciones Predictivas con Datos Abiertos + IA

**Equipo:** Alan (datos y modelo) · Sarahi (app, Groq y despliegue)
**Docente:** Dra. Aiblis Susej Herrera Palafox
**Categoría:** Ciencia y tecnología · datos abiertos del IMPI

Objetivo: **clasificar el desenlace de una solicitud de patente** (otorgada vs. no
otorgada) para orientar a inventores y emprendedores, y generar una ruta de acción
con IA.

| Minuto | Quién | Tema |
|---|---|---|
| 0:00–1:00 | Alan | Fuente de datos y problema |
| 1:00–2:00 | Alan | Variables, limpieza y métricas |
| 2:00–3:00 | Sarahi | Demo de la app: primera vista, predicción y explorador |
| 3:00–4:00 | Sarahi | Groq, impacto, despliegue y cierre |

---

## Minuto 1 — Origen de los datos (Alan)

**Dónde vienen los datos**

- Fuente oficial: el **Instituto Mexicano de la Propiedad Industrial (IMPI)**, vía su
  portal de datos abiertos `datosabiertos.impi.gob.mx`, el canal público del Estado
  mexicano, dentro del mismo ecosistema que `datos.gob.mx`.
- Nota de transparencia: el portal histórico de `datos.gob.mx` bloquea la descarga
  directa (HTTP 403); el catálogo del IMPI permite la descarga programática, así que
  esa es la fuente usada.
- Se descargaron dos datasets en XML:
  - `PatentesLibres.xml` — 7.4 MB, **3,004 fichas** de patentes de dominio público
    (vencidas, caducas o no otorgadas).
  - `SignosDistintivos.xml` — 81 MB, **17,025 registros** de marcas.

**Por qué estos datos responden la pregunta**

El XML separa cada ficha por una `Sección` que describe *por qué* la patente pasó a
dominio público. De ahí construimos la variable objetivo. El catálogo incluye
solicitudes que sí se otorgaron y luego caducaron, y solicitudes que nunca se
otorgaron.

---

## Minuto 2 — Variables, limpieza y métricas (Alan)

**Variable objetivo (`y`) — `estado`**

Consolidamos las secciones del XML en **dos clases**:

| Clase `y` | Secciones del IMPI | N |
|---|---|---|
| **No otorgada** | Solicitudes de uso libre: abandonadas, desistidas, desechadas, retiradas o negada su concesión | 487 |
| **Otorgada-caduca** | Patentes otorgadas que caducaron por falta de pago o término de vigencia | 2,294 |

> La especificación pedía “otorgada / abandonada / negada”. En el dato real,
> “abandonada” y “negada” vienen **juntas** en una sola sección; separarlas exigiría
> expedientes individuales. Usamos la distinción binaria que el dato soporta con
> certeza y lo decimos en la app.

**Variables de entrada (`X`)** — 4 columnas:

| Variable | Tipo | De dónde sale |
|---|---|---|
| `anio_solicitud` | Numérica | Año extraído del “Número de solicitud” (regex) |
| `sector` | Categórica | Sección técnica derivada de la subclase IPC |
| `tipo_solicitante` | Categórica | Heurística sobre Titular/Solicitante (persona / empresa / institución) |
| `texto` | Texto libre | Título + resumen, normalizado |

Nota: la variable “entidad federativa” de la especificación **no está disponible** en
el dataset del IMPI, así que se sustituye por `sector` (sección técnica) y
`tipo_solicitante`.

**Limpieza realizada**

1. Descarga programática de los XML del IMPI.
2. Extracción de cada ficha con sus campos (`Clasificación CIP`, `Título`, `Resumen`,
   `Titular`, `Solicitante(s)`, `Número de solicitud`, `Sección`).
3. Ingeniería de features:
   - `anio_solicitud` desde el número de solicitud.
   - `sector` mapeando la subclase IPC (A61 → Salud; otras A → Alimentos/agro; C →
     Química/materiales; B/D/E/F/G/H → Ingeniería/física/electricidad).
   - `tipo_solicitante` detectando persona / empresa / institución en el interesado.
4. Unificación `interesado` = Solicitante(s) o Titular, para que el tipo de solicitante
   **no filtre** la clase.
5. Normalización del texto: minúsculas, sin HTML, espacios colapsados.
6. Filtrado: 223 fichas sin IPC quedan fuera del entrenamiento (quedan 2,781).

**Métricas**

Entrenamiento con **2,224** muestras y prueba con **557** (80/20 estratificado,
`random_state=42`):

| Modelo | Accuracy (test) | Balanced accuracy (test) |
|---|---|---|
| Random Forest + TF-IDF | 0.864 | 0.616 |
| **Gradient Boosting + TF-IDF** | **0.996** | **0.990** |

- **Modelo final:** Gradient Boosting (200 árboles, `learning_rate=0.1`), con pesos
  por clase para compensar el desbalance 84/16.
- **Accuracy en test = 0.996** → cumple con holgura `accuracy_score >= 0.80`.
- **Validación cruzada 5-fold:** accuracy **0.992 ± 0.002**; balanced accuracy
  **0.980 ± 0.011**.
- **`predict_proba()` verificado:** devuelve `(1, 2)` con probabilidades que suman 1.0;
  la app muestra el porcentaje por clase.

**Limitación honesta**

El año domina la predicción. Una ablación muestra que solo `anio_solicitud` da
balanced accuracy ≈ 0.99, mientras que solo `texto` ≈ 0.57. En este snapshot, las
“no otorgadas” caen en 2017–2020 y las “caducas” en 2005–2016. Es una limitación del
dato, no del modelo, y la app la hace visible con la gráfica de sensibilidad al año.

---

## Minuto 3 — Demo de la app (Sarahi)

**Abrir la app**

> “Esta es PatentePredict, la app que construí con Streamlit. Consume el modelo que
> entrenó Alan y agrega la capa de producto e IA.”

**Demo 0: primera vista — más aceptadas y más rechazadas (20 s)**

1. Al abrir la app, **sin tocar nada**, señala la sección **Patentes más aceptadas y
   más rechazadas**, justo debajo del título.
2. Señala las dos tarjetas:
   - **Más aceptadas:** ingeniería/física/electricidad 86%, química 82%, salud 78%.
   - **Más rechazadas:** alimentos/agro 36%, salud 22%, química 18%.
3. Cambia el agrupar por **Tipo de solicitante**: empresas 85% vs. instituciones 59%.
4. Cambia a **Año de solicitud** y señala el corte 2016/2017.
   > “Esto es lo primero que se ve: dónde se concentran las otorgadas y dónde las
   > rechazadas, con títulos reales de ejemplo. Nada de esto depende de la IA; sale
   > del dataset del IMPI.”

**Demo 1: evaluación (35 s)**

1. Pulsa el ejemplo **Caso 1 · Ingeniería (2015)**.
2. Pulsa **Analizar viabilidad**.
3. Señala el panel:
   - Indicador verde y **Alta probabilidad de otorgamiento**.
   - **Prob. otorgada:** 91.3%.
   - **Prob. no otorgada:** 8.7%.
   - **Confianza:** Alta.
4. Abre **Sensibilidad al año**:
   > “Aquí mostramos transparencia: si la misma invención se hubiera presentado en
   > 2018, la probabilidad cambia. El año es el predictor dominante; no lo escondemos.”
5. Pulsa **Caso 2 · Química (2018)** y analiza:
   - **Probabilidad de no otorgada:** alta.
   - Indicador ámbar.
   > “La app aclara que ‘no otorgada’ agrupa abandonadas, desistidas, desechadas,
   > retiradas y negadas; el dataset no separa la causa.”

**Demo 2: explorador (15 s)**

1. Abre **Explorar Datos (IMPI)**.
2. Mueve el filtro de año o selecciona una sección.
3. Señala los KPIs y la gráfica anual:
   > “3,004 fichas limpias. Se ve el hallazgo: las no otorgadas se concentran en
   > 2017–2020 y las caducas en 2005–2016.”

**Demo 3: ficha del modelo (10 s)**

1. Abre **Modelo y Métricas**.
2. Señala accuracy 99.6%, balanced accuracy 99.0% y la matriz de confusión.
3. Señala la importancia de variables:
   > “El año pesa ~90%; por eso la app advierte que es orientación, no un dictamen.”

---

## Minuto 4 — Groq, impacto, despliegue y cierre (Sarahi)

**Demo 4: recomendación con Groq (30 s)**

1. Vuelve a **Evaluar Solicitud** y baja hasta **Asistente de recomendación (Groq)**,
   que ocupa todo el ancho debajo del diagnóstico.
2. Elige un enfoque, por ejemplo **Ruta de comercialización y licenciamiento**.
3. La recomendación se genera automáticamente dentro de su tarjeta, con el modelo
   activo en un *badge*; si desactivas esa opción en el sidebar, usa el botón
   **Generar recomendación con IA**.
4. Lee en voz alta 2–3 viñetas:
   - Diagnóstico.
   - Ruta de acción (3 pasos).
   - Riesgos y mitigación.
   - Impacto social.
   - Siguiente paso recomendado.

> “La app detecta dinámicamente el modelo de chat activo de Groq; si un modelo falla,
> hace fallback. El prompt trata el título y el resumen como datos no confiables y
> prohíbe inventar plazos o artículos. La recomendación es orientación, no asesoría
> legal.”

**Impacto social y viabilidad (15 s)**

- Un inventor o una pyme puede **anticipar el riesgo** antes de invertir en una
  solicitud.
- La ruta de acción conecta el resultado con **licenciamiento, financiamiento,
  vinculación con universidades y protección legal**.
- El explorador permite identificar **sectores y cohortes** con más solicitudes no
  otorgadas.
- Todo es **reproducible y de bajo costo**: datos abiertos + modelo ligero +
  Streamlit Cloud + Groq.

**Despliegue y secretos (10 s)**

> “El repositorio está en GitHub y la app corre en Streamlit Community Cloud
> apuntando a `app.py`; las dependencias están fijadas en `requirements.txt`.
> La clave de Groq **no está en el repositorio**: en Cloud se pega en
> **Settings → Secrets** con el nombre `GROQ_API_KEY`. En local va en
> `.streamlit/secrets.toml`, que Git ignora. Si falta la clave, la app muestra un
> aviso y sigue funcionando la predicción y el explorador. También corre en local
> con `streamlit run app.py`.”

**Cierre (5 s)**

> “PatentePredict convierte datos abiertos en una decisión accionable: te dice qué
> tan probable es que una solicitud se otorgue, te muestra por qué y te sugiere qué
> hacer después. Gracias.”

---

## Checklist previo a la exposición

- [ ] App corriendo en local o en Cloud y probada 5 minutos antes.
- [ ] Ejemplos rápidos funcionando.
- [ ] En Cloud: secreto `GROQ_API_KEY` pegado en **Settings → Secrets** y app
      reiniciada; en local: `.streamlit/secrets.toml` presente.
- [ ] Sidebar mostrando **Conectado · N modelos de chat disponibles** (si dice
      “Sin clave de Groq”, pegar el secreto y hacer **Reboot app**).
- [ ] Una recomendación ya generada como respaldo (captura o pestaña abierta).
- [ ] Pestañas **Explorar Datos (IMPI)** y **Modelo y Métricas** probadas.
- [ ] Primera vista (**Patentes más aceptadas y más rechazadas**) probada con las
      tres dimensiones de agrupación.
- [ ] URL pública y repositorio a mano.
- [ ] Cronómetro: 4 minutos.

## Plan B si falla el internet o Groq

- La predicción, el explorador y la ficha del modelo funcionan **sin internet** en
  local.
- Si Groq falla **o no hay clave**, la app muestra el aviso “Sin clave de Groq” y
  conserva la predicción: el Demo 0, 1, 2 y 3 se hacen igual.
- Ten abierta `docs/img/prediccion.jpeg` con una recomendación generada.
- Si no hay proyector, comparte la app por la URL pública o ejecuta en local.

---

## Preguntas probables

**“¿Tu modelo no solo está aprendiendo el año?”**

Es una observación correcta y la tenemos medida con una **ablación**:

| Feature | Balanced accuracy (test) |
|---|---|
| Solo `anio_solicitud` | 0.990 |
| Solo `texto` | 0.574 |
| `año` + `sector` + `tipo_solicitante` | 0.989 |
| Todo junto (modelo final) | 0.990 |

El año es el predictor dominante porque, en este snapshot, las solicitudes “no
otorgadas” publicadas caen en 2017–2020 y las “caducas” en 2005–2016. Es una
**limitación conocida del dato**, no del modelo: la variable `año` captura la cohorte
de publicación. Lo reportamos explícitamente y la app lo muestra en la gráfica de
sensibilidad.

**“¿Por qué binario y no 3 clases?”**

Porque “abandonada” y “negada” llegan agrupadas en una sola sección del XML;
separarlas exigiría otro dataset (expedientes individuales), fuera del alcance del
proyecto. La app explica esta decisión en cada resultado.

**“¿Y las marcas?”**

El dataset de marcas no trae la clase de Niza en texto (solo dentro de imágenes
base64), así que se documenta pero no entra al modelo principal.

**“¿Por qué no usaron entidad federativa?”**

El catálogo del IMPI no incluye entidad en estas fichas. Se sustituye por sección
técnica y tipo de solicitante. Incorporar entidad requeriría cruzar otra fuente
oficial.

**“¿Cómo evitan que la IA invente?”**

El prompt define un rol, prohíbe inventar artículos/plazos/cifras, delimita el texto
del usuario como dato no confiable y pide una advertencia de que no es un dictamen.
Además, la app muestra la predicción del modelo por separado; la IA no la recalcula.

**“¿Qué pasa si Groq cambia de modelo?”**

La app consulta `client.models.list()` cada hora, excluye modelos de audio/TTS/
moderación, prioriza modelos de chat y hace *fallback* automático. No depende de un
nombre hardcodeado.

**“¿Cómo se despliega?”**

Streamlit Community Cloud apunta a `app.py`, instala `requirements.txt` y usa Python
3.12 (`runtime.txt`). La clave se pega en **Settings → Secrets** con el nombre
`GROQ_API_KEY`:

```toml
GROQ_API_KEY = "gsk_..."
```

Ese secreto vive **solo en Streamlit Cloud**: el archivo `.streamlit/secrets.toml`
local está en `.gitignore` y jamás se subió al repositorio (solo hay placeholders).
La guía completa está en `docs/despliegue.md`.

**“¿La clave está en el repositorio?”**

No. Se revisó el historial completo de Git y de los documentos: solo existen
placeholders `gsk_tu_clave_aqui`. La clave real está únicamente en los secrets de
Cloud y en el archivo local ignorado.

---

## Apéndice técnico (para preguntas)

- Pipeline: `ColumnTransformer` (StandardScaler + OneHotEncoder + TF-IDF) +
  `GradientBoostingClassifier`.
- Split: 80/20 estratificado, `random_state=42`; CV 5-fold.
- Artefactos: `models/model.pkl`, `label_encoder.pkl`, `onehot_encoder.pkl`,
  `tfidf_vectorizer.pkl`, `metrics.json`.
- Dataset de producción: `data/eda_patentes.csv` (3,004 filas).
- App: Streamlit ≥ 1.50, Altair, Groq SDK ≥ 0.11.
- Comando local: `streamlit run app.py`.
- Pruebas: `pytest -q`.
