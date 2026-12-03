# Informe del proyecto PatentePredict

**Cómputo en la Nube · ISOF CLASS**
**Proyecto final: Soluciones Predictivas con Datos Abiertos + IA**

**Equipo:** Alan (datos y modelo) · Sarahi (aplicación, Groq y despliegue)
**Docente:** Dra. Aiblis Susej Herrera Palafox
**Fecha:** noviembre de 2026

---

## Resumen ejecutivo

PatentePredict es una aplicación web que estima si una solicitud de patente
terminará **otorgada (y posteriormente caduca)** o **no otorgada** (abandonada,
desistida, desechada, retirada o negada), a partir de datos abiertos del Instituto
Mexicano de la Propiedad Industrial (IMPI). El sistema combina un pipeline de
`scikit-learn` —con variables numéricas, categóricas y texto libre— con una interfaz
Streamlit que muestra la probabilidad, explica el resultado y genera una
recomendación estratégica y de impacto social mediante la API de Groq.

El modelo final (Gradient Boosting + TF-IDF) alcanza **accuracy = 0.996** y
**balanced accuracy = 0.990** en el conjunto de prueba, y **0.992 ± 0.002** de
accuracy en validación cruzada de 5 folds, cumpliendo el criterio del proyecto
(`accuracy_score >= 0.80`). La app está desplegable en Streamlit Community Cloud y
funciona en local con Python 3.12.

La principal limitación es que el año de solicitud domina la predicción porque, en el
snapshot utilizado, las clases se separan por cohortes de publicación. El proyecto lo
documenta, lo mide con una ablación y lo hace visible en la app con una gráfica de
sensibilidad al año. La herramienta es de orientación, no un dictamen legal.

---

## 1. Introducción

### 1.1 Contexto

La propiedad industrial es un instrumento clave para que inventores, universidades y
empresas protejan sus innovaciones. Sin embargo, el proceso de solicitud de patente
es largo, costoso y con incertidumbre: no todas las solicitudes se otorgan. Los
datos abiertos del IMPI permiten observar el desenlace de miles de solicitudes y
construir herramientas que ayuden a tomar mejores decisiones.

### 1.2 Problema

Un inventor o una pyme necesita estimar, antes de invertir tiempo y recursos, qué tan
probable es que su solicitud prospere, y qué hacer si el resultado probable no es
favorable. El problema se formula como una **clasificación supervisada binaria**:

- **Entrada (`X`):** año de solicitud, sección técnica, tipo de solicitante y texto
  técnico (título + resumen).
- **Salida (`y`):** `Otorgada-caduca` o `No otorgada`.

### 1.3 Alcance

El proyecto cubre:

1. Descarga y limpieza de datos abiertos del IMPI.
2. Ingeniería de features y entrenamiento de un clasificador.
3. Evaluación con métricas y validación cruzada.
4. Aplicación Streamlit con predicción, explorador y ficha técnica.
5. Recomendaciones con IA generativa (Groq).
6. Documentación, pruebas y preparación para despliegue.

No incluye asesoría legal ni un dictamen oficial del IMPI.

---

## 2. Objetivos

### 2.1 Objetivo general

Desarrollar una solución predictiva, desplegable y documentada que clasifique el
estado de una solicitud de patente y oriente a inventores con recomendaciones
estratégicas.

### 2.2 Objetivos específicos

- Limpiar y estructurar el catálogo de patentes de uso libre del IMPI.
- Construir variables interpretables a partir del XML.
- Entrenar y evaluar un modelo con accuracy ≥ 0.80.
- Exportar el modelo y sus codificadores para producción.
- Construir una app Streamlit con visualizaciones y explorador.
- Integrar Groq con detección dinámica del modelo activo.
- Documentar limitaciones, despliegue y guion de exposición.

---

## 3. Fuente de datos

### 3.1 Origen

- **Institución:** Instituto Mexicano de la Propiedad Industrial (IMPI).
- **Portal:** <https://datosabiertos.impi.gob.mx/>
- **Archivo principal:** `PatentesLibres.xml` (7.4 MB), catálogo de patentes de uso
  libre e invenciones del dominio público.
- **Archivo secundario:** `SignosDistintivos.xml` (81 MB), solicitudes de marcas.
- **Nota de acceso:** el portal histórico de `datos.gob.mx` devuelve HTTP 403 para
  descargas directas desde algunos entornos; el portal del IMPI permite la descarga
  programática. Ambos forman parte del ecosistema de datos abiertos del Estado
  mexicano.

### 3.2 Estructura del XML

El archivo contiene `<seccion>` con un atributo `nombre` y varias `<ficha>`. Cada
ficha tiene `<campo>` con `<clave>` y `<valor>`. Las secciones observadas son:

| Sección | Fichas |
|---|---|
| Solicitudes de uso libre: abandonadas, desistidas, desechadas, retiradas o negada su concesión | 487 |
| Patentes caducas por falta de pago | 2,277 |
| Registros de diseño industrial caducos por falta de pago | 210 |
| Patentes caducas por término de vigencia | 13 |
| Registros de diseño industrial caducos por término de vigencia | 11 |
| Registros de modelo de utilidad caducos por término de vigencia | 3 |
| Registros de modelo de utilidad caducos por falta de pago | 3 |
| Fe de Erratas | 4 |

### 3.3 Variables construidas

| Variable | Tipo | Construcción |
|---|---|---|
| `anio_solicitud` | Numérica | Regex `/(\d{4})/` sobre el número de solicitud (`MX/a/2014/…`) |
| `sector` | Categórica | Subclase IPC: `A61` → Salud; otras `A` → Alimentos/agro; `C` → Química/materiales; `B/D/E/F/G/H` → Ingeniería/física/electricidad |
| `tipo_solicitante` | Categórica | Heurística de palabras clave sobre el interesado (persona / empresa / institución) |
| `texto` | Texto | Título + resumen, sin HTML, minúsculas, espacios colapsados |
| `estado` | Objetivo | Sección del XML consolidada en dos clases |

La variable “entidad federativa” no está disponible en el catálogo; se documenta como
limitación y se sustituye por sección técnica y tipo de solicitante.

---

## 4. Metodología

Se siguió un flujo inspirado en CRISP-ML:

```mermaid
flowchart LR
    A[Comprensión del problema] --> B[Comprensión de datos]
    B --> C[Preparación y features]
    C --> D[Modelado]
    D --> E[Evaluación]
    E --> F[Despliegue]
    F --> G[Monitoreo y mejora]
```

### 4.1 Preparación

- Limpieza de HTML, entidades y espacios.
- Extracción de IPC, año y tipo de solicitante.
- Unificación del interesado (`Solicitante(s)` o `Titular`) para evitar fuga de
  información entre secciones.
- Filtrado de fichas sin IPC (223) para el entrenamiento.
- División 80/20 estratificada con `random_state=42`.

### 4.2 Modelado

Se construyó un `ColumnTransformer`:

- `StandardScaler` para `anio_solicitud`.
- `OneHotEncoder(handle_unknown="ignore")` para `sector` y `tipo_solicitante`.
- `TfidfVectorizer` (20,000 features, 1–2 gramos, `min_df=2`, `max_df=0.9`,
  `sublinear_tf=True`, `strip_accents="unicode"`) para `texto`.

Se compararon:

- **Random Forest** (600 árboles, `class_weight="balanced_subsample"`).
- **Gradient Boosting** (200 árboles, `learning_rate=0.1`, `max_depth=3`) con
  `sample_weight` balanceado.

El criterio de selección fue **balanced accuracy** en test, por el desbalance 84/16.

### 4.3 Evaluación

- Accuracy y balanced accuracy en test.
- Reporte de clasificación por clase (precisión, recall, F1, soporte).
- Matriz de confusión.
- Validación cruzada estratificada de 5 folds.
- Verificación de `predict_proba()` (forma y suma 1.0).
- Ablación de variables para medir la contribución del año y del texto.

---

## 5. Resultados

### 5.1 Métricas principales

| Modelo | Accuracy (test) | Balanced accuracy (test) |
|---|---|---|
| Random Forest + TF-IDF | 0.864 | 0.616 |
| **Gradient Boosting + TF-IDF** | **0.996** | **0.990** |

- **Modelo final:** Gradient Boosting.
- **Muestras:** 2,781 (2,224 entrenamiento / 557 prueba).
- **Clases:** 2,294 otorgadas-caducas y 487 no otorgadas (en el snapshot de
  entrenamiento).
- **Validación cruzada 5-fold:** accuracy **0.992 ± 0.002**; balanced accuracy
  **0.980 ± 0.011**.
- **Matriz de confusión (test):** 96/98 no otorgadas correctas (recall 0.98) y
  459/459 otorgadas correctas.
- **Cumple** `accuracy_score >= 0.80`.

### 5.2 Importancia de variables

La importancia del Gradient Boosting muestra que `anio_solicitud` concentra ~90% del
peso. El texto aporta señales como “alimento”, “consumo humano”, “partícula”, pero su
contribución es marginal frente al año.

### 5.3 Ablación

| Configuración | Balanced accuracy (test) |
|---|---|
| Solo `anio_solicitud` | 0.990 |
| Solo `texto` | 0.574 |
| Año + sección + solicitante | 0.989 |
| Todas las variables (modelo final) | 0.990 |

**Interpretación:** el modelo es excelente para esta cohorte, pero no debe leerse
como una probabilidad causal de otorgamiento. La app comunica esta limitación.

### 5.4 Distribución por año

| Año | No otorgada | Otorgada-caduca |
|---|---|---|
| 1988 | 0 | 2 |
| 2005–2013 | 2 | 179 |
| 2014 | 1 | 542 |
| 2015 | 3 | 710 |
| 2016 | 12 | 1,080 |
| 2017 | 98 | 0 |
| 2018 | 288 | 1 |
| 2019 | 72 | 0 |
| 2020 | 11 | 2 |
| 2021 | 0 | 1 |

La separación por cohortes explica la dominancia del año.

---

## 6. Arquitectura de la solución

```mermaid
flowchart LR
    A[IMPI XML] --> B[Extracción y limpieza]
    B --> C[CSV limpio]
    C --> D[Entrenamiento]
    D --> E[model.pkl + encoders + metrics]
    C --> F[eda_patentes.csv]
    E --> G[Streamlit]
    F --> G
    G --> H[Groq API]
    G --> I[Usuario]
```

- **Datos/ML:** scripts reproducibles (`src/extraction.py`, `src/modeling.py`).
- **Producto:** `app.py` con una primera vista (ranking de aceptadas y rechazadas)
  más tres pestañas y un flujo guiado de evaluación.
- **Producción:** solo se necesitan `models/*.pkl`, `metrics.json` y
  `data/eda_patentes.csv`; no se descarga el XML.
- **Seguridad:** la clave de Groq vive en `st.secrets` o `GROQ_API_KEY`, nunca en el
  repositorio.
- **Despliegue:** Streamlit Community Cloud con `requirements.txt`, `runtime.txt` y
  secrets.

Más detalle en [`arquitectura.md`](arquitectura.md).

---

## 7. Aplicación y experiencia de usuario

La interfaz usa una paleta editorial clara: fondo alabastro (`#F7F8F6`), tarjetas
blancas con borde sutil (`#E2E8E4`), acento verde salvia (`#527366`) y texto carbón
(`#26322D`). El sidebar inicia colapsado y los avisos se muestran como tarjetas
sobrias, sin degradados oscuros ni alertas saturadas.

### 7.1 Evaluar Solicitud

- Flujo guiado en tres pasos visibles: ejemplo, datos y diagnóstico.
- Tres botones discretos de ejemplos rápidos que rellenan el formulario con
  `st.session_state`.
- Formulario compacto en cuadrícula 2x2 con año, sección, tipo de solicitante y
  título; el resumen técnico queda en un expander opcional.
- Botón principal **Analizar viabilidad** en verde salvia.
- Panel de diagnóstico con indicador minimalista de color, dos tarjetas `st.metric`
  (probabilidad de otorgada y de no otorgada), gráfica de barras horizontal y
  confianza.
- **Sensibilidad al año:** línea con la probabilidad de otorgamiento para cada año
  (2005–2022), con una regla en el año seleccionado.
- **Recomendación con Groq:** enfoque seleccionable (comercialización, financiamiento,
  impacto social, riesgos legales).
- **Reporte JSON** descargable con entradas, predicción, probabilidades y
  recomendación.

### 7.2 Explorar Datos (IMPI)

- KPIs: total, otorgadas-caducas, no otorgadas, periodo.
- Filtros por año, sección, tipo de solicitante y estado.
- Evolución anual apilada por estado.
- Distribución por sección y por tipo de solicitante.
- Mapa de calor de composición por sección.
- Tabla de muestras filtradas y descarga CSV.

### 7.3 Modelo y Métricas

- Accuracy, balanced accuracy, CV accuracy y CV balanced accuracy.
- Comparación Random Forest vs. Gradient Boosting.
- Matriz de confusión y reporte por clase.
- Importancia de variables.
- Tabla de ablación.
- Nota sobre el criterio ≥ 0.80.
- Expander final con metodología, limitaciones, equipo, enlaces y comandos de
  ejecución/despliegue.

---

## 8. Integración con Groq

### 8.1 Detección dinámica

La app consulta `client.models.list()` y:

1. Excluye modelos de audio (`whisper`), TTS (`orpheus`), moderación (`guard`,
   `safeguard`) y embeddings.
2. Prioriza modelos de chat conocidos.
3. Hace *fallback* si el modelo preferido falla o devuelve una respuesta vacía.
4. Cachea la lista durante una hora.

En la prueba local se detectaron modelos como `openai/gpt-oss-120b`,
`qwen/qwen3.8-27b`, `openai/gpt-oss-20b` y `allam-2-7b`; se usó
`openai/gpt-oss-120b` con `reasoning_effort="low"` y *fallback* a otros.

### 8.2 Prompt

El prompt:

- Define el rol de asesor senior en propiedad industrial.
- Incluye la solicitud, la predicción, las probabilidades y el enfoque.
- Prohíbe inventar artículos, plazos y cifras.
- Indica que el título y el resumen son datos no confiables (mitigación de inyección
  de instrucciones).
- Pide una advertencia de que no es un dictamen legal.
- Estructura la respuesta en: diagnóstico, ruta de acción (3 pasos), riesgos y
  mitigación, impacto social y siguiente paso.
- Limita la extensión a ~350 palabras.

### 8.3 Manejo de errores

- Sin clave: aviso y app funcional.
- Error de red o tasa: aviso, predicción conservada y botón de reintento.
- Respuesta vacía: se prueba el siguiente modelo.

---

## 9. Pruebas y verificación local

Se ejecutó la app en local con Python 3.12.3, scikit-learn 1.9.1 y Streamlit 1.67.0.

- Carga del modelo y `predict_proba()` verificados.
- Predicción de ejemplo 2015 → **Otorgada** (91.3%).
- Predicción de ejemplo 2018 → **No otorgada** (99.8%).
- Explorador con 3,004 filas y filtros funcionales.
- Ficha del modelo con accuracy 99.6% y matriz de confusión.
- Recomendación de Groq generada y mostrada.
- Pruebas automatizadas con `pytest` (carga de artefactos, probabilidades, limpieza y
  esquema del dataset).

Comandos:

```bash
pytest -q
streamlit run app.py
```

---

## 10. Limitaciones y consideraciones éticas

1. **Clases agrupadas.** “Abandonada” y “negada” no se separan porque el XML las
   agrupa. La app lo explica.
2. **Dominancia del año.** El modelo captura la cohorte de publicación. Se reporta
   con ablación y sensibilidad.
3. **Sin entidad federativa.** No está en el dataset; se sustituye por sección y tipo
   de solicitante.
4. **223 fichas sin IPC.** Se excluyen del entrenamiento.
5. **No es un dictamen legal.** La recomendación de IA es orientación y puede contener
   imprecisiones; se recomienda consultar a un especialista y al IMPI.
6. **Datos públicos.** No se usan nombres de personas en la app; el texto se limita a
   título y resumen técnico.
7. **Sesgo de publicación.** El catálogo es de patentes de uso libre/dominio público,
   no de todas las solicitudes presentadas; los resultados no representan el universo
   completo.

---

## 11. Conclusiones

- Es posible construir un clasificador útil y reproducible con datos abiertos del
  IMPI, superando con holgura el criterio de accuracy del proyecto.
- La combinación de variables numéricas, categóricas y texto libre captura señal,
  aunque el año domina por la estructura del snapshot.
- La app convierte el modelo en una herramienta accionable: probabilidad, explicación,
  exploración y recomendación.
- La integración con Groq añade valor sin comprometer la transparencia: la IA no
  recalcula la predicción y el usuario ve la advertencia de alcance.
- La documentación y las pruebas permiten reproducir, desplegar y mantener el
  proyecto.

### Trabajo futuro

- Conseguir un dataset con resolución individual para separar abandonada y negada.
- Incorporar entidad federativa y otras fuentes oficiales.
- Añadir explicaciones locales (SHAP) por predicción.
- Monitorear deriva del modelo y reentrenar con nuevos snapshots.
- Añadir autenticación y cuotas si se abre al público.

---

## 12. Referencias

- IMPI. *Datos abiertos de invenciones*. <https://datosabiertos.impi.gob.mx/>
- Plataforma Nacional de Datos Abiertos. <https://datos.gob.mx>
- Scikit-learn. *User Guide*. <https://scikit-learn.org/stable/user_guide.html>
- Streamlit. *Documentation*. <https://docs.streamlit.io>
- Groq. *API Reference*. <https://console.groq.com/docs>
- WIPO. *Patent statistics*. <https://www.wipo.int/ipstats/en/>

---

## Anexo A. Comandos

```bash
# Entorno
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
```

## Anexo B. Artefactos

| Archivo | Descripción |
|---|---|
| `models/model.pkl` | Pipeline completo (preprocesamiento + clasificador) |
| `models/label_encoder.pkl` | Codificador de clases |
| `models/onehot_encoder.pkl` | Codificador de variables categóricas |
| `models/tfidf_vectorizer.pkl` | Vectorizador TF-IDF |
| `models/metrics.json` | Métricas, reporte, matriz y validación cruzada |
| `data/eda_patentes.csv` | Extracto compacto para el explorador |

## Anexo C. Repositorio y despliegue

- Repositorio: <https://github.com/AlanGandD/final-proyecto-nube>
- Guía de despliegue: [`despliegue.md`](despliegue.md)
- Guion de exposición: [`presentacion.md`](presentacion.md)
- Arquitectura: [`arquitectura.md`](arquitectura.md)
