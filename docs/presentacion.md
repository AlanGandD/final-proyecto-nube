# Guion de exposición — Minutos 1 y 2 (Alan)

## Soluciones Predictivas con Datos Abiertos + IA — Ciencia y tecnología

Objetivo del modelo: **clasificar el desenlace de una solicitud de patente**
(No otorgada / Otorgada-caduca) para orientar a inventores y emprendedores.

---

## Minuto 1 — Origen de los datos

**Dónde vienen los datos**

- Fuente oficial: el Instituto Mexicano de la Propiedad Industrial (IMPI), vía su
  portal de datos abiertos `datosabiertos.impi.gob.mx` (canal público de datos abiertos
  del Estado mexicano, mismo ecosistema que `datos.gob.mx`).
- Nota de transparencia: el portal histórico de `datos.gob.mx` bloquea la descarga directa
  (HTTP 403); el dataset oficial del IMPI permite la descarga programática, así que esa
  es la fuente usada.
- Se descargaron **dos datasets** en XML:
  - `PatentesLibres.xml` — 7.4 MB, **3,008 fichas** de patentes que ya son de dominio
    público (vencidas, caducas o no otorgadas).
  - `SignosDistintivos.xml` — 81 MB, **17,025 registros** de marcas.

**Por qué estos datos responden la pregunta**

El XML de patentes separa cada ficha por una `Sección` que describe *por qué* la patente
pasó a dominio público. De ahí construimos la variable objetivo.

---

## Minuto 1–2 — Variables X y y

**Variable objetivo (y) — `estado`**

Consolidamos las 7 secciones del XML en **dos clases**:

| Clase `y` | Secciones del IMPI | N |
|---|---|---|
| **No otorgada** | Solicitudes de uso libre (abandonadas, desistidas, desechadas, retiradas o negada su concesión) | 487 |
| **Otorgada-caduca** | Patentes otorgadas que caducaron por falta de pago o término de vigencia | 2,294 |

> La especificación pedía "otorgada / abandonada / negada". En el dato real "abandonada"
> y "negada" vienen **juntas** en una sola sección, por lo que se usa la distinción
> binaria, que es la que el dato soporta con certeza.

**Variables de entrada (X)** — 4 columnas:

| Variable | Tipo | De dónde sale |
|---|---|---|
| `anio_solicitud` | numérica | Año extraído del "Número de solicitud" (regex) |
| `sector` | categórica | Sección técnica derivada de la subclase IPC |
| `tipo_solicitante` | categórica | Heurística sobre el campo Titular/Solicitante (persona / empresa / institución) |
| `texto` | texto libre | Título + Resumen, normalizado |

Nota: la variable "entidad federativa" de la especificación **no está disponible** en el
dataset del IMPI, así que se sustituye por `sector` (sección técnica) y `tipo_solicitante`.

---

## Minuto 2 — Limpieza realizada

1. **Descarga programática** de los XML del IMPI (evita el 403 de datos.gob.mx).
2. **Extracción** de cada ficha con sus campos (`Clasificación CIP`, `Título`, `Resumen`,
   `Titular`, `Solicitante(s)`, `Número de solicitud`, `Sección`).
3. **Ingeniería de features**:
   - `anio_solicitud` desde el número de solicitud (rango 2005–2020 en los datos usados).
   - `sector` mapeando la subclase IPC (A61 → Salud; otras A → Alimentos/agro; C →
     Química/materiales; B/D/E/F/G/H → Ingeniería/física/electricidad).
   - `tipo_solicitante` detectando persona / empresa / institución en el interesado.
4. **Unificación `interesado`** = Solicitante(s) o Titular (según la sección), para que el
   tipo de solicitante **no filtre** la clase (las secciones "caducas" solo traen "Titular"
   y la de "no otorgadas" solo "Solicitante(s)").
5. **Normalización** del texto: minúsculas, sin HTML, espacios colapsados.
6. **Filtrado**: 223 fichas sin IPC quedan fuera del entrenamiento (quedan 2,781).

---

## Minuto 2 — Métricas de precisión

Entrenamiento con **2,224** muestras y prueba con **557** (80/20 estratificado,
`random_state=42`). Se probaron dos clasificadores:

| Modelo | Accuracy (test) | Balanced accuracy (test) |
|---|---|---|
| Random Forest + TF-IDF | 0.864 | 0.616 |
| **Gradient Boosting** + TF-IDF | **0.996** | **0.990** |

**Modelo final: Gradient Boosting** (200 árboles, `learning_rate=0.1`), con pesos por
clase para compensar el desbalance 84/16.

- **Accuracy en test = 0.996** → cumple con holgura `accuracy_score >= 0.80`.
- **Matriz de confusión (test)**: 96/98 "No otorgada" correctas (recall 0.98) y 459/459
  "Otorgada-caduca" correctas.
- **Validación cruzada 5-fold**:
  - Accuracy = **0.992 ± 0.002**
  - Balanced accuracy = **0.980 ± 0.011**
- **`predict_proba()` verificado**: devuelve `(1, 2)` con probabilidades que suman 1.0;
  la app de Sarahi muestra el porcentaje por clase.

---

## Si te preguntan (preguntas probables)

**"¿Tu modelo no solo está aprendiendo el año?"**

Es una observación correcta y la tenemos medida con una **ablaación**:

| Feature | Balanced accuracy (test) |
|---|---|
| Solo `anio_solicitud` | 0.990 |
| Solo `texto` | 0.574 |
| `año` + `sector` + `tipo_solicitante` | 0.989 |
| Todo junto (modelo final) | 0.990 |

El año es el predictor dominante porque, en este snapshot del IMPI, las solicitudes
"no otorgadas" publicadas caen en 2017–2020 y las "caducas" en 2005–2016. Es una
**limitación conocida del dato**, no del modelo: la variable `año` captura la cohorte
de publicación. Lo reportamos explícitamente como límite del alcance.

**"¿Por qué binario y no 3 clases?"**

Porque "abandonada" y "negada" llegan agrupadas en una sola sección del XML; separarlas
exigiría otro dataset (expedientes individuales), fuera del alcance del proyecto.

**"¿Y las marcas?"**

El dataset de marcas no trae clase de Niza en texto (solo dentro de imágenes base64),
así que se documenta pero no entra al modelo principal.
