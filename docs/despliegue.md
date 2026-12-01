# Guía de despliegue

Esta guía deja la app funcionando en **Streamlit Community Cloud** y verifica el
flujo completo. La app también corre en local con los mismos comandos.

## 0. Checklist antes de desplegar

- [ ] `models/model.pkl`, `models/label_encoder.pkl`, `models/metrics.json` están en
      el repositorio.
- [ ] `data/eda_patentes.csv` está en el repositorio.
- [ ] `requirements.txt` incluye `streamlit`, `groq`, `altair` y las versiones del
      núcleo.
- [ ] `runtime.txt` indica Python 3.12.
- [ ] `.streamlit/secrets.toml` **no** está en Git.
- [ ] La app corre en local sin excepciones.
- [ ] Tienes una clave de Groq válida.

Comprobación rápida:

```bash
git status --short
git check-ignore -v .streamlit/secrets.toml
python -m pytest -q
streamlit run app.py
```

## 1. Ejecutar en local

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# edita el archivo y coloca tu clave real

streamlit run app.py
```

Abre <http://localhost:8501>. Prueba:

1. Un ejemplo rápido y **Analizar viabilidad**.
2. La pestaña **Explorar Datos (IMPI)** y sus filtros.
3. La pestaña **Modelo y Métricas**.
4. La recomendación de Groq (el modelo activo aparece en el sidebar).

Si la app no encuentra la clave, la predicción funciona pero la sección de IA muestra
un aviso. Es el comportamiento esperado.

## 2. Subir a GitHub

El repositorio del equipo es:

```text
https://github.com/AlanGandD/final-proyecto-nube
```

Si trabajas en una copia:

```bash
git remote -v
git add app.py requirements.txt requirements-app.txt requirements-dev.txt runtime.txt
git add .streamlit/config.toml .streamlit/secrets.toml.example
git add data/eda_patentes.csv models/ docs/ tests/ README.md .gitignore
git commit -m "App Streamlit + Groq, documentación y preparación de despliegue"
git push origin main
```

> **Nunca** ejecutes `git add .streamlit/secrets.toml`. Está ignorado. Si ya se subió
> por error, elimínalo del historial y **rota la clave** en la consola de Groq.

Verifica que los artefactos estén versionados:

```bash
git ls-files models/ data/eda_patentes.csv
```

Deben aparecer `model.pkl`, `label_encoder.pkl`, `metrics.json` y el CSV. Los XML y
los CSV procesados no deben aparecer.

## 3. Crear la app en Streamlit Community Cloud

1. Entra a <https://share.streamlit.io> e inicia sesión con GitHub.
2. Pulsa **Create app** → **Deploy a public app from GitHub**.
3. Completa:
   - **Repository:** `AlanGandD/final-proyecto-nube`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL:** elige un subdominio, por ejemplo `patentepredict`
4. En **Advanced settings**:
   - **Python version:** 3.12 (coincide con `runtime.txt`).
   - **Secrets:** pega el contenido del paso 4.
5. Pulsa **Deploy**.

La primera instalación puede tardar varios minutos porque compila/instala
`scikit-learn`, `pandas` y `streamlit`.

## 4. Configurar los secretos

En el panel de la app:

**Settings → Secrets** (o **App settings → Secrets**) y pega:

```toml
GROQ_API_KEY = "gsk_tu_clave_aqui"
```

Guarda y pulsa **Reboot app**. Streamlit expone el valor como `st.secrets`; la app
también acepta la variable de entorno `GROQ_API_KEY`.

> No pongas la clave en `app.py`, en el README ni en un commit. Si la clave se
> comparte en el aula, considera rotarla al terminar la exposición.

## 5. Verificación posterior al despliegue

Haz una prueba de humo en la URL pública:

1. La página carga con el tema claro editorial y el sidebar inicia colapsado; al abrirlo muestra el estado de Groq.
2. El ejemplo **Caso 1 · Ingeniería (2015)** devuelve **Otorgada** con probabilidad
   alta.
3. El ejemplo **Caso 2 · Química (2018)** devuelve **No otorgada**.
4. La pestaña **Explorar Datos (IMPI)** muestra 3,004 solicitudes y los filtros
   responden.
5. La pestaña **Modelo y Métricas** muestra accuracy 99.6% y la matriz de confusión.
6. La recomendación de Groq aparece con el modelo activo y el botón de descarga JSON
   funciona.
7. Si Groq falla, la predicción sigue visible y aparece un aviso (no un crash).

## 6. Solución de problemas

| Síntoma | Causa probable | Solución |
|---|---|---|
| `ModuleNotFoundError: No module named 'streamlit'` | `requirements.txt` incompleto | Añade `streamlit`, `groq` y `altair`; reboot |
| `FileNotFoundError: models/model.pkl` | El `.pkl` no se subió (regla de `.gitignore`) | `git add -f models/model.pkl` o ajusta la excepción; commit y push |
| `InconsistentVersionWarning` al cargar el modelo | scikit-learn distinto al de entrenamiento | Usa las versiones exactas de `requirements.txt` (1.9.1) y Python 3.12 |
| `StreamlitSecretNotFoundError` | No hay secrets en Cloud | Añade `GROQ_API_KEY` en Settings → Secrets y reboot |
| Groq responde 401 | Clave inválida o revocada | Revisa la clave en <https://console.groq.com> |
| Groq responde 429 | Límite de tasa | Espera, cambia de modelo en el sidebar o usa el botón de reintento |
| El modelo elegido ya no existe | Groq retiró el modelo | La app consulta la lista cada hora y hace *fallback*; reboot si persiste |
| La app “duerme” | Plan gratuito de Streamlit Cloud | Entra a la URL para despertarla antes de la exposición |
| Error de memoria | Dependencias pesadas o dataset grande | La app solo usa ~1 MB de modelo y ~450 KB de CSV; verifica que no se descargue el XML |
| `use_container_width` warning | Streamlit antiguo | La app usa `width="stretch"`; instala Streamlit ≥ 1.50 |
| `server.enableCORS` warning | Configuración de desarrollo | Es informativo; no afecta la app |

### Ver logs

En Streamlit Cloud: **Manage app → Logs**. En local, la terminal donde ejecutaste
`streamlit run app.py`.

## 7. Actualizar la app

```bash
git pull
# cambios...
pytest -q
git add ...
git commit -m "Descripción del cambio"
git push origin main
```

Streamlit Cloud detecta el push y reinicia la app. Si cambias dependencias, usa
**Reboot app** para forzar la reinstalación.

## 8. Reentrenar el modelo (opcional)

Si el IMPI publica un snapshot nuevo:

```bash
python src/extraction.py --skip-marks
python src/modeling.py
pytest -q
git add models/model.pkl models/label_encoder.pkl models/metrics.json
git add models/onehot_encoder.pkl models/tfidf_vectorizer.pkl
git commit -m "Reentrenar con snapshot del IMPI"
git push origin main
```

Recuerda regenerar también `data/eda_patentes.csv` si cambian los conteos del
explorador.

## 9. Seguridad y buenas prácticas

- La clave de Groq es un secreto: no se versiona, no se imprime en logs y no se
  comparte en capturas.
- Si la clave se filtró, revócala y crea otra.
- El prompt trata el título y el resumen como contenido no confiable para reducir
  inyección de instrucciones.
- La app no recopila datos personales; solo usa título y resumen técnico.
- La recomendación de IA es orientación, no asesoría legal.
- El repositorio debe ser público para el plan gratuito de Streamlit Cloud; no
  incluyas información confidencial.

## 10. Alternativa: ejecución local para la exposición

Si el internet del aula falla:

```bash
source .venv/bin/activate
streamlit run app.py
```

La predicción, el explorador y la ficha del modelo funcionan sin internet. Solo la
recomendación de Groq requiere conexión. Ten a mano una captura de una recomendación
generada (por ejemplo `docs/img/prediccion.jpeg`) como respaldo.
