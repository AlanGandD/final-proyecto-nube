# Datos

Los archivos crudos **no se versionan** en GitHub porque pesan ~88 MB. Se descargan
automáticamente con `python src/extraction.py` desde el portal de datos abiertos del
IMPI.

## Fuentes

| Archivo | URL | Tamaño aprox. | Contenido |
|---|---|---|---|
| `PatentesLibres.xml` | https://datosabiertos.impi.gob.mx/Descargas/PatentesLibres.xml | 7.4 MB | Patentes de dominio público y solicitudes de uso libre |
| `SignosDistintivos.xml` | https://datosabiertos.impi.gob.mx/Descargas/SignosDistintivos.xml | 81 MB | Solicitudes de registro de marcas |

> El portal histórico de `datos.gob.mx` está protegido por Akamai y devuelve HTTP 403
> desde algunos entornos. El portal del IMPI sí permite la descarga directa.

## Salidas de la limpieza

- `processed/patentes_limpias.csv`: una fila por patente con título, resumen, texto
  unificado, código IPC, área tecnológica y datos del solicitante/titular.
- `processed/marcas_limpias.csv`: una fila por solicitud de marca con denominación,
  tipo de marca, tipo de solicitud, fecha y solicitante.
- `processed/resumen.json`: conteos por sección, área tecnológica y tipo de marca.

## Dataset compacto versionado

`data/eda_patentes.csv` es un extracto de **3,004 filas** con las variables que usa la
app (año, sector, tipo de solicitante, estado, sección, IPC y título recortado). Se
versiona para que Streamlit Cloud no tenga que descargar el XML de 7.4 MB ni ejecutar
la limpieza al arrancar.

## Variables del modelo

- **X**: `anio_solicitud` (numérica), `sector` (categórica, derivada de la subclase
  IPC), `tipo_solicitante` (categórica) y `texto` (título + resumen en minúsculas y
  sin HTML).
- **y**: `estado`, consolidado de la sección del XML:
  - **Otorgada-caduca**: patentes otorgadas que caducaron por falta de pago o término
    de vigencia (2,517 en el dataset completo).
  - **No otorgada**: solicitudes abandonadas, desistidas, desechadas, retiradas o
    negadas (487).

Las 223 fichas sin código IPC se conservan en el CSV limpio, pero se excluyen del
entrenamiento porque no tienen `sector`. El modelo usa 2,781 muestras.

## Regenerar

```bash
python src/extraction.py --skip-marks   # solo patentes (más rápido)
python src/extraction.py                # patentes + marcas
python src/extraction.py --force-download
```

Después de regenerar, si cambian los conteos, actualiza `data/eda_patentes.csv` con
el mismo esquema de columnas para que el explorador de la app siga coincidiendo.
