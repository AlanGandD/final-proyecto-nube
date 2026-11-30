# Datos

Los archivos crudos **no se versionan** en GitHub porque pesan ~88 MB. Se descargan
automáticamente con `python src/extraction.py` desde el portal de datos abiertos del IMPI.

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

## Variables del modelo

- **X**: `texto` = título + resumen, en minúsculas y sin HTML.
- **y**: `sector`, derivado de la subclase IPC:
  - `A61` → **Salud**
  - otras `A` → **Alimentos/agro**
  - `C` → **Química/materiales**
  - `B`, `D`, `E`, `F`, `G`, `H` → **Ingeniería/física/electricidad**

Las patentes sin código IPC se conservan en el CSV limpio, pero se excluyen del
entrenamiento porque no tienen etiqueta.
