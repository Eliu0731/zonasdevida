# Zonas de vida de Holdridge – provincias de RD

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Eliu0731/zonasdevida/blob/main/zonasdevida_colab.ipynb)

Mapas por provincia de las **zonas de vida de Holdridge** de la República Dominicana sobre relieve Copernicus GLO-30, con los límites oficiales del IGN. Parte del proyecto [uso_cobertura](https://github.com/Eliu0731/uso_cobertura) (mismo diseño, panel y capas), pero la clasificación viene de una capa vectorial en lugar de la cobertura Esri.

Tres diseños:
- **Mapa con pastel** (`mapa_cobertura.py`): fondo blanco con sombra, gráfico «% del territorio», silueta y leyenda con km² por zona.
- **Póster** (`mapa_poster.py`): fondo crema, leyenda con % y km² (y la transición de cada zona), barra de escala y créditos; horizontal o vertical según la forma de la provincia.
- **3D con Blender** (`mapa_blender.py`): el mismo mapa renderizado con Cycles (sin las capas de rótulos todavía).

Junto a cada mapa se escriben un **GeoPackage** con las zonas recortadas a la provincia y un **CSV** con km² y % por zona (áreas exactas por intersección vectorial, no por conteo de píxeles). El panel de Colab **descarga solo la imagen JPG**; el GeoPackage y el CSV quedan en la carpeta `salidas_zonasdevida/` de la sesión.

## Uso
**Colab:** abre `zonasdevida_colab.ipynb` (botón de arriba) y ejecuta las celdas **1, 2 y 3** en orden. La celda 3 es el **panel para generar mapas** (`panel_zonas.mostrar()`), con su barra de progreso; da una lista con las 32 provincias, el tipo de mapa, el relieve (DEM), la calidad, y casillas de capas (pueblos, picos, montañas, ríos, huella construida). El 3D y el póster con relieve de Blender usan **siempre la GPU** cuando la sesión la tiene (no hay casilla que activar); por eso el cuaderno se abre con **GPU T4** desde el botón de arriba. Si la sesión no tiene GPU, se detienen antes de instalar Blender y explican cómo cambiar a T4 (Entorno de ejecución → Cambiar tipo de entorno → GPU T4); para seguir por CPU a propósito, marca «Permitir CPU» en el panel. Al renderizar, la salida muestra «Render de Blender con: GPU OPTIX (…)» o avisa si fue por CPU.

**Python:**
```python
import panel_zonas as pz
pz.generar_una("Pedernales", "poster", pueblos=6, picos=4)        # devuelve [imagen, .gpkg, _zonas.csv]
pz.generar_una("La Vega", "pastel", construida=True)
```
```python
from mapa_cobertura import generar
from mapa_poster import generar_poster
lim = dict(archivo="provincias.gpkg", campo="TOPONIMIA")
generar("Baoruco", limites=lim, pueblos=6, picos=4)
generar_poster("Baoruco", limites=lim, montanas=3)
```
**Terminal:** `python mapa_poster.py "Baoruco" --ign --pueblos 6 --picos 4`

Instalar dependencias: `pip install -r requirements.txt`. Blender se descarga con `mapa_blender.instalar_blender()` (~350 MB, una vez).

## La capa de zonas de vida
`datos/zonas_de_vida.gpkg` (EPSG:32619; 205 polígonos; campos `ZONAS`, `SIMBOLO`, `HECTARES`). Cada símbolo es una zona: **bs** bosque seco · **bh** húmedo · **bmh** muy húmedo · **bp** pluvial · **me** monte espinoso; **S** Subtropical · **MB** Montano Bajo · **M** Montano; `>` y `<` marcan transición hacia lo más húmedo o lo más seco. El catálogo (nombres, colores, orden) está en `zonas.py`; los colores van de lo seco (ocres) a lo pluvial (azules) en el piso Subtropical y en violetas para Montano Bajo y Montano.

Notas sobre los datos:
- Los 7 polígonos sin símbolo (el Lago Enriquillo y 6 lagunas; la de Oviedo coincide con el agua de Esri) forman la clase «Lagos y lagunas».
- El archivo trae «tansición» y «transicion» sin tilde en dos nombres; los mapas usan los nombres normalizados de `zonas.py` (el símbolo es la clave).
- Los huecos de la capa dentro de una provincia (costas, bordes) toman la zona más cercana en el mapa; las áreas del CSV y de la leyenda son solo de lo que la capa cubre.
- Para citar la fuente en los mapas: `import zonas; zonas.FUENTE = "…"` y `zonas.FUENTE_CORTA = "…"` (los créditos largo y corto).
- Los créditos de todos los mapas (pastel, póster y 3D) llevan fijo el autor **@elisaurysuárez** (`zonas.AUTOR`).

## NDVI en época de lluvias y época seca

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Eliu0731/zonasdevida/blob/main/ndvi_estacional_colab.ipynb)

Cuaderno aparte, `ndvi_estacional_colab.ipynb`, con su propio panel (`panel_ndvi.mostrar()`): una infografía por provincia con dos mapas de NDVI (un mes de lluvias y un mes seco), la media de la provincia, la escala en 8 clases y un gráfico de puntos con el NDVI medio de cada **zona de vida** (o de cada **municipio**) en los dos meses. Es la composición del ejemplo de Brasil con PROBA-V, hecha con Sentinel-2.

- **Datos:** Sentinel-2 L2A de la copia abierta de Element 84 en AWS (`sentinel-cogs`), sin cuenta ni clave (`ndvi_s2.py`). Solo se leen las vistas reducidas de los COG que hacen falta.
- **Método:** en cada escena, NDVI = (B08 − B04)/(B08 + B04) en los píxeles que la clasificación SCL da como vegetación, suelo o agua; el **mayor** NDVI del mes en cada año; y la **mediana** de esos valores entre años (por defecto 2019–2025).
- **Meses por defecto:** octubre (lluvias) y marzo (seca). Las normales de ONAMET 1971–2000 dividen el año en época húmeda (mayo–noviembre) y seca (diciembre–abril); en la costa norte las dos épocas llueven casi igual, así que allí conviene probar otros meses.
- **Comparación:** zonas de vida de `datos/zonas_de_vida.gpkg` (cada zona con sus transiciones) o municipios de `municipios.gpkg`; entran las que ocupan al menos el 1,5 % de la provincia.
- **Capas:** pueblos, picos (altura **leída del MDT** AWS Terrarium, nunca de GeoNames), montañas y ríos (`capas_ndvi.py`, `datos/rios_principales.gpkg`).
- **Salidas** en `salidas_ndvi/`: la imagen (JPG o PNG), un CSV con el NDVI de cada unidad y un GeoTIFF por mes.

```python
import mapa_ndvi as mn
mn.generar("Peravia", unidades="zonas", mes_lluvia=10, mes_seca=3, anios=range(2019, 2026), res=30, picos=3, rios=150)
```

## Capas opcionales
`pueblos`/`picos`/`montanas` = cuántos rótulos (GeoNames); `rios=True` (OpenStreetMap); `construida=True` (Overture Maps / OpenStreetMap). Se descargan una vez por provincia a `carpeta_datos` (`datos_capas/`); si una capa no está disponible el mapa sale sin ella y las capas activas se añaden a los créditos.

## Datos y licencias
- Zonas de vida: capa `datos/zonas_de_vida.gpkg` aportada por el autor del proyecto; añade aquí la cita y la licencia de la fuente original.
- NDVI: Sentinel-2 L2A (ESA, Copernicus), copia abierta de Element 84 en AWS.
- Relieve: Copernicus GLO-30; opcionalmente GEM-15 © Google (CC BY 4.0) o AWS Terrain Tiles (`dem="gem15"`/`"terrarium"`).
- Límites: IGN (`provincias.gpkg`, `municipios.gpkg`).
- Capas opcionales: GeoNames (CC BY 4.0), OpenStreetMap (ODbL), Overture Maps (ver la licencia de cada capa).
- Tipografía: Fira Sans y Liberation Serif (carpeta `fuentes/`, licencia OFL).
