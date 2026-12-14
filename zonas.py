"""Zonas de vida de Holdridge de la República Dominicana: catálogo de clases, rasterización a la rejilla del mapa, áreas exactas por provincia y exportación.

La capa vectorial (datos/zonas_de_vida.gpkg, EPSG:32619) trae 205 polígonos con los campos ZONAS, SIMBOLO y HECTARES.
Cada símbolo es una zona: bs = bosque seco, bh = húmedo, bmh = muy húmedo, bp = pluvial, me = monte espinoso;
S = Subtropical, MB = Montano Bajo, M = Montano; «>» y «<» marcan la transición hacia una zona más húmeda o más seca. Los polígonos sin símbolo (Lago Enriquillo y 6 lagunas, p. ej. la de Oviedo) forman la clase «Lagos y lagunas»."""
import os
import numpy as np
from scipy import ndimage as ndi

AQUI = os.path.dirname(os.path.abspath(__file__))
ARCHIVO = os.path.join(AQUI, "datos", "zonas_de_vida.gpkg")
FUENTE = "Mapa de zonas de vida de Holdridge de la República Dominicana"   # texto de los créditos; se puede cambiar (zonas.FUENTE = "...")
FUENTE_CORTA = "Zonas de vida de Holdridge (RD)"                          # versión corta para la línea de créditos del mapa con pastel
AUTOR = "@elisaurysuárez"                                                  # autor en los créditos de todos los mapas si no se pasa otro (zonas.AUTOR = "...")
INSPIRACION = "Inspirado en Milos Popovic"                                # último elemento de los créditos de todos los mapas
EPSG = 32619

# código, símbolo, nombre, nota de transición, color. De lo seco (cálido) a lo pluvial (azul) en el piso Subtropical; violetas para Montano Bajo y Montano.
CATALOGO = [
    (1, "me-S", "Monte espinoso Subtropical", "", (214, 160, 100)),
    (2, "bs-S", "Bosque seco Subtropical", "", (240, 200, 80)),
    (3, "bs-S>", "Bosque seco Subtropical", "transición a bosque húmedo", (205, 210, 90)),
    (4, "bh-S<", "Bosque húmedo Subtropical", "transición a bosque seco", (160, 205, 95)),
    (5, "bh-S", "Bosque húmedo Subtropical", "", (90, 175, 80)),
    (6, "bh-S>", "Bosque húmedo Subtropical", "transición a bosque muy húmedo", (50, 150, 90)),
    (7, "bmh-S", "Bosque muy húmedo Subtropical", "", (30, 125, 110)),
    (8, "bmh-S>", "Bosque muy húmedo Subtropical", "transición a bosque pluvial", (30, 110, 145)),
    (9, "bp-S", "Bosque pluvial Subtropical", "", (35, 85, 165)),
    (10, "bh-MB<", "Bosque húmedo Montano Bajo", "transición a bosque seco", (215, 180, 195)),
    (11, "bh-MB", "Bosque húmedo Montano Bajo", "", (180, 140, 200)),
    (12, "bh-MB>", "Bosque húmedo Montano Bajo", "transición a bosque muy húmedo", (150, 120, 195)),
    (13, "bmh-MB", "Bosque muy húmedo Montano Bajo", "", (120, 100, 190)),
    (14, "bmh-MB>", "Bosque muy húmedo Montano Bajo", "transición a bosque pluvial", (95, 85, 175)),
    (15, "bp-MB", "Bosque pluvial Montano Bajo", "", (70, 70, 150)),
    (16, "bmh-M", "Bosque muy húmedo Montano", "", (150, 70, 140)),
    (17, "agua", "Lagos y lagunas", "", (120, 180, 225)),
]
COD = {s.upper(): c for c, s, *_ in CATALOGO}
SIMBOLO = {c: s for c, s, *_ in CATALOGO}
PAL = {c: col for c, _, _, _, col in CATALOGO}
BASE = {c: n for c, _, n, _, _ in CATALOGO}
SUB = {c: t for c, _, _, t, _ in CATALOGO}
NOMBRES = {c: (n + (f" ({t})" if t else "")) for c, _, n, t, _ in CATALOGO}      # nombre completo, con la transición entre paréntesis
PESOS = {c: (1.3 if c in (17, 9, 15, 16) else 1.0) for c in PAL}                   # al reducir resolución, lo pequeño (lago, pluvial, montano) gana un poco
PAL_POSTER = {c: tuple(int(round(0.78 * v + 0.22 * g)) for v, g in zip(col, (150, 140, 120))) for c, col in PAL.items()}   # versión apagada para el póster


def _leer(archivo=None):
    """(geometrías shapely, códigos) de la capa. Sin símbolo = lagos y lagunas (cuerpos de agua que el archivo no clasifica)."""
    import shapely
    from pyogrio import raw
    meta, _, geom, campos = raw.read(archivo or ARCHIVO, force_2d=True)
    nom = list(meta["fields"]); sim = campos[nom.index("SIMBOLO")]; zon = campos[nom.index("ZONAS")]
    g = shapely.make_valid(shapely.from_wkb(geom)); cods = []
    for s, z in zip(sim, zon):
        s = str(s).strip().upper() if s is not None and str(s).strip().lower() not in ("", "none", "nan") else ""
        cods.append(COD[s] if s in COD else 17)
    return g, np.array(cods)


def rasterizar(X0, Y1, W, H, RES, archivo=None):
    """Clase (1..17) de cada píxel de la rejilla; los huecos de la capa toman la clase más cercana."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    g, cods = _leer(archivo)
    formas = [(geo, int(c)) for geo, c in zip(g, cods) if c > 0 and geo is not None and not geo.is_empty]
    lc = rasterize(formas, out_shape=(H, W), transform=from_origin(X0, Y1, RES, RES), fill=0, dtype="uint8")
    vacio = lc == 0
    if vacio.any() and not vacio.all(): lc = lc[tuple(ndi.distance_transform_edt(vacio, return_distances=False, return_indices=True))]
    return lc


def recortar(prov_geom, archivo=None):
    """Zonas recortadas a la provincia: lista de (código, geometría) con una geometría por clase (EPSG:32619)."""
    import shapely
    from shapely.ops import unary_union
    g, cods = _leer(archivo); res = []
    idx = shapely.STRtree(g).query(prov_geom)
    for c in sorted(set(int(cods[i]) for i in idx if cods[i] > 0)):
        partes = [g[i].intersection(prov_geom) for i in idx if cods[i] == c]
        u = unary_union([p for p in partes if not p.is_empty])
        if not u.is_empty and u.area > 0: res.append((c, u))
    return res


def areas(D, archivo=None):
    """{código: km²} dentro de la provincia, exactos (intersección vectorial, no conteo de píxeles)."""
    import capas_cobertura as cc
    return {c: g.area / 1e6 for c, g in recortar(cc.geom_utm(D), archivo)}


def exportar(D, base, archivo=None):
    """Escribe <base>.gpkg (zonas recortadas, una fila por clase) y <base>_zonas.csv (km² y %). Devuelve las rutas."""
    import csv
    import geopandas as gpd
    import capas_cobertura as cc
    zs = recortar(cc.geom_utm(D), archivo); tot = sum(g.area for _, g in zs) / 1e6 or 1.0
    filas = [dict(simbolo=SIMBOLO[c], zona=BASE[c], transicion=SUB[c], km2=round(g.area / 1e6, 3), pct=round(100 * g.area / 1e6 / tot, 3), geometry=g) for c, g in zs]
    filas.sort(key=lambda f: -f["km2"])
    gpd.GeoDataFrame(filas, geometry="geometry", crs=EPSG).to_file(base + ".gpkg", driver="GPKG", layer="zonas_de_vida")
    with open(base + "_zonas.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["simbolo", "zona", "transicion", "km2", "pct"])
        for f in filas: w.writerow([f["simbolo"], f["zona"], f["transicion"], f["km2"], f["pct"]])
    return base + ".gpkg", base + "_zonas.csv"
