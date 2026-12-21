"""NDVI de un mes, típico de varios años, a partir de Sentinel-2 L2A (copia abierta de AWS, sin cuenta ni clave).

Cómo se calcula (igual que el ejemplo de PROBA-V de Brasil, pero con Sentinel-2):
1. Para cada año y el mes elegido se buscan las escenas Sentinel-2 L2A que tocan la zona (bucket público
   `sentinel-cogs`, colección `sentinel-s2-l2a-cogs` de Element 84 en AWS). Se descartan las muy nubladas.
2. En cada escena: NDVI = (B08 − B04) / (B08 + B04) con la reflectancia de superficie, solo en píxeles que la capa de
   clasificación de la escena (SCL) da como vegetación, suelo desnudo o agua (fuera nubes, sombras y cirros).
3. Compuesto del mes de ese año: el **mayor** NDVI de todas sus escenas (lo que deja fuera la nube que escapó al filtro).
4. NDVI del mes: la **mediana** de esos compuestos anuales (p. ej. de 2019 a 2025).

Todo se lee ya remuestreado a una rejilla UTM 19N (EPSG:32619) del tamaño de píxel pedido, usando las vistas
reducidas (overviews) de los COG, así que solo se descarga lo necesario. Los compuestos se guardan en `carpeta`.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from pyproj import Transformer

BUCKET = "https://sentinel-cogs.s3.us-west-2.amazonaws.com"
PREFIJO = "sentinel-s2-l2a-cogs"
EPSG = 32619
SCL_VALIDAS = (4, 5, 6)          # 4 vegetación, 5 suelo desnudo, 6 agua (fuera 0-3 y 7-11: sin datos, saturado, sombras, nubes, cirros, nieve)
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
UA = {"User-Agent": "ndvi-estacional-rd-colab/1.0"}
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2", GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_CONNECTTIMEOUT="20", VSI_CACHE="TRUE", GDAL_HTTP_MULTIRANGE="YES",
                GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES")

_LETRAS_COL = ("ABCDEFGH", "JKLMNPQR", "STUVWXYZ")
_LETRAS_FIL = "ABCDEFGHJKLMNPQRSTUV"
_BANDAS_LAT = "CDEFGHJKLMNPQRSTUVWX"


# ---------------------------------------------------------------------------------------------- teselas MGRS
def _tesela_mgrs(lon: float, lat: float, zona: int) -> str:
    """Código de la tesela Sentinel-2 (MGRS de 100 km), p. ej. '19QDA', del punto en la zona UTM dada."""
    e, n = Transformer.from_crs(4326, 32600 + zona, always_xy=True).transform(lon, lat)
    col = _LETRAS_COL[(zona - 1) % 3][int(e // 100000) - 1]
    fil = _LETRAS_FIL[(int(n // 100000) + (0 if zona % 2 else 5)) % 20]
    banda = _BANDAS_LAT[int((lat + 80) // 8)]
    return f"{zona}{banda}{col}{fil}"


def teselas(geom_utm) -> list[str]:
    """Teselas Sentinel-2 que cubren la geometría (en EPSG:32619). Cerca del borde de zona UTM se añaden también las
    de la zona vecina (las que no existan simplemente no devuelven escenas)."""
    from shapely.geometry import Point
    x0, y0, x1, y1 = geom_utm.bounds
    paso = 4000.0
    xs, ys = np.meshgrid(np.arange(x0, x1 + paso, paso), np.arange(y0, y1 + paso, paso))
    pts = [(x, y) for x, y in zip(xs.ravel(), ys.ravel()) if geom_utm.buffer(3000).contains(Point(x, y))]
    pts += list(geom_utm.exterior.coords) if geom_utm.geom_type == "Polygon" else \
        [c for g in getattr(geom_utm, "geoms", []) for c in g.exterior.coords]
    lon, lat = Transformer.from_crs(EPSG, 4326, always_xy=True).transform(*zip(*pts)) if pts else ([], [])
    out = set()
    for lo, la in zip(lon, lat):
        z = int((lo + 180) // 6) + 1
        out.add(_tesela_mgrs(lo, la, z))
        borde = -180 + 6 * (z - 1)
        if lo - borde < 0.25: out.add(_tesela_mgrs(lo, la, z - 1))
        if borde + 6 - lo < 0.25: out.add(_tesela_mgrs(lo, la, z + 1))
    return sorted(out)


# ---------------------------------------------------------------------------------------------- búsqueda de escenas
def _listar(prefijo: str) -> list[str]:
    """Subcarpetas (escenas) bajo un prefijo del bucket (ListObjectsV2, sin credenciales)."""
    out, token = [], None
    while True:
        p = {"list-type": "2", "prefix": prefijo, "delimiter": "/"}
        if token: p["continuation-token"] = token
        for k in range(4):
            try:
                r = requests.get(BUCKET + "/", params=p, timeout=60, headers=UA); r.raise_for_status(); break
            except Exception:  # noqa: BLE001
                if k == 3: raise
                time.sleep(2 * (k + 1))
        raiz = ET.fromstring(r.content)
        ns = {"s3": raiz.tag.split("}")[0].strip("{")}
        out += [e.text for e in raiz.findall("s3:CommonPrefixes/s3:Prefix", ns)]
        if raiz.findtext("s3:IsTruncated", default="false", namespaces=ns) != "true": return out
        token = raiz.findtext("s3:NextContinuationToken", namespaces=ns)


def escenas(tesela: str, anio: int, mes: int) -> list[str]:
    """Prefijos de las escenas de una tesela en un mes (si una escena se reprocesó, se queda la última versión)."""
    z, b, sq = tesela[:-3], tesela[-3], tesela[-2:]
    pref = f"{PREFIJO}/{z}/{b}/{sq}/{anio}/{mes}/"
    mejor = {}
    for p in _listar(pref):
        m = re.search(r"/(S2[ABCD])_(\w{5})_(\d{8})_(\d+)_L2A/$", p)
        if not m: continue
        clave = (m.group(1), m.group(3))
        if clave not in mejor or int(m.group(4)) > int(re.search(r"_(\d+)_L2A/$", mejor[clave]).group(1)): mejor[clave] = p
    return sorted(mejor.values())


def _metadatos(prefijo: str) -> dict | None:
    nombre = prefijo.rstrip("/").split("/")[-1]
    for k in range(3):
        try:
            r = requests.get(f"{BUCKET}/{prefijo}{nombre}.json", timeout=60, headers=UA); r.raise_for_status()
            d = r.json(); p = d["properties"]
            rb = (d["assets"].get("red", {}).get("raster:bands") or [{}])[0]
            return {"nubes": float(p.get("eo:cloud_cover", 100)), "sin_datos": float(p.get("s2:nodata_pixel_percentage", 0)),
                    "escala": float(rb.get("scale", 1e-4)), "offset": float(rb.get("offset", 0.0)), "fecha": p.get("datetime", "")[:10]}
        except Exception:  # noqa: BLE001
            time.sleep(2)
    return None


# ---------------------------------------------------------------------------------------------- lectura de una escena
def _nivel(res_nativa: float, res: float, n_ovr: int) -> int | None:
    """Nivel de vista reducida (overview) con píxel <= res (None = resolución completa). Las vistas van ×2, ×4, ×8…"""
    nivel = None
    for i in range(n_ovr):
        if res_nativa * 2 ** (i + 1) <= res + 1e-6: nivel = i
    return nivel


def _leer(url: str, rejilla: dict, res_nativa: float, metodo) -> np.ndarray | None:
    import rasterio
    from rasterio.vrt import WarpedVRT
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open("/vsicurl/" + url) as s0:
            n_ovr = len(s0.overviews(1))
        nivel = _nivel(res_nativa, rejilla["res"], n_ovr)
        kw = {} if nivel is None else {"overview_level": nivel}
        with rasterio.open("/vsicurl/" + url, **kw) as s:
            with WarpedVRT(s, crs=f"EPSG:{EPSG}", transform=rejilla["transform"], width=rejilla["ancho"],
                           height=rejilla["alto"], resampling=metodo, src_nodata=0, nodata=0) as v:
                return v.read(1)


def ndvi_escena(prefijo: str, meta: dict, rejilla: dict) -> np.ndarray | None:
    """NDVI de la escena en la rejilla (NaN donde no hay dato válido)."""
    from rasterio.enums import Resampling
    base = f"{BUCKET}/{prefijo}"
    try:
        scl = _leer(base + "SCL.tif", rejilla, 20.0, Resampling.nearest)
        ok = np.isin(scl, SCL_VALIDAS)
        if ok.mean() < 0.002: return None
        rojo = _leer(base + "B04.tif", rejilla, 10.0, Resampling.average).astype(np.float32)
        nir = _leer(base + "B08.tif", rejilla, 10.0, Resampling.average).astype(np.float32)
    except Exception as e:  # noqa: BLE001
        print(f"    (escena omitida {prefijo.rstrip('/').split('/')[-1]}: {type(e).__name__})")
        return None
    ok &= (rojo > 0) & (nir > 0)
    if not ok.any(): return None
    # Desde 2022 (línea base 04.00) ESA suma 1000 a los valores digitales. En esta copia de AWS ya viene quitado aunque los
    # metadatos sigan diciendo «offset −0,1» (el agua da ~200, no ~1200). Se resta solo si los datos lo traen de verdad.
    desplazamiento = 1000.0 if np.percentile(rojo[ok], 2) >= 1000 else 0.0
    rojo = (rojo - desplazamiento) * meta["escala"]
    nir = (nir - desplazamiento) * meta["escala"]
    ok &= (rojo > 0.003) & (nir > 0.003)
    with np.errstate(invalid="ignore", divide="ignore"):
        nd = (nir - rojo) / (nir + rojo)
    nd[~ok | ~np.isfinite(nd)] = np.nan
    return np.clip(nd, -1, 1)


# ---------------------------------------------------------------------------------------------- rejilla y compuesto
def rejilla_de(geom_utm, res: float, margen: float = 1500.0) -> dict:
    from rasterio.transform import from_origin
    x0, y0, x1, y1 = geom_utm.bounds
    x0 = math.floor((x0 - margen) / res) * res; y1 = math.ceil((y1 + margen) / res) * res
    ancho = int(math.ceil((x1 + margen - x0) / res)); alto = int(math.ceil((y1 - (y0 - margen)) / res))
    return {"res": float(res), "x0": x0, "y1": y1, "ancho": ancho, "alto": alto, "transform": from_origin(x0, y1, res, res)}


def ndvi_mes(geom_utm, mes: int, anios, res: float = 30.0, max_nubes: float = 70.0, carpeta="trabajo_ndvi",
             etiqueta: str = "zona", hilos: int = 8, avance=None) -> dict:
    """NDVI típico del mes: mediana, entre años, del máximo NDVI sin nubes del mes de cada año.

    Devuelve {"ndvi": array (alto, ancho) float32 con NaN, "anios_validos": array uint8, "rejilla": dict,
    "escenas": int, "anios": [..], "mes": mes}. `avance(fraccion, texto)` informa del progreso (opcional)."""
    anios = list(anios)
    rej = rejilla_de(geom_utm, res)
    carpeta = Path(carpeta); carpeta.mkdir(parents=True, exist_ok=True)
    cache = carpeta / f"ndvi_{etiqueta}_m{mes:02d}_{anios[0]}-{anios[-1]}_{int(res)}m_n{int(max_nubes)}.npz"
    if cache.exists():
        d = np.load(cache)
        if d["ndvi"].shape == (rej["alto"], rej["ancho"]):
            if avance: avance(1.0, f"{MESES[mes - 1]}: compuesto ya calculado (caché)")
            return {"ndvi": d["ndvi"], "anios_validos": d["anios_validos"], "rejilla": rej, "escenas": int(d["escenas"]),
                    "anios": anios, "mes": mes}
    ts = teselas(geom_utm)
    if avance: avance(0.0, f"{MESES[mes - 1]}: buscando escenas en {len(ts)} teselas ({', '.join(ts)})")
    lista = []
    with ThreadPoolExecutor(hilos) as ex:
        for (t, a), es in zip([(t, a) for a in anios for t in ts], ex.map(lambda ta: escenas(ta[0], ta[1], mes), [(t, a) for a in anios for t in ts])):
            lista += [(a, p) for p in es]
    with ThreadPoolExecutor(hilos) as ex:
        metas = list(ex.map(lambda ap: _metadatos(ap[1]), lista))
    usar = [(a, p, m) for (a, p), m in zip(lista, metas) if m and m["nubes"] <= max_nubes and m["sin_datos"] < 97]
    if avance: avance(0.05, f"{MESES[mes - 1]}: {len(usar)} escenas útiles de {len(lista)} (≤{max_nubes:.0f} % de nubes)")
    maximo = {a: np.full((rej["alto"], rej["ancho"]), np.nan, np.float32) for a in anios}
    hechas = 0
    with ThreadPoolExecutor(hilos) as ex:
        futuros = [(a, ex.submit(ndvi_escena, p, m, rej)) for a, p, m in usar]
        for a, f in futuros:
            nd = f.result(); hechas += 1
            if nd is not None:
                np.fmax(maximo[a], nd, out=maximo[a])
            if avance and (hechas % 3 == 0 or hechas == len(usar)):
                avance(0.05 + 0.95 * hechas / max(1, len(usar)), f"{MESES[mes - 1]}: escena {hechas} de {len(usar)}")
    pila = np.stack([maximo[a] for a in anios])
    validos = np.isfinite(pila).sum(0).astype(np.uint8)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ndvi = np.nanmedian(pila, axis=0).astype(np.float32)
    np.savez_compressed(cache, ndvi=ndvi, anios_validos=validos, escenas=len(usar))
    return {"ndvi": ndvi, "anios_validos": validos, "rejilla": rej, "escenas": len(usar), "anios": anios, "mes": mes}


def guardar_tif(res: dict, destino) -> str:
    """Guarda el NDVI del mes como GeoTIFF (EPSG:32619, float32, NaN sin dato)."""
    import rasterio
    r = res["rejilla"]
    with rasterio.open(destino, "w", driver="GTiff", width=r["ancho"], height=r["alto"], count=1, dtype="float32",
                       crs=f"EPSG:{EPSG}", transform=r["transform"], nodata=np.nan, compress="deflate") as d:
        d.write(res["ndvi"], 1)
        d.update_tags(mes=MESES[res["mes"] - 1], anios=f"{res['anios'][0]}-{res['anios'][-1]}",
                      metodo="mediana entre años del NDVI máximo sin nubes del mes (Sentinel-2 L2A)")
    return str(destino)
