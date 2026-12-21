"""Capas de los mapas de NDVI: MDT (AWS Terrarium), pueblos, picos y montañas (GeoNames) y ríos principales.
(Copia de capas_clima.py del repositorio clima_pronostico, para que las capas se vean igual en todos los mapas.)

- MDT: teselas AWS Terrarium (SRTM). Dan la altura de los picos (zoom 12, ~35 m): la cumbre es lo más alto del MDT
  a menos de 1 km del punto de GeoNames.
- Pueblos, picos y montañas: GeoNames (DO.txt). De GeoNames salen SOLO nombres y posiciones; nunca sus alturas.
- Ríos: red derivada del relieve SRTM (la misma de hidrologia_3D), recortada al país, en datos/rios_principales.gpkg.

Cada capa es opcional: si falla una descarga, el mapa sale sin esa capa y se avisa.
"""
from __future__ import annotations

import csv
import io
import math
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from pyproj import Transformer

AQUI = Path(__file__).resolve().parent
RIOS_REPO = AQUI / "datos" / "rios_principales.gpkg"
GEONAMES_URL = "https://download.geonames.org/export/dump/DO.zip"
TERRARIUM = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
NATURAL_EARTH_URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
                     "master/geojson/ne_110m_admin_0_countries.geojson")
UA = {"User-Agent": "ndvi-estacional-rd-colab/1.0"}

# Las tres ciudades del video original (si no se eligen pueblos de GeoNames).
CIUDADES_VIDEO = [("Santo Domingo", 18.4861, -69.9312), ("Santiago", 19.4517, -70.6970), ("Punta Cana", 18.5601, -68.3725)]

# Picos que GeoNames llama distinto: nombre en GeoNames -> nombre en el mapa (igual que en hidrologia_3D).
PICOS_CORREGIDOS = {"Monte Siete Picos": "Loma Siete Picos"}
# Picos que van primero aunque el MDT dé un vecino unos metros más alto (La Pelona está a 2 km del Duarte).
PICOS_PRIMERO = ("Pico Duarte",)

_TO_UTM = Transformer.from_crs(4326, 32619, always_xy=True)
_TO_LL = Transformer.from_crs(32619, 4326, always_xy=True)


# ---------------------------------------------------------------------------------------------- MDT Terrarium
def _tile_xy(lon, lat, z):
    n = 2 ** z
    x = (np.asarray(lon) + 180.0) / 360.0 * n
    y = (1.0 - np.arcsinh(np.tan(np.radians(lat))) / math.pi) / 2.0 * n
    return x, y


def _tesela(z: int, x: int, y: int, carpeta: Path) -> np.ndarray:
    from PIL import Image
    f = Path(carpeta) / "terrarium" / f"{z}_{x}_{y}.png"
    if not f.exists():
        err = None
        for k in range(4):
            try:
                r = requests.get(TERRARIUM.format(z=z, x=x, y=y), timeout=60, headers=UA)
                r.raise_for_status()
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(r.content)
                break
            except Exception as e:  # noqa: BLE001
                err = e
        else:
            raise err
    a = np.asarray(Image.open(f).convert("RGB"), np.float32)
    return a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768


def muestrear_mdt(lon: np.ndarray, lat: np.ndarray, z: int, carpeta: Path) -> np.ndarray:
    """Altura del MDT (m) en cada punto (vecino más cercano en el zoom z)."""
    lon = np.asarray(lon, float).ravel()
    lat = np.asarray(lat, float).ravel()
    fx, fy = _tile_xy(lon, lat, z)
    tx, ty = np.floor(fx).astype(int), np.floor(fy).astype(int)
    px = np.clip(((fx - tx) * 256).astype(int), 0, 255)
    py = np.clip(((fy - ty) * 256).astype(int), 0, 255)
    out = np.full(lon.shape, np.nan, np.float32)
    claves = sorted(set(zip(tx.tolist(), ty.tolist())))
    with ThreadPoolExecutor(8) as ex:
        teselas = dict(zip(claves, ex.map(lambda k: _tesela(z, k[0], k[1], carpeta), claves)))
    for (x, y), a in teselas.items():
        m = (tx == x) & (ty == y)
        out[m] = a[py[m], px[m]]
    return out


def mdt_malla(X: np.ndarray, Y: np.ndarray, carpeta: Path, sub: int = 4) -> np.ndarray:
    """Altura media del MDT en cada celda de la malla UTM (promedio de sub×sub muestras, zoom 9 ≈ 290 m)."""
    paso = X[0, 1] - X[0, 0]
    off = (np.arange(sub) + 0.5) / sub * paso - paso / 2
    ox, oy = np.meshgrid(off, off)
    xs = (X[..., None, None] + ox).ravel()
    ys = (Y[..., None, None] + oy).ravel()
    lon, lat = _TO_LL.transform(xs, ys)
    z = muestrear_mdt(lon, lat, 9, carpeta).reshape(*X.shape, sub * sub)
    return np.nanmean(np.maximum(z, 0.0), axis=-1)


def cumbre(lon: float, lat: float, carpeta: Path, radio: float = 1000.0, z: int = 12):
    """(altura, lon, lat) de lo más alto del MDT a menos de `radio` m del punto."""
    x0, y0 = _TO_UTM.transform(lon, lat)
    paso = 30.0
    d = np.arange(-radio, radio + paso, paso)
    dx, dy = np.meshgrid(d, d)
    dentro = dx * dx + dy * dy <= radio * radio
    xs, ys = x0 + dx[dentro], y0 + dy[dentro]
    lo, la = _TO_LL.transform(xs, ys)
    h = muestrear_mdt(lo, la, z, carpeta)
    if not np.isfinite(h).any():
        return None
    i = int(np.nanargmax(h))
    return float(h[i]), float(lo[i]), float(la[i])


# ---------------------------------------------------------------------------------------------- GeoNames
def _geonames(carpeta: Path) -> list[list[str]]:
    carpeta = Path(carpeta)
    f = carpeta / "DO.txt"
    if not f.exists():
        r = requests.get(GEONAMES_URL, timeout=120, headers=UA)
        r.raise_for_status()
        carpeta.mkdir(parents=True, exist_ok=True)
        f.write_bytes(zipfile.ZipFile(io.BytesIO(r.content)).read("DO.txt"))
    with open(f, encoding="utf-8") as fh:
        return [r for r in csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) > 16]


def _separados(cands, n, sep_m, geom=None):
    """De los candidatos (dicts con x, y; del mejor al peor), hasta n separados al menos sep_m (y dentro de geom)."""
    sel = []
    for c in cands:
        if geom is not None:
            from shapely.geometry import Point
            if not geom.contains(Point(c["x"], c["y"])):
                continue
        if all(math.hypot(c["x"] - s["x"], c["y"] - s["y"]) > sep_m for s in sel):
            sel.append(c)
        if len(sel) >= n:
            break
    return sel


def _filas(carpeta, cond):
    out = []
    for r in _geonames(carpeta):
        if cond(r):
            lon, lat = float(r[5]), float(r[4])
            x, y = _TO_UTM.transform(lon, lat)
            out.append({"nombre": r[1], "fcode": r[7], "pob": int(r[14] or 0), "lon": lon, "lat": lat, "x": x, "y": y})
    return out


def pueblos(n: int, carpeta: Path, geom) -> list[dict]:
    """Hasta n poblados de GeoNames, los de más población primero (las capitales provinciales antes)."""
    if n <= 0:
        return []
    try:
        c = _filas(carpeta, lambda r: r[6] == "P")
        c.sort(key=lambda d: (d["fcode"] not in ("PPLC", "PPLA"), -d["pob"]))
        return _separados(c, n, 25000 if n <= 6 else 15000, geom)
    except Exception as e:  # noqa: BLE001
        print("  (pueblos no disponibles:", repr(e)[:100], ")")
        return []


def ciudades_video() -> list[dict]:
    out = []
    for nombre, lat, lon in CIUDADES_VIDEO:
        x, y = _TO_UTM.transform(lon, lat)
        out.append({"nombre": nombre, "lon": lon, "lat": lat, "x": x, "y": y})
    return out


def picos(n: int, carpeta: Path, geom, candidatos: int = 30) -> list[dict]:
    """Hasta n picos con su altura del MDT. Se ordenan primero con el MDT de zoom 9 y luego se afina la cumbre de los
    mejores con el zoom 12 (a menos de 1 km del punto de GeoNames; el triángulo va en esa cumbre)."""
    if n <= 0:
        return []
    try:
        c = _filas(carpeta, lambda r: r[7] in ("PK", "MT", "HLL"))
        if not c:
            return []
        h9 = muestrear_mdt([d["lon"] for d in c], [d["lat"] for d in c], 9, carpeta)
        for d, h in zip(c, h9):
            d["h9"] = float(h) if np.isfinite(h) else -1.0
        c.sort(key=lambda d: -d["h9"])
        out = []
        for d in c[:candidatos]:
            cu = cumbre(d["lon"], d["lat"], carpeta)
            if not cu:
                continue
            h, lo, la = cu
            x, y = _TO_UTM.transform(lo, la)
            out.append({"nombre": PICOS_CORREGIDOS.get(d["nombre"], d["nombre"]), "altura": h,
                        "lon": lo, "lat": la, "x": x, "y": y})
        out.sort(key=lambda d: (d["nombre"] not in PICOS_PRIMERO, -d["altura"]))
        return _separados(out, n, 15000, geom.buffer(300) if geom is not None else None)
    except Exception as e:  # noqa: BLE001
        print("  (picos no disponibles:", repr(e)[:100], ")")
        return []


def montanas(n: int, carpeta: Path, geom) -> list[dict]:
    """Hasta n cordilleras y sierras con nombre (GeoNames 'MTS')."""
    if n <= 0:
        return []
    try:
        c = _filas(carpeta, lambda r: r[7] == "MTS")
        prioridad = ("Cordillera", "Sierra")
        c.sort(key=lambda d: (not d["nombre"].startswith(prioridad), -d["pob"], d["nombre"]))
        return _separados(c, n, 30000, geom)
    except Exception as e:  # noqa: BLE001
        print("  (montañas no disponibles:", repr(e)[:100], ")")
        return []


def rios(min_cuenca_km2: float | None):
    """Líneas de los ríos con cuenca >= min_cuenca_km2 (GeoSeries en UTM 19N), o None."""
    if not min_cuenca_km2:
        return None
    try:
        import geopandas as gpd
        d = gpd.read_file(RIOS_REPO, layer="rios")
        return d[d["cuenca_km2"] >= min_cuenca_km2]
    except Exception as e:  # noqa: BLE001
        print("  (ríos no disponibles:", repr(e)[:100], ")")
        return None


def mundo(carpeta: Path):
    """Natural Earth 1:110m para el localizador del Caribe (opcional)."""
    import geopandas as gpd
    carpeta = Path(carpeta)
    f = carpeta / "ne_110m_admin_0_countries.geojson"
    if not f.exists():
        try:
            r = requests.get(NATURAL_EARTH_URL, timeout=120, headers=UA)
            r.raise_for_status()
            if not r.content.lstrip().startswith(b"{"):
                raise ValueError("no es GeoJSON")
            carpeta.mkdir(parents=True, exist_ok=True)
            f.write_bytes(r.content)
        except Exception as e:  # noqa: BLE001
            print("  (sin localizador del Caribe:", repr(e)[:100], ")")
            return None
    return gpd.read_file(f)
