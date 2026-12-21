"""Infografía de NDVI en época de lluvias y época seca para una provincia de RD (o varias unidas con «+»).

Composición (la del ejemplo de Brasil con PROBA-V): título que resume el resultado, subtítulo con el método, dos mapas
lado a lado (mes de lluvias y mes seco) con la media de la provincia, escala de NDVI en 8 clases y un gráfico de puntos
con el NDVI medio de cada unidad (zonas de vida de Holdridge o municipios) en cada mes. Abajo, notas y fuentes.

    import mapa_ndvi as mn
    mn.generar("Peravia", unidades="zonas", mes_lluvia=10, mes_seca=3, anios=range(2019, 2026), res=30)

Salidas en `salida`: la imagen (JPG o PNG), un CSV con el NDVI de cada unidad y un GeoTIFF por mes.
"""
from __future__ import annotations

import math
import os
import re
import unicodedata
from pathlib import Path

import numpy as np

import ndvi_s2 as ns

AQUI = Path(__file__).resolve().parent
AUTOR = "@elisaurysuárez"
FUENTES_DIR = AQUI / "fuentes"
MESES = ns.MESES
LLUVIAS = range(5, 12)        # mayo a noviembre: época de lluvias en las normales de ONAMET (diciembre a abril, seca)

# 8 clases como el ejemplo: < 0,2 · 0,2–0,3 · … · 0,7–0,8 · > 0,8
CORTES = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
COLORES = ["#f7fcf5", "#e0f2d9", "#c3e5bb", "#9fd393", "#74bb6c", "#48994a", "#246f2f", "#0b4520"]
VERDE = "#2a7a32"
OCRE = "#c98a2b"
TINTA = "#1c1c1c"
GRIS = "#6b6b6b"


# ---------------------------------------------------------------------------------------------- utilidades
def _sin_tildes(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn").upper().strip()


def _bonito(t: str) -> str:
    """'SAN PEDRO DE MACORIS' -> 'San Pedro de Macorís'."""
    t = " ".join(w.capitalize() if w.lower() not in ("de", "del", "la", "las", "los", "y") or i == 0 else w.lower()
                 for i, w in enumerate(t.lower().split()))
    for a, b in (("Macoris", "Macorís"), ("Rodriguez", "Rodríguez"), ("Sanchez", "Sánchez"), ("Ramirez", "Ramírez")):
        t = t.replace(a, b)
    return t


def coma(v: float, dec: int = 2) -> str:
    return f"{v:.{dec}f}".replace(".", ",")


def _fuentes():
    import matplotlib.font_manager as fm
    for f in FUENTES_DIR.glob("FiraSans-*.ttf"):
        try: fm.fontManager.addfont(str(f))
        except Exception: pass  # noqa: BLE001
    return "Fira Sans"


def provincias_lista() -> list[str]:
    import geopandas as gpd
    p = gpd.read_file(AQUI / "provincias.gpkg")
    return sorted(_bonito(t) for t in p["TOPONIMIA"])


def provincia(nombre: str):
    """(geometría EPSG:32619, nombre para mostrar, códigos PROV, etiqueta para archivos). Acepta «Azua + Peravia»."""
    import geopandas as gpd
    from shapely.ops import unary_union
    p = gpd.read_file(AQUI / "provincias.gpkg")
    clave = {_sin_tildes(t): i for i, t in enumerate(p["TOPONIMIA"])}
    partes = [s.strip() for s in nombre.split("+") if s.strip()]
    idx = []
    for s in partes:
        k = _sin_tildes(s)
        if k not in clave:
            raise ValueError(f"No encuentro la provincia «{s}». Revisa la ortografía (p. ej. «Monseñor Nouel»).")
        idx.append(clave[k])
    sel = p.iloc[idx]
    geom = unary_union([g.buffer(0) for g in sel.geometry])
    mostrar = " y ".join([", ".join(_bonito(t) for t in sel["TOPONIMIA"][:-1])] + [_bonito(sel["TOPONIMIA"].iloc[-1])]) \
        if len(sel) > 1 else _bonito(sel["TOPONIMIA"].iloc[0])
    etiqueta = re.sub(r"[^a-z0-9]+", "_", _sin_tildes("_".join(partes)).lower()).strip("_")
    return geom, mostrar, [str(c) for c in sel["PROV"]], etiqueta


# ---------------------------------------------------------------------------------------------- unidades de comparación
def _corto_zona(nombre: str) -> str:
    t = nombre.replace(" Subtropical", "").replace(" Montano Bajo", " montano bajo").replace(" Montano", " montano")
    return t


def unidades_zonas(geom):
    """[(nombre, nombre corto para el mapa, geometría)] de las zonas de vida dentro de la provincia, uniendo cada zona
    con sus transiciones (p. ej. bh-S, bh-S< y bh-S> = «Bosque húmedo Subtropical»). Sin lagos y lagunas."""
    import zonas
    from shapely.ops import unary_union
    grupos = {}
    for c, g in zonas.recortar(geom):
        if c == 17: continue
        grupos.setdefault(zonas.BASE[c], []).append(g)
    return [(n, _corto_zona(n), unary_union(gs)) for n, gs in grupos.items()]


def unidades_municipios(geom, provs):
    import geopandas as gpd
    m = gpd.read_file(AQUI / "municipios.gpkg")
    m = m[m["PROV"].astype(str).isin(provs)]
    out = []
    for n, g in zip(m["TOPO2"], m.geometry):
        g = g.buffer(0).intersection(geom)
        n = re.sub(r" (De|Del|La|Las|Los|El|Y) ", lambda m: " " + m.group(1).lower() + " ", str(n))
        if not g.is_empty: out.append((n, n, g))
    return out


def _mascara(g, rej):
    from rasterio.features import rasterize
    return rasterize([(g, 1)], out_shape=(rej["alto"], rej["ancho"]), transform=rej["transform"], fill=0, dtype="uint8").astype(bool)


def estadisticas(unidades, nd_ll, nd_se, rej, geom, min_pct=1.5):
    """NDVI medio de cada unidad en cada mes. Se quedan las que ocupan al menos min_pct % de la provincia."""
    total = geom.area
    filas = []
    for nombre, corto, g in unidades:
        pct = 100 * g.area / total
        if pct < min_pct: continue
        m = _mascara(g, rej)
        a, b = nd_ll[m], nd_se[m]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if a.size < 30 or b.size < 30: continue
        filas.append({"unidad": nombre, "corto": corto, "geom": g, "pct": pct, "km2": g.area / 1e6,
                      "ndvi_lluvia": float(a.mean()), "ndvi_seca": float(b.mean())})
    filas.sort(key=lambda f: f["ndvi_seca"])
    return filas


def titulo_auto(filas, tipo):
    """Resumen en una frase: qué unidad pierde más verde en la seca y cuál casi no cambia."""
    if not filas: return "El verde de la vegetación en la época de lluvias y en la seca"
    art = (lambda n: "del " + n[0].lower() + n[1:]) if tipo == "zonas" else \
        (lambda n: ("del " + n) if n.startswith("Distrito") else ("de " + n))
    dif = [(f["ndvi_lluvia"] - f["ndvi_seca"], f) for f in filas]
    mas = max(dif, key=lambda d: d[0]); menos = min(dif, key=lambda d: d[0])
    if mas[0] < 0.04:
        return "En la seca, el verde casi no cambia en toda la provincia"
    a = f"En la seca, el verde {art(_corto_zona(mas[1]['unidad']) if tipo == 'zonas' else mas[1]['unidad'])} baja de {coma(mas[1]['ndvi_lluvia'])} a {coma(mas[1]['ndvi_seca'])}"
    if menos[1] is mas[1] or len(filas) < 2: return a
    nb = _corto_zona(menos[1]["unidad"]) if tipo == "zonas" else menos[1]["unidad"]
    if menos[0] < 0.04: b = f"el {art(nb)} casi no cambia"
    else: b = f"el {art(nb)} baja menos, de {coma(menos[1]['ndvi_lluvia'])} a {coma(menos[1]['ndvi_seca'])}"
    return f"{a}; {b}"


# ---------------------------------------------------------------------------------------------- dibujo
def _cmap():
    from matplotlib.colors import BoundaryNorm, ListedColormap
    cm = ListedColormap(COLORES); cm.set_bad((1, 1, 1, 0))
    return cm, BoundaryNorm([-1.0] + CORTES + [1.0], cm.N)


def _halo(ancho=3):
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=ancho, foreground="white")]


def _dibujar_geom(ax, g, **kw):
    from shapely.geometry import MultiPolygon, Polygon
    polys = [g] if isinstance(g, Polygon) else list(getattr(g, "geoms", []))
    for p in polys:
        if not isinstance(p, Polygon): continue
        for anillo in [p.exterior] + list(p.interiors):
            x, y = anillo.xy; ax.plot(x, y, **kw)


def _rotulos_unidades(ax, filas, geom, fs, familia):
    """Nombre de cada unidad (las que ocupan al menos 4 %) en el punto interior de su parte más grande."""
    import textwrap
    for f in filas:
        if f["pct"] < 4: continue
        g = f["geom"]
        parte = max(getattr(g, "geoms", [g]), key=lambda p: p.area)
        pt = parte.representative_point()
        t = "\n".join(textwrap.wrap(f["corto"], 16))
        ax.text(pt.x, pt.y, t, ha="center", va="center", fontsize=fs, fontweight="medium", color=TINTA,
                family=familia, path_effects=_halo(fs * 0.28), zorder=8, linespacing=0.95)


def _capas(ax, K, fs, familia, geom):
    import matplotlib.patheffects as pe
    if K.get("rios") is not None and len(K["rios"]):
        for g, area in zip(K["rios"].geometry, K["rios"]["cuenca_km2"]):
            g = g.intersection(geom)
            if g.is_empty: continue
            lw = 0.5 + 1.3 * min(1.0, math.log10(max(area, 150) / 150) / 1.6)
            for ln in getattr(g, "geoms", [g]):
                if ln.geom_type != "LineString": continue
                x, y = ln.xy; ax.plot(x, y, color="#2f7fc1", lw=lw, solid_capstyle="round", zorder=5, alpha=0.9)
    for m in K.get("montanas") or []:
        ax.text(m["x"], m["y"], " ".join(m["nombre"].upper()), ha="center", va="center", fontsize=fs * 0.8, color="#555555",
                family=familia, path_effects=_halo(2.5), zorder=7)
    for p in K.get("pueblos") or []:
        ax.plot(p["x"], p["y"], "o", ms=fs * 0.45, mfc=TINTA, mec="white", mew=1.0, zorder=9)
        ax.annotate(p["nombre"], (p["x"], p["y"]), xytext=(fs * 0.45, 0), textcoords="offset points", va="center",
                    fontsize=fs * 0.85, color=TINTA, family=familia, path_effects=_halo(2.5), zorder=9)
    for p in K.get("picos") or []:
        ax.plot(p["x"], p["y"], "^", ms=fs * 0.6, mfc=TINTA, mec="white", mew=1.0, zorder=9)
        ax.annotate(f"{p['nombre']} · {p['altura']:,.0f} m".replace(",", " "), (p["x"], p["y"]), xytext=(fs * 0.5, 0),
                    textcoords="offset points", va="center", fontsize=fs * 0.8, color=TINTA, family=familia,
                    path_effects=_halo(2.5), zorder=9)


def _esquina_libre(mascara, rej, caja):
    """Esquina del mapa (x, y, va, ha en coordenadas de ejes) con menos provincia debajo, para el texto de la media."""
    x0, y0, x1, y1 = caja
    r = rej["res"]
    def frac(fx0, fy0, fx1, fy1):
        c0 = int(((x0 + fx0 * (x1 - x0)) - rej["x0"]) / r); c1 = int(((x0 + fx1 * (x1 - x0)) - rej["x0"]) / r)
        f0 = int((rej["y1"] - (y0 + fy1 * (y1 - y0))) / r); f1 = int((rej["y1"] - (y0 + fy0 * (y1 - y0))) / r)
        sub = mascara[max(0, f0):max(0, f1), max(0, c0):max(0, c1)]
        return sub.mean() if sub.size else 0.0
    cands = [((0.0, 0.02, "bottom", "left"), frac(0, 0, 0.3, 0.14)), ((0.0, 0.98, "top", "left"), frac(0, 0.86, 0.3, 1)),
             ((1.0, 0.02, "bottom", "right"), frac(0.7, 0, 1, 0.14)), ((1.0, 0.98, "top", "right"), frac(0.7, 0.86, 1, 1))]
    return min(cands, key=lambda c: c[1])[0]


def dibujar(prov_nombre, geom, rej, nd_ll, nd_se, mes_ll, mes_se, anios, filas, tipo, n_escenas, res,
            destino, titulo=None, subtitulo=None, autor=AUTOR, capas=None, rotulos=True, fondo="white", dpi=200):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    familia = _fuentes()
    cm, norm = _cmap()
    mascara = _mascara(geom, rej)
    A = np.where(mascara, nd_ll, np.nan); B = np.where(mascara, nd_se, np.nan)
    media_ll, media_se = float(np.nanmean(A)), float(np.nanmean(B))

    x0, y0, x1, y1 = geom.buffer(800).bounds
    asp = (y1 - y0) / (x1 - x0)
    W = 20.0                                   # pulgadas (a 200 ppp: 4000 px de ancho)
    mL, mR = 0.8, 0.8
    gap = 0.9
    map_w = (W - mL - mR - gap) / 2
    map_h = map_w * asp
    if map_h > 9.5:                            # provincias altas: no más de 9,5 pulgadas de mapa
        map_h = 9.5; map_w = map_h / asp
    n_f = len(filas)
    import textwrap as _tw
    n_tit = 1 if len(titulo or titulo_auto(filas, tipo)) <= 88 else 2
    alto_cab = 2.2 + 0.52 * (n_tit - 1); alto_subt = 0.55; alto_barra = 1.25; alto_puntos = 1.0 + 0.47 * max(1, n_f); alto_pie = 1.1
    H = alto_cab + alto_subt + map_h + alto_barra + alto_puntos + alto_pie
    fig = plt.figure(figsize=(W, H), facecolor=fondo)
    Y = lambda y_in: 1 - y_in / H                # de pulgadas desde arriba a fracción de la figura
    fx = lambda x_in: x_in / W

    tit = titulo or titulo_auto(filas, tipo)
    sub = subtitulo or (f"Verdor de la vegetación (NDVI) visto por Sentinel-2 en {prov_nombre}: mayor valor del mes sin nubes, "
                        f"mediana de {anios[0]} a {anios[-1]}, píxeles de {int(res)} m.")
    import textwrap
    lineas = textwrap.wrap(tit, 88)
    if len(lineas) > 1 and "; " in tit and len(tit.split("; ")[0]) <= 88:
        a, b = tit.split("; ", 1); lineas = [a + ";", b]
    fig.text(fx(mL), Y(0.3), "\n".join(lineas), fontsize=27, fontweight="medium", color=TINTA, family=familia, va="top",
             linespacing=1.15)
    fig.text(fx(mL), Y(0.3 + 0.52 * len(lineas) + 0.25), sub, fontsize=16, color=GRIS, family=familia, va="center")

    def ep(m): return "época de lluvias" if m in LLUVIAS else "época seca"
    sub_mapas = [(nd_ll, A, mes_ll, media_ll), (nd_se, B, mes_se, media_se)]
    total_w = 2 * map_w + gap
    izq0 = (W - total_w) / 2 if map_w < (W - mL - mR - gap) / 2 - 0.01 else mL
    for k, (nd, Z, mes, media) in enumerate(sub_mapas):
        izq = izq0 + k * (map_w + gap)
        fig.text(fx(izq), Y(alto_cab - 0.15), f"{MESES[mes - 1].capitalize()}, {ep(mes)} en la mayor parte del país",
                 fontsize=18, fontweight="medium", color=TINTA, family=familia, va="center")
        ax = fig.add_axes([fx(izq), Y(alto_cab + alto_subt + map_h) , fx(map_w), map_h / H])
        ax.set_facecolor(fondo)
        ext = (rej["x0"], rej["x0"] + rej["ancho"] * rej["res"], rej["y1"] - rej["alto"] * rej["res"], rej["y1"])
        ax.imshow(np.ma.masked_invalid(Z), cmap=cm, norm=norm, extent=ext, interpolation="nearest", zorder=1)
        for f in filas:
            _dibujar_geom(ax, f["geom"], color="#4a4a4a", lw=0.9, zorder=4)
        _dibujar_geom(ax, geom, color=TINTA, lw=1.8, zorder=6)
        if capas: _capas(ax, capas, 11, familia, geom)
        if rotulos: _rotulos_unidades(ax, filas, geom, 12.5, familia)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.axis("off")
        esq = _esquina_libre(mascara, rej, (x0, y0, x1, y1))
        ax.text(esq[0], esq[1], f"media en la provincia\n{coma(media)}" if "+" not in prov_nombre else f"media\n{coma(media)}",
                transform=ax.transAxes, fontsize=16, color=GRIS, family=familia, va=esq[2], ha=esq[3],
                path_effects=_halo(3), zorder=10)

    # ---- escala de colores
    yb = alto_cab + alto_subt + map_h + 0.35
    cw = 0.95
    for i, c in enumerate(COLORES):
        fig.patches.append(Rectangle((fx(mL + i * cw), Y(yb + 0.3)), fx(cw), 0.3 / H, transform=fig.transFigure,
                                     facecolor=c, edgecolor="#bbbbbb", lw=0.6))
    for i, v in enumerate(CORTES):
        fig.text(fx(mL + (i + 1) * cw), Y(yb + 0.55), coma(v, 1), fontsize=12.5, color=GRIS, family=familia, ha="center", va="center")
    fig.text(fx(mL + 8 * cw + 0.2), Y(yb + 0.15), "NDVI: cuanto más oscuro, más densa y verde la vegetación",
             fontsize=14, color=GRIS, family=familia, va="center")

    # ---- gráfico de puntos por unidad
    yp = alto_cab + alto_subt + map_h + alto_barra
    nom_tipo = "zona de vida" if tipo == "zonas" else "municipio"
    fig.text(fx(mL), Y(yp + 0.3), f"NDVI medio de cada {nom_tipo}", fontsize=19, fontweight="medium", color=TINTA, family=familia, va="center")
    lx = mL + 5.6
    fig.lines.append(Line2D([fx(lx)], [Y(yp + 0.3)], marker="o", ms=11, color=VERDE, transform=fig.transFigure))
    fig.text(fx(lx + 0.25), Y(yp + 0.3), MESES[mes_ll - 1], fontsize=15, color=TINTA, family=familia, va="center")
    fig.lines.append(Line2D([fx(lx + 1.9)], [Y(yp + 0.3)], marker="D", ms=10, color=OCRE, transform=fig.transFigure))
    fig.text(fx(lx + 2.15), Y(yp + 0.3), MESES[mes_se - 1], fontsize=15, color=TINTA, family=familia, va="center")
    if filas:
        axp = fig.add_axes([fx(mL + 5.2), Y(yp + 0.75 + 0.47 * n_f), fx(W - mL - 5.2 - 2.0), (0.47 * n_f) / H])
        vals = [v for f in filas for v in (f["ndvi_lluvia"], f["ndvi_seca"])]
        lo = max(-0.1, math.floor((min(vals) - 0.08) * 10) / 10); hi = min(1.0, math.ceil((max(vals) + 0.06) * 10) / 10)
        for i, f in enumerate(filas):
            yy = n_f - 1 - i
            a, b = f["ndvi_lluvia"], f["ndvi_seca"]
            axp.plot([a, b], [yy, yy], color="#cfcfcf", lw=4, solid_capstyle="round", zorder=1)
            axp.plot(a, yy, "o", ms=11, color=VERDE, zorder=3)
            axp.plot(b, yy, "D", ms=10, color=OCRE, zorder=3)
            iz, de = (b, a) if b <= a else (a, b)
            ti, td = (coma(b), coma(a)) if b <= a else (coma(a), coma(b))
            axp.annotate(ti, (iz, yy), xytext=(-14, 0), textcoords="offset points", ha="right", va="center", fontsize=13.5, color=TINTA, family=familia)
            axp.annotate(td, (de, yy), xytext=(14, 0), textcoords="offset points", ha="left", va="center", fontsize=13.5, color=TINTA, family=familia)
            axp.text(lo - (hi - lo) * 0.02, yy, f["unidad"], ha="right", va="center", fontsize=14.5, color=TINTA, family=familia,
                     transform=axp.transData, clip_on=False)
        axp.set_xlim(lo, hi); axp.set_ylim(-0.6, n_f - 0.4); axp.axis("off")
    else:
        fig.text(fx(mL), Y(yp + 0.9), "Ninguna unidad ocupa al menos el 1,5 % de la provincia con datos suficientes.",
                 fontsize=14, color=GRIS, family=familia)

    # ---- notas y fuentes
    fuente_u = ("Zonas de vida de Holdridge: capa del proyecto zonasdevida. Límites: IGN." if tipo == "zonas" else "Municipios y límites: IGN.")
    capas_txt = []
    if capas:
        if capas.get("pueblos") or capas.get("picos") or capas.get("montanas"): capas_txt.append("pueblos y cimas: GeoNames (alturas del MDT AWS Terrarium/SRTM)")
        if capas.get("rios") is not None: capas_txt.append("ríos: red derivada del SRTM")
    nota = ("El NDVI mide el verde visto desde el espacio, no la salud ni la biomasa de la vegetación. Las cosechas también bajan "
            "el valor; nubes finas que escaparon al filtro pueden reducirlo en los meses más nublados.")
    fuente = (f"Fuente: Sentinel-2 L2A (ESA, Copernicus), copia abierta de Element 84 en AWS, {n_escenas} escenas. "
              f"{fuente_u}" + (" Capas: " + "; ".join(capas_txt) + "." if capas_txt else ""))
    fig.text(fx(mL), Y(H - 0.75), nota, fontsize=12.5, color=GRIS, family=familia, va="center")
    fig.text(fx(mL), Y(H - 0.42), fuente, fontsize=12.5, color=GRIS, family=familia, va="center")
    fig.text(fx(W - mR), Y(H - 0.42), f"Elaboración: {autor}", fontsize=12.5, color=TINTA, family=familia, va="center", ha="right")

    destino = Path(destino)
    kw = {"pil_kwargs": {"quality": 92}} if destino.suffix.lower() in (".jpg", ".jpeg") else {}
    fig.savefig(destino, dpi=dpi, facecolor=fondo, **kw)
    plt.close(fig)
    return str(destino), media_ll, media_se


# ---------------------------------------------------------------------------------------------- todo junto
def generar(prov="Peravia", unidades="zonas", mes_lluvia=10, mes_seca=3, anios=range(2019, 2026), res=30.0,
            max_nubes=70.0, formato="jpg", titulo=None, subtitulo=None, autor=AUTOR, pueblos=0, picos=0, montanas=0,
            rios=None, rotulos=True, trabajo="trabajo_ndvi", salida="salidas_ndvi", hilos=8, dpi=200, avance=None):
    """Hace la infografía. `unidades`: "zonas" (zonas de vida) o "municipios". `rios`: cuenca mínima en km² o None.
    `avance(fraccion, texto)`: para la barra de progreso del panel. Devuelve [imagen, csv, tif_lluvia, tif_seca]."""
    import csv
    av = avance or (lambda f, t: print(f"[{f * 100:5.1f} %] {t}"))
    anios = list(anios)
    geom, nombre, provs, etq = provincia(prov)
    Path(salida).mkdir(parents=True, exist_ok=True)

    def sub(a, b):
        return lambda f, t: av(a + (b - a) * f, t)
    r_ll = ns.ndvi_mes(geom, mes_lluvia, anios, res, max_nubes, trabajo, etq, hilos, sub(0.0, 0.42))
    r_se = ns.ndvi_mes(geom, mes_seca, anios, res, max_nubes, trabajo, etq, hilos, sub(0.42, 0.84))
    av(0.85, "NDVI por unidad")
    us = unidades_zonas(geom) if unidades == "zonas" else unidades_municipios(geom, provs)
    filas = estadisticas(us, r_ll["ndvi"], r_se["ndvi"], r_ll["rejilla"], geom)
    K = None
    if pueblos or picos or montanas or rios:
        av(0.88, "capas: pueblos, picos (altura del MDT), montañas y ríos")
        import capas_ndvi as cc
        cd = Path(trabajo) / "datos_capas"
        K = {"pueblos": cc.pueblos(pueblos, cd, geom), "picos": cc.picos(picos, cd, geom),
             "montanas": cc.montanas(montanas, cd, geom), "rios": cc.rios(rios)}
    av(0.93, "dibujando la infografía")
    base = f"ndvi_{etq}_{MESES[mes_lluvia - 1]}_{MESES[mes_seca - 1]}_{anios[0]}-{anios[-1]}_{unidades}"
    img, m_ll, m_se = dibujar(nombre, geom, r_ll["rejilla"], r_ll["ndvi"], r_se["ndvi"], mes_lluvia, mes_seca, anios, filas,
                              unidades, r_ll["escenas"] + r_se["escenas"], res, Path(salida) / f"{base}.{formato}", titulo,
                              subtitulo, autor, K, rotulos, dpi=dpi)
    f_csv = Path(salida) / f"{base}.csv"
    with open(f_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["unidad", "km2", "pct_provincia", f"ndvi_{MESES[mes_lluvia - 1]}", f"ndvi_{MESES[mes_seca - 1]}", "diferencia"])
        for f in sorted(filas, key=lambda f: -f["pct"]):
            w.writerow([f["unidad"], round(f["km2"], 1), round(f["pct"], 1), round(f["ndvi_lluvia"], 3), round(f["ndvi_seca"], 3),
                        round(f["ndvi_lluvia"] - f["ndvi_seca"], 3)])
        w.writerow([f"Provincia: {nombre}", round(geom.area / 1e6, 1), 100, round(m_ll, 3), round(m_se, 3), round(m_ll - m_se, 3)])
    t1 = ns.guardar_tif(r_ll, Path(salida) / f"{base}_{MESES[mes_lluvia - 1]}.tif")
    t2 = ns.guardar_tif(r_se, Path(salida) / f"{base}_{MESES[mes_seca - 1]}.tif")
    av(1.0, f"listo: {Path(img).name}")
    return [img, str(f_csv), t1, t2]
