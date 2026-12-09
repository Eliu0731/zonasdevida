"""Capas opcionales sobre los mapas de uso y cobertura (mapa con pastel y póster): pueblos, picos, montañas, ríos y huella construida.
Los datos vienen de capas_geo.py (GeoNames, OpenStreetMap, Overture Maps; se descargan una vez y se cachean); aquí solo se dibujan sobre la imagen PIL.
Nunca interrumpen el mapa: si una capa falla (sin red, sin datos), el mapa sale sin ella."""
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Polygon
from shapely.ops import unary_union

import capas_geo as cg

TINTA = (28, 28, 28)
RIO = (30, 120, 200)


def hay_capas(pueblos=0, picos=0, montanas=0, rios=False, construida=False):
    return bool(pueblos or picos or montanas or rios or construida)


def fuentes_capas(pueblos=0, picos=0, montanas=0, rios=False, construida=False):
    """Textos de crédito de las capas activas."""
    t = []
    if pueblos or picos or montanas: t.append("poblados y cimas: GeoNames")
    if rios: t.append("ríos: OpenStreetMap")
    if construida: t.append("edificios: Overture Maps/OpenStreetMap")
    return t


def geom_utm(D):
    """Límite de la provincia como geometría shapely en EPSG:32619, a partir de los datos de cargar_datos()."""
    tr = D["tr"]; ps = []
    for pl in D["polys"]:
        anillos = [[tr.transform(p[0], p[1]) for p in r] for r in pl]
        ps.append(Polygon(anillos[0], anillos[1:]))
    return unary_union([p.buffer(0) for p in ps])


def _texto_halo(dr, xy, t, fo, fill, halo, anchor="lm"):
    dr.text(xy, t, font=fo, fill=fill, anchor=anchor, stroke_width=max(2, int(fo.size * 0.12)), stroke_fill=halo)


def dibujar(img, D, ox, oy, m_px, u, fnt, carpeta_datos="datos_capas", pueblos=0, picos=0, montanas=0, rios=False, construida=False, caja=None):
    """Dibuja las capas sobre `img` (PIL RGB) y devuelve la imagen.
    (ox, oy): esquina superior izquierda del mapa dentro de `img`; m_px: metros por píxel de `img`; u: escala de tipografías (1 = lienzo de ~5000 px);
    fnt(negrita, px) -> fuente PIL; caja = (x0, y0, x1, y1) zona donde se permiten rótulos (por defecto, toda la imagen)."""
    if not hay_capas(pueblos, picos, montanas, rios, construida): return img
    X0, Y1, slug = D["X0"], D["Y1"], D["slug"]
    try: geom = geom_utm(D)
    except Exception as e:
        print("  (capas: no se pudo preparar el límite:", repr(e)[:90], ")"); return img
    P = lambda x, y: (ox + (x - X0) / m_px, oy + (Y1 - y) / m_px)
    capa = Image.new("RGBA", img.size, (0, 0, 0, 0)); dr = ImageDraw.Draw(capa)
    cx0, cy0, cx1, cy1 = caja or (0, 0, img.width, img.height)

    if construida:                                                                  # mancha de edificios (gris oscuro translúcido)
        try:
            m = cg.construida(geom, carpeta_datos, slug, ancho=int(min(4200, max(1500, (geom.bounds[2] - geom.bounds[0]) / 10))))
            if m is not None:
                mk, mx0, my1, mcs = m
                w = max(1, int(round(mk.shape[1] * mcs / m_px))); h = max(1, int(round(mk.shape[0] * mcs / m_px)))
                al = Image.fromarray((mk * 150).astype(np.uint8)).resize((w, h), Image.BILINEAR)
                px, py = P(mx0, my1); capa.paste(Image.new("RGBA", (w, h), (20, 20, 20, 255)), (int(round(px)), int(round(py))), al)
        except Exception as e:
            print("  (huella construida: no se pudo dibujar:", repr(e)[:90], ")")
    if rios:
        try:
            for ln in cg.rios(geom, carpeta_datos, slug):
                pts = [P(x, y) for x, y in ln]
                dr.line(pts, fill=(255, 255, 255, 190), width=max(3, int(11 * u)), joint="curve")      # halo claro para que se vea sobre el bosque
                dr.line(pts, fill=RIO + (255,), width=max(2, int(6 * u)), joint="curve")
        except Exception as e:
            print("  (ríos: no se pudieron dibujar:", repr(e)[:90], ")")

    ocupado = []                                                                    # cajas de rótulos ya puestos, para que no se pisen

    def libre(b): return all(b[2] < o[0] or b[0] > o[2] or b[3] < o[1] or b[1] > o[3] for o in ocupado)

    def rotulo(x, y, t, fo, fill, lado="der", marca=None, dist=0):
        px, py = P(x, y)
        if not (cx0 < px < cx1 and cy0 < py < cy1): return
        for lad in ((lado, "izq") if lado == "der" else (lado, "der")):
            dx = dist if lad == "der" else -dist
            ancla = "lm" if lad == "der" else "rm"
            b = dr.textbbox((px + dx, py), t, font=fo, anchor=ancla, stroke_width=max(2, int(fo.size * 0.12)))
            b = (b[0] - 4 * u, b[1] - 4 * u, b[2] + 4 * u, b[3] + 4 * u)
            if libre(b) and b[0] > cx0 and b[2] < cx1:
                ocupado.append(b); _texto_halo(dr, (px + dx, py), t, fo, fill, (255, 255, 255, 235), ancla); return True
        return False

    def punto_pueblo(px, py):
        r = 13 * u; dr.ellipse([px - r, py - r, px + r, py + r], fill=TINTA + (255,), outline=(255, 255, 255, 255), width=max(2, int(3 * u)))

    def triangulo(px, py):
        r = 19 * u; dr.polygon([(px, py - r), (px - r, py + r * 0.8), (px + r, py + r * 0.8)], fill=TINTA + (255,), outline=(255, 255, 255, 255), width=max(2, int(3 * u)))

    if montanas:                                                                    # cordilleras/sierras: nombre en versalitas espaciadas, sin marca
        try:
            fo = fnt(False, 56 * u)
            for nom, x, y in cg.montanas(geom, carpeta_datos, montanas):
                px, py = P(x, y); t = " ".join(nom.upper())
                b = dr.textbbox((px, py), t, font=fo, anchor="mm", stroke_width=max(2, int(fo.size * 0.12)))
                if libre(b): ocupado.append(b); _texto_halo(dr, (px, py), t, fo, (70, 70, 70, 255), (255, 255, 255, 220), "mm")
        except Exception as e:
            print("  (montañas: no se pudieron dibujar:", repr(e)[:90], ")")
    if pueblos:
        try:
            fo = fnt(True, 62 * u)
            for nom, pob, x, y in cg.pueblos(geom, carpeta_datos, pueblos):
                px, py = P(x, y)
                if rotulo(x, y, nom.upper(), fo, TINTA + (255,), dist=24 * u): punto_pueblo(px, py)
        except Exception as e:
            print("  (pueblos: no se pudieron dibujar:", repr(e)[:90], ")")
    if picos:
        try:
            fo = fnt(False, 54 * u)
            for nom, alt, x, y in cg.cimas(geom, carpeta_datos, picos):
                px, py = P(x, y)
                if rotulo(x, y, f"{nom} · {alt} m" if alt else nom, fo, TINTA + (255,), dist=30 * u): triangulo(px, py)
        except Exception as e:
            print("  (picos: no se pudieron dibujar:", repr(e)[:90], ")")
    out = Image.alpha_composite(img.convert("RGBA"), capa).convert("RGB")
    return out
