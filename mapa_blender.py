"""Mapa de cobertura del suelo 3D renderizado con Blender (Cycles) para una provincia de RD.

    from mapa_blender import generar_blender
    generar_blender("La Vega")

Flujo (el del tutorial QGIS+Blender): mapa de relieve (DEM) + mapa de color (cobertura Esri) -> malla con desplazamiento ->
cámara ortográfica + sol -> render -> título, leyenda y créditos.
Necesita Blender: o el módulo `bpy` (pip install bpy) o el binario (en Colab: instalar_blender()).
"""
import argparse, json, math, os, shutil, subprocess, sys, tarfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
Image.MAX_IMAGE_PIXELS = None
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import mapa_cobertura as mc

BLENDER_URL = "https://download.blender.org/release/Blender4.2/blender-4.2.3-linux-x64.tar.xz"


def instalar_blender(destino="blender_portable"):
    """Descarga Blender 4.2 LTS portable (Linux) y devuelve la ruta al ejecutable. Útil en Google Colab."""
    exe = os.path.join(destino, "blender-4.2.3-linux-x64", "blender")
    if os.path.exists(exe): return exe
    os.makedirs(destino, exist_ok=True); tar = os.path.join(destino, "b.tar.xz")
    subprocess.run(["curl", "-sL", "-o", tar, BLENDER_URL], check=True)
    with tarfile.open(tar) as t: t.extractall(destino)
    os.remove(tar); return exe


def _comando_blender(params, blender, script="render_bl.py"):
    script = os.path.join(AQUI, script)
    blender = blender or os.environ.get("BLENDER") or shutil.which("blender")
    if blender:
        return [blender, "-b", "--python", script, "--", params]
    try:
        import bpy  # noqa: F401
        return [sys.executable, script, params]
    except ImportError:
        raise SystemExit("No encuentro Blender. En Colab:  blender = instalar_blender()  y  generar_blender(..., blender=blender).\n"
                         "En tu PC:  pip install bpy   (Python 3.11/3.13)  o instala Blender y pasa blender=r'C:\\...\\blender.exe'.")


def informar_dispositivo(salida_blender, pedida_gpu=False):
    """Imprime con qué renderizó Blender (GPU o CPU), a partir de la línea «DISPOSITIVO:» que escribe render_bl.py."""
    lin = next((l for l in (salida_blender or "").splitlines() if l.startswith("DISPOSITIVO:")), None)
    disp = lin.split(":", 1)[1].strip() if lin else "desconocido (Blender no lo informó)"
    print(f"Render de Blender con: {disp}")
    if pedida_gpu and not disp.startswith("GPU"):
        print("AVISO: se pidió GPU pero Blender renderizó por CPU. Revisa que la sesión de Colab tenga GPU T4 y vuelve a ejecutar desde la celda 1.")
    return disp


def generar_blender(provincia, salida=None, trabajo="trabajo_blender", anio=2024, dem=None, autor=None,
                    quitar_clases=(), ocultar_vacias=True, ancho=3600, muestras=40, azimut=60, elevacion=34, exageracion=None,
                    sol=2.0, ambiente=0.5, gpu=False, blender=None, mostrar=True, pastel=True, render_existente=None, capa=None, limites=None, fuente_limites=None):
    """ancho: px del render (3600 = alta calidad; 1800 = borrador rápido). azimut: de dónde viene el sol (60 = ENE, sombra a la izquierda;
    315 = NO, sombra a la derecha-abajo). exageracion: None = automática según el relieve. gpu=True usa OptiX/CUDA si hay GPU."""
    autor = autor or mc.zv.AUTOR       # autor de los créditos (zonas.AUTOR) si no se pasa otro
    mc.FUENTE_LIMITES = limites        # p. ej. dict(archivo="provincias.gpkg", campo="TOPONIMIA") para usar el IGN
    D = mc.cargar_datos(provincia, trabajo, anio, dem, quitar_clases, sin_lc=bool(capa))
    slug, lc, z, K, pal = D["slug"], D["lc"], D["z"], D["K"], D["pal"]
    nombres, pesos, T = mc.NOMBRES, mc.PESOS, {}
    if capa: lc, pal, nombres, pesos, T = _rasterizar_capa(capa, D); pal = dict(pal)
    H, W = lc.shape; h2, w2 = H // K, W // K; cs = float(D["RES"] * K)
    salida = salida or f"mapa_{slug}_blender.jpg"
    carp = os.path.abspath(f"{trabajo}/{slug}_bl"); os.makedirs(carp, exist_ok=True)
    # ---- mapa de color (clases con prioridad a lo pequeño) + alfa de la provincia ----
    best = np.zeros((h2, w2), np.float32); cls = np.full((h2, w2), next(iter(pal)), np.uint8)
    for c, wt in pesos.items():
        if c not in pal: continue
        cnt = (lc == c).reshape(h2, K, w2, K).sum((1, 3)).astype(np.float32) * wt
        m = cnt > best; best[m] = cnt[m]; cls[m] = c
    SS = 2; mk = Image.new("L", (w2 * SS, h2 * SS), 0); d = ImageDraw.Draw(mk)
    px = lambda ring: [((x - D["X0"]) / cs * SS, (D["Y1"] - y) / cs * SS) for x, y in (D["tr"].transform(p[0], p[1]) for p in ring)]
    for pl in D["polys"]:
        d.polygon(px(pl[0]), fill=255)
        for hole in pl[1:]: d.polygon(px(hole), fill=0)
    alfa = np.asarray(mk.resize((w2, h2), Image.LANCZOS))
    if ocultar_vacias:                                         # sin clases que no aparecen dentro de la provincia (se quitan de la leyenda)
        pres = set(np.unique(cls[alfa > 127]).tolist()); pal = {c: v for c, v in pal.items() if c in pres}
    dentro_m = alfa > 127; tot_ = max(1, int(dentro_m.sum()))
    pct = sorted([(c, 100.0 * float(((cls == c) & dentro_m).sum()) / tot_) for c in pal if ((cls == c) & dentro_m).any()], key=lambda q: -q[1])
    if not capa and D.get("areas"):                                    # % exactos a partir de las áreas vectoriales
        ar = D["areas"]; tt = max(1e-9, sum(ar.get(c, 0) for c, _ in pct))
        pct = sorted([(c, 100.0 * ar[c] / tt) for c, _ in pct if ar.get(c, 0) > 0], key=lambda q: -q[1])
    rgb = np.zeros((h2, w2, 3), np.uint8)
    for c, col in pal.items(): rgb[cls == c] = col
    Image.fromarray(np.dstack([rgb, alfa]), "RGBA").save(f"{carp}/color.png")
    # ---- mapa de relieve (a la misma rejilla) ----
    zz = ndi.gaussian_filter(z[:h2 * K, :w2 * K].reshape(h2, K, w2, K).mean((1, 3)), 1.0).astype(np.float32)
    dentro = zz[alfa > 127]
    p99 = float(np.percentile(dentro, 99) - np.percentile(dentro, 1)) if dentro.size else 300.0
    zmin = float(np.percentile(dentro, 0.5)) if dentro.size else 0.0
    np.save(f"{carp}/height.npy", zz); json.dump({"w": w2, "h": h2, "cs": cs}, open(f"{carp}/meta.json", "w"))
    ex = exageracion if exageracion else float(np.clip(2.0 * (1500 / max(p99, 100)) ** 0.6, 2.0, 8.0))
    paso = max(1, math.ceil(math.sqrt(w2 * h2 / 3.5e6)))                # malla <= ~3,5 M de vértices
    print(f"relieve útil {p99:.0f} m -> exageración ×{ex:.1f}; malla cada {cs*paso:.0f} m; render {ancho} px, {muestras} muestras")
    # ---- Blender ----
    out_png = f"{carp}/render.png"
    par = dict(carpeta=carp, salida=out_png, ancho=ancho, muestras=muestras, paso=paso, azimut=azimut, elevacion=elevacion,
               exageracion=ex, sol=sol, ambiente=ambiente, gpu=gpu, zmin=zmin)
    json.dump(par, open(f"{carp}/params.json", "w"))
    if render_existente: out_png = render_existente
    else:
        cmd = _comando_blender(f"{carp}/params.json", blender)
        r = subprocess.run(cmd, capture_output=True, text=True)
    if not render_existente and (r.returncode or not os.path.exists(out_png)):
        print(r.stdout[-1500:], r.stderr[-2500:]); raise SystemExit("falló el render de Blender")
    if not render_existente: informar_dispositivo(r.stdout, gpu)
    print("render listo")
    # ---- composición final ----
    fuente_lim = fuente_limites or ("IGN (División Político-Administrativa 2023)" if limites else "OpenStreetMap")
    img = _componer(out_png, provincia, anio, autor, pal, pct if pastel else None, nombres, T, fuente_lim, dem)
    img.save(salida, quality=93); print("listo:", salida, img.size)
    if mostrar:
        try:
            from IPython.display import display; display(img.resize((img.width // 5, img.height // 5), Image.LANCZOS))
        except Exception: pass
    return salida


def _rasterizar_capa(capa, D):
    """capa = dict(archivo, campo, orden=[claves], paleta=[(r,g,b)], nombres=[etiquetas], textos={sub1, sub2, pastel, clases, pie}).
    Rasteriza una capa vectorial de clases a la rejilla de 10 m; los huecos dentro de la provincia toman la clase más cercana."""
    import shapely
    from pyogrio import raw
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    meta, _, geom, campos = raw.read(capa["archivo"], force_2d=True)
    claves = [str(v).strip().upper() for v in campos[list(meta["fields"]).index(capa["campo"])]]
    g = shapely.from_wkb(geom); crs = str(meta.get("crs") or "")
    if crs and not crs.upper().endswith(str(mc.EPSG)):
        from pyproj import Transformer
        t = Transformer.from_crs(crs, mc.EPSG, always_xy=True)
        g = shapely.transform(g, lambda c: np.column_stack(t.transform(c[:, 0], c[:, 1])))
    g = shapely.make_valid(g)
    orden = [str(o).strip().upper() for o in capa["orden"]]; cod = {o: i + 1 for i, o in enumerate(orden)}
    H, W = D["lc"].shape
    formas = [(geo, cod[k]) for geo, k in zip(g, claves) if geo is not None and not geo.is_empty and k in cod]
    lc = rasterize(formas, out_shape=(H, W), transform=from_origin(D["X0"], D["Y1"], D["RES"], D["RES"]), fill=0, dtype="uint8")
    vacio = lc == 0
    if vacio.any() and not vacio.all(): lc = lc[tuple(ndi.distance_transform_edt(vacio, return_distances=False, return_indices=True))]
    pal = {i + 1: tuple(c) for i, c in enumerate(capa["paleta"])}; nombres = {i + 1: n for i, n in enumerate(capa["nombres"])}
    return lc, pal, nombres, {c: 1.0 for c in pal}, capa.get("textos", {})


def _componer(src, provincia, anio, autor, pal, pct=None, nombres=None, T=None, fuente_lim="IGN", dem=None):
    nombres = nombres or mc.NOMBRES; T = T or {}
    r = Image.open(src).convert("RGBA")
    a_ = np.asarray(r).copy(); al = a_[..., 3].astype(np.float32) / 255
    hh, ww = al.shape; m = int(0.05 * max(hh, ww))
    ramp = lambda n: np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / m, 0, 1) ** 2
    al = np.where(al > 0.95, al, np.clip((al - 0.012) / 0.988, 0, 1) * ramp(hh)[:, None] * ramp(ww)[None, :])   # sombra sin borde de cuadro
    a_[..., 3] = (al * 255).astype(np.uint8); r = Image.fromarray(a_, "RGBA")
    RW, RH = r.size; S = RW / 3600.0
    def _partir(t):                                   # "Nombre (nota)" -> ("Nombre", "nota"): la nota va en una segunda línea más pequeña
        p = t.split(" (", 1); return p[0], (p[1].rstrip(")") if len(p) > 1 else "")
    filas = {c: _partir(nombres[c]) for c in pal}
    alto_leg = sum(90 + (50 if filas[c][1] else 0) for c in pal)                       # altura de la leyenda con las notas de transición
    n = len(pal); sup, inf = int(900 * S), int((820 + alto_leg + (150 if pct else 0)) * S); CW, CH = RW, RH + sup + inf
    img = Image.new("RGBA", (CW, CH), (255, 255, 255, 255)); img.alpha_composite(r, (0, sup)); img = img.convert("RGB")
    dr = ImageDraw.Draw(img); F = lambda n, s: mc._fuente(n, int(s * S))
    centro = lambda t, y, fo, fill=(10, 10, 10): dr.text(((CW - dr.textlength(t, font=fo)) / 2, y * S), t, font=fo, fill=fill)
    centro(provincia, 140, F("Bold", 300)); centro(T.get("sub1", "Zonas de Vida"), 500, F("Regular", 95)); centro(T.get("sub2", "Sistema de Holdridge"), 625, F("Regular", 95))
    if pct:
        mc._pastel(img, int(CW - 900 * S), int(CH - 770 * S), int(380 * S), pct, pal, S, F, titulo=T.get("pastel", "% del territorio")); dr = ImageDraw.Draw(img)
    lx = int(300 * S); ly = int(CH - (560 + alto_leg) * S)
    dr.text((lx, ly), "Leyenda", font=F("Regular", 115), fill=(20, 20, 20)); dr.text((lx, ly + 175 * S), T.get("clases", "Zonas de vida"), font=F("Regular", 74), fill=(20, 20, 20))
    disp = (CW - 900 * S - 380 * S - 150 * S - 300 * S if pct else CW - 150 * S) - (lx + 185 * S)   # ancho libre hasta las etiquetas del pastel (que no se pisen)
    tam_l = 72
    while tam_l > 44 and max(max(dr.textlength(m_, font=F("Regular", tam_l)), dr.textlength(sb, font=F("Regular", tam_l * 0.62))) for m_, sb in filas.values()) * 1.0 > disp / 1.0: tam_l -= 2
    y = ly + 285 * S
    for c in pal:
        main, sub = filas[c]
        dr.rectangle([lx, y, lx + 135 * S, y + 64 * S], fill=pal[c], outline=(225, 225, 225) if sum(pal[c]) > 650 else None)
        dr.text((lx + 185 * S, y - 6 * S), main, font=F("Regular", tam_l), fill=(20, 20, 20))
        if sub: dr.text((lx + 185 * S, y + 74 * S), sub, font=F("Regular", tam_l * 0.62), fill=(95, 95, 95)); y += 50 * S
        y += 90 * S
    pie = T.get("pie") or (f"Fuente: {mc.zv.FUENTE_CORTA} y {mc.nombre_dem(dem)} | Límite: {fuente_lim}" + (f" | {autor}" if autor else "") + f" | {mc.zv.INSPIRACION}")
    tam = 56
    while tam > 30 and dr.textlength(pie, font=F("Regular", tam)) > 0.94 * CW: tam -= 1          # que el pie quepa siempre en el ancho
    centro(pie, (CH / S) - 150, F("Regular", tam), fill=(30, 30, 30))
    return img


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("provincia"); ap.add_argument("-o", "--salida")
    ap.add_argument("--ancho", type=int, default=3600); ap.add_argument("--muestras", type=int, default=40)
    ap.add_argument("--quitar", type=int, nargs="*", default=[]); ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--blender"); ap.add_argument("--autor", default=None); ap.add_argument("--trabajo", default="trabajo_blender")
    ap.add_argument("--azimut", type=float, default=60); a = ap.parse_args()
    generar_blender(a.provincia, a.salida, a.trabajo, autor=a.autor, quitar_clases=tuple(a.quitar), ancho=a.ancho, muestras=a.muestras,
                    gpu=a.gpu, blender=a.blender, azimut=a.azimut, mostrar=False)
