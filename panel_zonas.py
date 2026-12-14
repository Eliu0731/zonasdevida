"""Panel interactivo (ipywidgets) para Colab: elegir la provincia de una lista y generar su mapa de zonas de vida de Holdridge.

    import panel_zonas as pz
    pz.mostrar()

Tipos: mapa con pastel (relieve sombreado + gráfico), póster (hoja con leyenda y escala; relieve opcional con Blender) y mapa 3D con Blender.
Cada mapa genera además un GeoPackage con las zonas recortadas a la provincia y un CSV con km² y % por zona.
Capas opcionales sobre el mapa con pastel y el póster: pueblos, picos, montañas, ríos y huella construida (el 3D no las admite todavía).
Los límites son los oficiales del IGN (provincias.gpkg)."""
import os, shutil, subprocess, time, traceback

AQUI = os.path.dirname(os.path.abspath(__file__))
LIMITES = dict(archivo=os.path.join(AQUI, "provincias.gpkg"), campo="TOPONIMIA")
DEMS = {"Copernicus GLO-30 (30 m)": "cop30", "GEM-15 de Google (15 m, más detalle)": "gem15", "SRTM / Terrarium (~19 m)": "terrarium"}
CALIDAD_POSTER = {"borrador (3000 px)": 3000, "buena (4500 px)": 4500, "impresión 30 cm (6000 px)": 6000}
CALIDAD_3D = {"borrador (1800 px, 16 muestras)": (1800, 16), "buena (3000 px, 32 muestras)": (3000, 32), "alta (3600 px, 40 muestras)": (3600, 40)}


def provincias():
    """Lista [(etiqueta, valor)] de las provincias del IGN, en orden alfabético."""
    from pyogrio import read_dataframe
    d = read_dataframe(LIMITES["archivo"], read_geometry=False)
    nombres = sorted(set(str(v) for v in d[LIMITES["campo"]]), key=lambda s: s.lower())
    return [(n.title().replace(" De ", " de ").replace(" Del ", " del "), n) for n in nombres]


def nombre_gpu():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else None
    except Exception: return None


COMO_PONER_GPU = "Entorno de ejecución → Cambiar tipo de entorno → Acelerador de hardware: GPU T4 → Guardar"
MSG_SIN_GPU = ("Esta sesión de Colab no tiene GPU y este mapa usa Blender, que por CPU tarda muchísimo más. "
               f"Cambia a GPU: {COMO_PONER_GPU}, y vuelve a ejecutar desde la celda 1. "
               "Si de verdad quieres seguir por CPU, marca «Permitir CPU» en el panel (o PERMITIR_CPU en la celda 4) y vuelve a generar.")


class SinGPU(RuntimeError):
    """El mapa necesita Blender, no hay GPU y no se permitió seguir por CPU."""


def revisar_gpu(usa_blender, permitir_cpu=False):
    """Devuelve el nombre de la GPU (o None). Si el mapa usa Blender, no hay GPU y permitir_cpu es False, se detiene con SinGPU
    antes de instalar Blender, con un mensaje que explica cómo pasar a GPU T4."""
    g = nombre_gpu()
    if usa_blender and not g and not permitir_cpu: raise SinGPU(MSG_SIN_GPU)
    return g


def generar_una(provincia, tipo="pastel", dem="cop30", calidad=None, titulo=None, subtitulo=None, autor=None, progreso=None, blender=None, gpu=None,
                carpeta="salidas_zonasdevida", trabajo="trabajo_zonas", carpeta_datos="datos_capas",
                pueblos=0, picos=0, montanas=0, rios=False, construida=False, relieve_bl=False, orientacion="auto", exportar=True):
    """Genera UN mapa y devuelve la lista de archivos creados (imagen, GeoPackage y CSV). tipo: "pastel", "poster" o "3d". Las capas (pueblos…construida) valen para "pastel" y "poster".
    exportar=True escribe también el GeoPackage de zonas recortadas y el CSV de km² y %.
    gpu=None (por defecto): Blender usa la GPU siempre que la sesión tenga una."""
    if gpu is None: gpu = bool(nombre_gpu())
    import mapa_cobertura as mc, mapa_poster as mp
    P = progreso or (lambda f, t="": None)
    os.makedirs(carpeta, exist_ok=True); slug = mc._slug(provincia)
    P(0.08, "Descargando el relieve (la primera vez tarda; después queda en caché)…")
    if tipo == "pastel":
        sal = os.path.join(carpeta, f"mapa_{slug}_zonasdevida.jpg")
        mc.generar(provincia, salida=sal, trabajo=trabajo, dem=dem, autor=autor, mostrar=False, limites=LIMITES, titulo=titulo or None, subtitulo=subtitulo or None,
                   pueblos=pueblos, picos=picos, montanas=montanas, rios=rios, construida=construida, carpeta_datos=carpeta_datos)
    elif tipo == "poster":
        sal = os.path.join(carpeta, f"poster_{slug}_zonasdevida.jpg")
        mp.generar_poster(provincia, salida=sal, trabajo=trabajo, dem=dem, limites=LIMITES, titulo=titulo or None, subtitulo=subtitulo or "Zonas de Vida de Holdridge",
                          orientacion=orientacion, lado_largo=CALIDAD_POSTER.get(calidad, 6000), elaboracion=autor or None, mostrar=False,
                          blender=blender if relieve_bl else None, gpu=gpu,
                          pueblos=pueblos, picos=picos, montanas=montanas, rios=rios, construida=construida, carpeta_datos=carpeta_datos)
    else:
        import mapa_blender as mb
        ancho, muestras = CALIDAD_3D.get(calidad, (1800, 16))
        sal = os.path.join(carpeta, f"mapa_{slug}_zonasdevida_blender.jpg")
        mb.generar_blender(provincia, salida=sal, trabajo=trabajo + "_bl", dem=dem, autor=autor, ancho=ancho, muestras=muestras, gpu=gpu, blender=blender,
                           mostrar=False, limites=LIMITES)
    arch = [sal]
    if exportar:                                                                       # GeoPackage de zonas recortadas + CSV de km² y %
        P(0.95, "Guardando el GeoPackage y la tabla de áreas…")
        import zonas as zv
        mc.FUENTE_LIMITES = LIMITES; D = mc.cargar_datos(provincia, trabajo if tipo != "3d" else trabajo + "_bl", None, dem, ())
        arch += list(zv.exportar(D, os.path.splitext(sal)[0]))
    P(1.0, "Listo"); return arch


def mostrar(carpeta="salidas_zonasdevida"):
    import ipywidgets as W
    from IPython.display import display, Image as IPImage, clear_output
    estado = dict(blender=None, gpu=nombre_gpu())
    est = {"description_width": "120px"}; ancho = W.Layout(width="440px")
    dd_prov = W.Dropdown(options=provincias(), description="Provincia", layout=ancho, style=est)
    tb_tipo = W.ToggleButtons(options=[("Mapa con pastel", "pastel"), ("Póster", "poster"), ("3D (Blender)", "3d")], description="Tipo", style={"description_width": "120px", "button_width": "150px"})
    dd_dem = W.Dropdown(options=list(DEMS.items()), value="cop30", description="Relieve (DEM)", layout=ancho, style=est)
    dd_cal = W.Dropdown(options=list(CALIDAD_POSTER), value="impresión 30 cm (6000 px)", description="Calidad", layout=ancho, style=est)
    dd_ori = W.Dropdown(options=[("automática", "auto"), ("vertical", "vertical"), ("horizontal", "horizontal")], description="Orientación", layout=W.Layout(width="300px"), style=est)
    t_tit = W.Text(value="", description="Título", placeholder="vacío = nombre de la provincia", layout=ancho, style=est)
    t_sub = W.Text(value="", description="Subtítulo", placeholder="vacío = el de cada tipo de mapa", layout=ancho, style=est)
    t_aut = W.Text(value="", description="Elaboración", placeholder="vacío = @elisaurysuárez (zonas.AUTOR)", layout=ancho, style=est)
    cb_pueblos = W.Checkbox(value=False, description="Pueblos", indent=False); cb_picos = W.Checkbox(value=False, description="Picos", indent=False)
    cb_mont = W.Checkbox(value=False, description="Montañas", indent=False); cb_rios = W.Checkbox(value=False, description="Ríos", indent=False)
    cb_cons = W.Checkbox(value=False, description="Huella construida", indent=False)
    n_pue = W.BoundedIntText(value=6, min=1, max=20, description="cuántos", layout=W.Layout(width="150px"), style={"description_width": "60px"})
    n_pic = W.BoundedIntText(value=4, min=1, max=15, description="cuántos", layout=W.Layout(width="150px"), style={"description_width": "60px"})
    capas_lbl = W.HTML("<span style='font:12px sans-serif;color:#555'>Capas opcionales (GeoNames / OpenStreetMap / Overture Maps; se descargan una vez por provincia):</span>")
    capas_caja = W.VBox([capas_lbl, W.HBox([cb_pueblos, n_pue, cb_picos, n_pic]), W.HBox([cb_mont, cb_rios, cb_cons])])
    cb_bl = W.Checkbox(value=False, description="Relieve del póster renderizado con Blender (más realista, más lento)", indent=False, layout=W.Layout(width="520px"))
    cb_cpu = W.Checkbox(value=False, description="Permitir CPU (mucho más lento)", indent=False)
    cb_desc = W.Checkbox(value=True, description="Descargar al terminar", indent=False)
    # sin casilla: Blender usa siempre la GPU cuando la sesión la tiene; esto solo informa
    html_gpu = W.HTML(f"<span style='font:12px sans-serif;color:#2a7'><b>GPU detectada: {estado['gpu']}</b>. Blender la usará.</span>" if estado["gpu"] else
                      "<span style='font:12px sans-serif;color:#b00'><b>Sin GPU en esta sesión.</b> El 3D y el relieve de Blender se detendrán antes de empezar. "
                      f"Para usar la GPU: {COMO_PONER_GPU}, y vuelve a ejecutar desde la celda 1. Para seguir por CPU a propósito, marca «Permitir CPU».</span>")
    b_gen = W.Button(description="Generar mapa", button_style="primary", icon="map", layout=W.Layout(width="200px"))
    barra = W.FloatProgress(value=0, min=0, max=1, description="Progreso", bar_style="info", layout=W.Layout(width="520px"), style=est)
    etq = W.HTML("<span style='font:12px sans-serif;color:#555'>En espera</span>")
    out = W.Output()
    hist = W.Dropdown(options=[], description="Ya generados", layout=W.Layout(width="520px"), style=est)
    b_redesc = W.Button(description="Descargar", icon="download", layout=W.Layout(width="130px"))

    def prog(f, t=""):
        barra.value = max(0.0, min(1.0, f)); etq.value = f"<span style='font:12px sans-serif;color:#333'><b>{int(barra.value * 100)} %</b> · {t}</span>"

    def cambia_tipo(_):
        t = tb_tipo.value
        usa_bl = t == "3d" or (t == "poster" and cb_bl.value)
        dd_cal.layout.display = "none" if t == "pastel" else ""
        if t == "poster": dd_cal.options = list(CALIDAD_POSTER); dd_cal.value = "impresión 30 cm (6000 px)"
        elif t == "3d": dd_cal.options = list(CALIDAD_3D); dd_cal.value = "borrador (1800 px, 16 muestras)"
        dd_ori.layout.display = cb_bl.layout.display = "" if t == "poster" else "none"
        capas_caja.layout.display = "none" if t == "3d" else ""
        html_gpu.layout.display = "" if usa_bl else "none"
        cb_cpu.layout.display = "" if usa_bl and not estado["gpu"] else "none"
        t_sub.placeholder = {"pastel": "vacío = «Zonas de Vida»", "poster": "vacío = «Zonas de Vida de Holdridge»", "3d": "vacío = «Zonas de Vida»"}[t]
    tb_tipo.observe(cambia_tipo, names="value"); cb_bl.observe(cambia_tipo, names="value"); cambia_tipo(None)

    def descargar(arch):
        try:
            from google.colab import files
            for a in arch:
                if os.path.exists(a): files.download(a)
        except ImportError: print("(fuera de Colab: los archivos quedan en", os.path.abspath(carpeta), ")")

    def refrescar_hist():
        hist.options = sorted(f for f in os.listdir(carpeta) if f.endswith((".png", ".jpg")) and not f.startswith("_")) if os.path.isdir(carpeta) else []

    def generar(_):
        b_gen.disabled = True; barra.bar_style = "info"; prog(0.0, "Iniciando…")
        with out:
            clear_output(); prov, tipo, t0 = dd_prov.value, tb_tipo.value, time.time()
            necesita_bl = tipo == "3d" or (tipo == "poster" and cb_bl.value)
            if necesita_bl and not estado["gpu"] and not cb_cpu.value:        # se detiene antes de instalar Blender
                barra.bar_style = "warning"; barra.value = 0
                etq.value = "<span style='font:12px sans-serif;color:#b00'><b>Detenido: no hay GPU.</b> Cambia a GPU T4 o marca «Permitir CPU».</span>"
                print(MSG_SIN_GPU); b_gen.disabled = False; return
            try:
                if necesita_bl and estado.get("blender") is None:
                    import mapa_blender as mb
                    print("Instalando Blender (una sola vez por sesión, ≈1 min)…"); estado["blender"] = mb.instalar_blender()
                print(f"Generando {dict(pastel='mapa con pastel', poster='póster').get(tipo, '3D')} de {dd_prov.label}…")
                arch = generar_una(prov, tipo, dd_dem.value, dd_cal.value, t_tit.value.strip() or None, t_sub.value.strip() or None, t_aut.value.strip() or None,
                                  progreso=prog, blender=estado["blender"], gpu=bool(estado["gpu"]), carpeta=carpeta,
                                  pueblos=(n_pue.value if cb_pueblos.value else 0), picos=(n_pic.value if cb_picos.value else 0), montanas=(3 if cb_mont.value else 0),
                                  rios=cb_rios.value, construida=cb_cons.value, relieve_bl=cb_bl.value, orientacion=dd_ori.value)
                from PIL import Image
                Image.MAX_IMAGE_PIXELS = None
                im = Image.open(arch[0]); im.thumbnail((1200, 1500)); vp = os.path.join(carpeta, "_vista.jpg"); im.convert("RGB").save(vp, quality=90); display(IPImage(vp))
                print(f"Listo en {(time.time() - t0) / 60:.1f} min: {', '.join(os.path.basename(a) for a in arch)}")
                refrescar_hist(); barra.bar_style = "success"; prog(1.0, f"Listo en {(time.time() - t0) / 60:.1f} min")
                if cb_desc.value: descargar(arch)
            except BaseException as e:
                if isinstance(e, KeyboardInterrupt): raise
                barra.bar_style = "danger"; etq.value = "<span style='font:12px sans-serif;color:#b00'>Falló (ver detalle abajo)</span>"
                print("Falló:", repr(e)[:300]); traceback.print_exc()
        b_gen.disabled = False
    b_gen.on_click(generar)

    def redescargar(_):
        with out:
            if hist.value:
                base = os.path.splitext(os.path.join(carpeta, hist.value))[0]; descargar([os.path.join(carpeta, hist.value), base + ".gpkg", base + "_zonas.csv"])
    b_redesc.on_click(redescargar); refrescar_hist()
    panel = W.VBox([W.HTML("<h3>Mapas de zonas de vida de Holdridge</h3><div style='font:12px sans-serif;color:#555'>Elige la provincia de la lista, el tipo de mapa y las capas que quieras, y pulsa <b>Generar mapa</b>. Cada mapa trae también su GeoPackage y su tabla de km² por zona. Puedes repetir con otra provincia las veces que quieras.</div>"),
                    dd_prov, tb_tipo, dd_dem, dd_cal, dd_ori, t_tit, t_sub, t_aut, capas_caja, cb_bl, html_gpu, W.HBox([cb_cpu, cb_desc]),
                    b_gen, barra, etq, out, W.HBox([hist, b_redesc])])
    display(panel); return dict(provincia=dd_prov, tipo=tb_tipo, generar=generar, panel=panel)
