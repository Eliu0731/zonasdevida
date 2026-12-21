"""Panel (ipywidgets) para Colab: NDVI en época de lluvias y época seca de una provincia, con barra de progreso.

    import panel_ndvi as pn
    pn.mostrar()

Elige la provincia (o varias unidas con «+»), los dos meses, los años, el tamaño del píxel, con qué comparar
(zonas de vida de Holdridge o municipios) y las capas (pueblos, picos con altura del MDT, montañas y ríos).
No genera nada hasta pulsar «Generar mapa». No hace falta GPU ni ninguna cuenta.
"""
import os
import time
import traceback

import mapa_ndvi as mn

MESES = [(m.capitalize(), i + 1) for i, m in enumerate(mn.MESES)]
RESOLUCION = {"rápida (60 m)": 60, "normal (30 m)": 30, "detalle (20 m, más lenta)": 20}
RIOS = {"cuenca de 150 km² o más": 150, "cuenca de 500 km² o más": 500, "cuenca de 1 000 km² o más": 1000}


def mostrar(carpeta="salidas_ndvi", trabajo="trabajo_ndvi"):
    import ipywidgets as W
    from IPython.display import Image as IPImage, clear_output, display

    est = {"description_width": "130px"}; ancho = W.Layout(width="460px")
    corto = W.Layout(width="300px")
    dd_prov = W.Combobox(options=mn.provincias_lista(), value="Peravia", description="Provincia", ensure_option=False,
                         placeholder="una provincia, o varias: Azua + Peravia", layout=ancho, style=est)
    dd_ll = W.Dropdown(options=MESES, value=10, description="Mes de lluvias", layout=corto, style=est)
    dd_se = W.Dropdown(options=MESES, value=3, description="Mes seco", layout=corto, style=est)
    sl_anios = W.IntRangeSlider(value=(2019, 2025), min=2017, max=2026, description="Años", layout=ancho, style=est)
    tb_u = W.ToggleButtons(options=[("Zonas de vida", "zonas"), ("Municipios", "municipios")], description="Comparar por",
                           style={"description_width": "130px", "button_width": "140px"})
    dd_res = W.Dropdown(options=list(RESOLUCION.items()), value=30, description="Píxel", layout=corto, style=est)
    sl_nub = W.IntSlider(value=70, min=20, max=100, step=10, description="Nubes máx. (%)", layout=ancho, style=est)
    dd_fmt = W.ToggleButtons(options=[("JPG", "jpg"), ("PNG", "png")], description="Formato", style={"description_width": "130px", "button_width": "80px"})
    t_tit = W.Text(value="", description="Título", placeholder="vacío = una frase con el resultado", layout=ancho, style=est)
    t_sub = W.Text(value="", description="Subtítulo", placeholder="vacío = el método (Sentinel-2, años, píxel)", layout=ancho, style=est)
    t_aut = W.Text(value=mn.AUTOR, description="Elaboración", layout=ancho, style=est)
    cb_rot = W.Checkbox(value=True, description="Nombres de las zonas o municipios en el mapa", indent=False)
    cb_pue = W.Checkbox(value=False, description="Pueblos", indent=False)
    cb_pic = W.Checkbox(value=False, description="Picos", indent=False)
    cb_mon = W.Checkbox(value=False, description="Montañas", indent=False)
    cb_rio = W.Checkbox(value=False, description="Ríos", indent=False)
    n_pue = W.BoundedIntText(value=5, min=1, max=20, description="cuántos", layout=W.Layout(width="150px"), style={"description_width": "60px"})
    n_pic = W.BoundedIntText(value=3, min=1, max=15, description="cuántos", layout=W.Layout(width="150px"), style={"description_width": "60px"})
    n_mon = W.BoundedIntText(value=2, min=1, max=8, description="cuántas", layout=W.Layout(width="150px"), style={"description_width": "60px"})
    dd_rio = W.Dropdown(options=list(RIOS.items()), value=150, layout=W.Layout(width="230px"))
    capas = W.VBox([W.HTML("<span style='font:12px sans-serif;color:#555'>Capas (pueblos, picos y montañas de GeoNames, "
                           "con la altura de los picos leída del MDT; ríos derivados del relieve SRTM):</span>"),
                    W.HBox([cb_pue, n_pue, cb_pic, n_pic]), W.HBox([cb_mon, n_mon, cb_rio, dd_rio]), cb_rot])
    cb_desc = W.Checkbox(value=True, description="Descargar la imagen al terminar", indent=False)
    b_gen = W.Button(description="Generar mapa", button_style="primary", icon="map", layout=W.Layout(width="200px"))
    barra = W.FloatProgress(value=0, min=0, max=1, description="Progreso", bar_style="info", layout=W.Layout(width="560px"), style=est)
    etq = W.HTML("<span style='font:12px sans-serif;color:#555'>En espera</span>")
    out = W.Output()

    def prog(f, t=""):
        barra.value = max(0.0, min(1.0, f))
        etq.value = f"<span style='font:12px sans-serif;color:#333'><b>{int(barra.value * 100)} %</b> · {t}</span>"

    def generar(_):
        b_gen.disabled = True; barra.bar_style = "info"; prog(0.0, "Iniciando…")
        with out:
            clear_output(); t0 = time.time()
            try:
                if dd_ll.value == dd_se.value:
                    raise ValueError("Elige dos meses distintos.")
                a0, a1 = sl_anios.value
                arch = mn.generar(dd_prov.value, unidades=tb_u.value, mes_lluvia=dd_ll.value, mes_seca=dd_se.value,
                                  anios=range(a0, a1 + 1), res=dd_res.value, max_nubes=sl_nub.value, formato=dd_fmt.value,
                                  titulo=t_tit.value.strip() or None, subtitulo=t_sub.value.strip() or None,
                                  autor=t_aut.value.strip() or mn.AUTOR,
                                  pueblos=n_pue.value if cb_pue.value else 0, picos=n_pic.value if cb_pic.value else 0,
                                  montanas=n_mon.value if cb_mon.value else 0, rios=dd_rio.value if cb_rio.value else None,
                                  rotulos=cb_rot.value, trabajo=trabajo, salida=carpeta, avance=prog)
                barra.bar_style = "success"; prog(1.0, f"Listo en {time.time() - t0:.0f} s")
                display(IPImage(filename=arch[0], width=1000))
                print("Archivos en", os.path.abspath(carpeta) + ":")
                for a in arch: print("  ", os.path.basename(a))
                if cb_desc.value:
                    try:
                        from google.colab import files
                        files.download(arch[0])
                    except ImportError:
                        pass
            except Exception as e:  # noqa: BLE001
                barra.bar_style = "danger"; prog(barra.value, f"Error: {e}")
                traceback.print_exc()
            finally:
                b_gen.disabled = False

    b_gen.on_click(generar)
    display(W.VBox([dd_prov, W.HBox([dd_ll, dd_se]), sl_anios, tb_u, W.HBox([dd_res, dd_fmt]), sl_nub, t_tit, t_sub, t_aut,
                    capas, cb_desc, b_gen, barra, etq, out]))
