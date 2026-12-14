"""Se ejecuta DENTRO de Blender:  blender -b -P render_bl.py -- params.json   (o:  python render_bl.py params.json  con el módulo bpy)."""
import sys, json, math, numpy as np, bpy
from mathutils import Vector
P = json.load(open(sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else sys.argv[1]))
out, RW, SAMP, STEP = P["salida"], P["ancho"], P["muestras"], P["paso"]
AZ, EL, EX, SUN, AMB = P["azimut"], P["elevacion"], P["exageracion"], P["sol"], P["ambiente"]
meta = json.load(open(P["carpeta"] + "/meta.json")); cs = meta["cs"]
z = np.load(P["carpeta"] + "/height.npy")[::STEP, ::STEP]; h, w = z.shape; csx = cs * STEP
z = (z - float(P.get("zmin", 0))) * EX
Wm, Hm = (w - 1) * csx, (h - 1) * csx
bpy.ops.wm.read_factory_settings(use_empty=True)
xs = np.arange(w, dtype=np.float32) * csx; ys = (h - 1 - np.arange(h, dtype=np.float32)) * csx
X, Y = np.meshgrid(xs, ys)
verts = np.stack([X, Y, z], -1).reshape(-1, 3).astype(np.float32)
idx = np.arange(h * w).reshape(h, w)
quads = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4).astype(np.int32)
me = bpy.data.meshes.new("t"); me.vertices.add(len(verts)); me.vertices.foreach_set("co", verts.ravel())
me.loops.add(len(quads) * 4); me.loops.foreach_set("vertex_index", quads.ravel())
me.polygons.add(len(quads)); me.polygons.foreach_set("loop_start", np.arange(0, len(quads) * 4, 4, dtype=np.int32))
me.polygons.foreach_set("loop_total", np.full(len(quads), 4, np.int32)); me.update(calc_edges=True)
me.polygons.foreach_set("use_smooth", np.ones(len(quads), bool))
ob = bpy.data.objects.new("terreno", me); bpy.context.scene.collection.objects.link(ob)
# material: mapa de color con alfa (la provincia) -> fuera de ella es transparente
mat = bpy.data.materials.new("m"); mat.use_nodes = True; nt = mat.node_tree; nt.nodes.clear()
tc = nt.nodes.new("ShaderNodeTexCoord"); im = nt.nodes.new("ShaderNodeTexImage")
im.image = bpy.data.images.load(P["carpeta"] + "/color.png"); im.interpolation = "Linear"; im.extension = "EXTEND"
pb = nt.nodes.new("ShaderNodeBsdfPrincipled"); pb.inputs["Roughness"].default_value = P.get("rugosidad", 0.95)
for nombre in ("Specular IOR Level", "Specular"):
    if nombre in pb.inputs: pb.inputs[nombre].default_value = P.get("especular", 0.05); break
if P.get("emision"):                                         # brillo propio donde la imagen emision.png no es negro (partes altas blancuzcas incluso en sombra)
    ie = nt.nodes.new("ShaderNodeTexImage"); ie.image = bpy.data.images.load(P["carpeta"] + "/emision.png"); ie.interpolation = "Linear"; ie.extension = "EXTEND"
    nt.links.new(tc.outputs["Generated"], ie.inputs["Vector"])
    nt.links.new(ie.outputs["Color"], pb.inputs["Emission Color" if "Emission Color" in pb.inputs else "Emission"]); pb.inputs["Emission Strength"].default_value = P["emision"]
tp = nt.nodes.new("ShaderNodeBsdfTransparent"); mx = nt.nodes.new("ShaderNodeMixShader"); o = nt.nodes.new("ShaderNodeOutputMaterial")
nt.links.new(tc.outputs["Generated"], im.inputs["Vector"]); nt.links.new(im.outputs["Color"], pb.inputs["Base Color"])
nt.links.new(im.outputs["Alpha"], mx.inputs["Fac"]); nt.links.new(tp.outputs[0], mx.inputs[1]); nt.links.new(pb.outputs[0], mx.inputs[2])
nt.links.new(mx.outputs[0], o.inputs["Surface"]); ob.data.materials.append(mat)
# suelo que solo recibe la sombra
pl = None
if P.get("suelo", True):
    bpy.ops.mesh.primitive_plane_add(size=1, location=(Wm / 2, Hm / 2, -P.get("separacion_m", 5))); pl = bpy.context.object; pl.scale = (Wm * 4, Hm * 4, 1)
    pl.is_shadow_catcher = True
# sol
sun = bpy.data.lights.new("sol", "SUN"); sun.energy = SUN; sun.angle = math.radians(P.get("sol_ang", 6))
so = bpy.data.objects.new("sol", sun); bpy.context.scene.collection.objects.link(so)
a, e = math.radians(AZ), math.radians(EL)
so.rotation_euler = (-Vector((math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)))).to_track_quat("-Z", "Y").to_euler()
# cámara ortográfica cenital; más margen a la izquierda para la sombra
mf = P.get("marco", [1.35, 1.12]); FW, FH = mf[0] * Wm, mf[1] * Hm
cam = bpy.data.cameras.new("c"); cam.type = "ORTHO"; cam.ortho_scale = max(FW, FH); cam.clip_start = 10; cam.clip_end = 100000
co = bpy.data.objects.new("c", cam); bpy.context.scene.collection.objects.link(co); co.location = (Wm / 2 - P.get("desplaza", 0.10) * Wm, Hm / 2 + P.get("camara_dy", 0.0) * Hm, 40000)
sc = bpy.context.scene; sc.camera = co
sc.render.engine = "CYCLES"; sc.cycles.samples = SAMP; sc.cycles.use_denoising = True
try: sc.cycles.denoiser = "OPENIMAGEDENOISE"
except Exception: pass
sc.cycles.device = "CPU"; dispositivo = "CPU (no se pidió GPU)"
if P.get("gpu"):                                            # Colab con GPU: primero OptiX, si no CUDA
    dispositivo = "CPU (Blender no encontró una GPU OptiX ni CUDA)"
    try:
        pr = bpy.context.preferences.addons["cycles"].preferences
        for tipo in ("OPTIX", "CUDA"):
            try:
                pr.compute_device_type = tipo
                try: pr.refresh_devices()
                except Exception: pr.get_devices()
                gp = [d for d in pr.devices if d.type == tipo]
                if gp:
                    for d in pr.devices: d.use = d.type == tipo
                    sc.cycles.device = "GPU"; dispositivo = f"GPU {tipo} ({', '.join(sorted(set(d.name for d in gp)))})"; break
            except Exception as ex: print("no se pudo usar", tipo, ":", ex)
    except Exception as ex: print("sin GPU:", ex)
print("DISPOSITIVO:", dispositivo, flush=True)                # lo lee mapa_blender.informar_dispositivo()
sc.render.film_transparent = True
sc.render.resolution_x = RW; sc.render.resolution_y = int(round(RW * FH / FW)); sc.render.resolution_percentage = 100
sc.render.threads = 0
sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"
wd = bpy.data.worlds.new("w"); wd.use_nodes = True; bg = wd.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (*P.get("mundo", [1, 1, 1]), 1); bg.inputs["Strength"].default_value = AMB; sc.world = wd
sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"; sc.render.filepath = out
bpy.ops.render.render(write_still=True)
if P.get("alfa_salida"):                                    # segunda pasada: solo el terreno (sin suelo), para separar sombra y relieve
    if pl is not None: pl.is_shadow_catcher = False; pl.hide_render = True
    sc.cycles.samples = 8; sc.cycles.use_denoising = False; sc.render.filepath = P["alfa_salida"]
    bpy.ops.render.render(write_still=True)
print("RENDER OK", sc.render.resolution_x, sc.render.resolution_y)
