"""Render NeoBlender's procedural node graphs in Blender (emission = texture Fac) and compare
with the Rust ports (cargo test -p neoblender-render dump_tex_grid -- --ignored writes /tmp/hb_tex_grid.json).
Run: blender -b --factory-startup --python bench/tools/check_tex_parity.py"""
import bpy, json, math
N = 96
ZOFF = 0.37

def setup():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 1
    sc.cycles.use_denoising = False; sc.cycles.pixel_filter_type = 'BOX'; sc.cycles.filter_width = 0.01
    sc.cycles.use_adaptive_sampling = False
    sc.view_settings.view_transform = 'Standard'
    sc.render.resolution_x = N; sc.render.resolution_y = N
    w = bpy.data.worlds.new("W"); sc.world = w; w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[1].default_value = 0
    bpy.ops.mesh.primitive_plane_add(size=2.0)
    cd = bpy.data.cameras.new("c"); cd.type = 'ORTHO'; cd.ortho_scale = 2.0
    co = bpy.data.objects.new("c", cd); co.location = (0, 0, 1); sc.collection.objects.link(co); sc.camera = co
    return sc, bpy.context.active_object

def graph(kind):
    sc, plane = setup()
    m = bpy.data.materials.new(kind); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear(); L = nt.links
    tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Location"].default_value = (0, 0, ZOFF)
    L.new(tc.outputs["Object"], mp.inputs["Vector"])
    if kind == "noise":
        t = nt.nodes.new("ShaderNodeTexNoise"); t.inputs["Scale"].default_value = 8; t.inputs["Detail"].default_value = 4; t.inputs["Roughness"].default_value = 0.55
    elif kind == "brushed":
        mp.inputs["Scale"].default_value = (35, 35 * 0.08, 35)
        mp.inputs["Location"].default_value = (0, 0, ZOFF * 35)
        t = nt.nodes.new("ShaderNodeTexNoise"); t.inputs["Scale"].default_value = 1; t.inputs["Detail"].default_value = 8; t.inputs["Roughness"].default_value = 0.65
    elif kind == "rings":
        mp.inputs["Scale"].default_value = (1, 1, 0.22)
        mp.inputs["Location"].default_value = (0, 0, ZOFF * 0.22)
        t = nt.nodes.new("ShaderNodeTexWave"); t.wave_type = 'RINGS'; t.rings_direction = 'Z'; t.wave_profile = 'SIN'
        t.inputs["Scale"].default_value = 6; t.inputs["Distortion"].default_value = 14 * 0.45
        t.inputs["Detail"].default_value = 4.5; t.inputs["Detail Scale"].default_value = 2.0; t.inputs["Detail Roughness"].default_value = 0.55
    elif kind == "wood":
        mp.inputs["Scale"].default_value = (0.5, 14, 14)
        mp.inputs["Location"].default_value = (0, 0, ZOFF * 14)
        t = nt.nodes.new("ShaderNodeTexNoise"); t.inputs["Scale"].default_value = 6
        t.inputs["Detail"].default_value = 4.5; t.inputs["Roughness"].default_value = 0.55
    elif kind == "bands":
        t = nt.nodes.new("ShaderNodeTexWave"); t.wave_type = 'BANDS'; t.bands_direction = 'DIAGONAL'; t.wave_profile = 'SIN'
        t.inputs["Scale"].default_value = 4; t.inputs["Distortion"].default_value = 8.5
        t.inputs["Detail"].default_value = 6; t.inputs["Detail Scale"].default_value = 2.0; t.inputs["Detail Roughness"].default_value = 0.6
    else:
        t = nt.nodes.new("ShaderNodeTexChecker"); t.inputs["Scale"].default_value = 2
        t.inputs["Color1"].default_value = (1, 1, 1, 1); t.inputs["Color2"].default_value = (0, 0, 0, 1)
    L.new(mp.outputs["Vector"], t.inputs["Vector"])
    em = nt.nodes.new("ShaderNodeEmission"); out = nt.nodes.new("ShaderNodeOutputMaterial")
    fac = t.outputs["Fac"] if "Fac" in t.outputs else t.outputs[1]
    L.new(fac, em.inputs["Strength"]); L.new(em.outputs[0], out.inputs[0])
    plane.data.materials.append(m)
    sc.render.image_settings.file_format = 'OPEN_EXR'; sc.render.filepath = f'/tmp/texpar_{kind}.exr'
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(f'/tmp/texpar_{kind}.exr'); px = list(img.pixels)
    # Blender pixels are bottom-up; convert to top-down rows
    return [px[((N - 1 - j) * N + i) * 4] for j in range(N) for i in range(N)]

hb = json.load(open('/tmp/hb_tex_grid.json'))
for kind in ["noise", "brushed", "rings", "wood", "bands", "checker"]:
    b = graph(kind); h = hb[kind]
    d = [abs(x - y) for x, y in zip(b, h)]
    d_sorted = sorted(d)
    print(f"TEXPARITY {kind:8s} mean|d|={sum(d)/len(d):.2e} p99={d_sorted[int(0.99*len(d))]:.2e} max={max(d):.2e}  blender_mean={sum(b)/len(b):.4f} hb_mean={sum(h)/len(h):.4f}")
