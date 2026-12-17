"""Convert a Blender scene into a web scene: a glTF binary for real-time display plus what NeoBlender's
progressive path tracer needs to refine the same view in the browser.

    blender -b --disable-autoexec scene.blend --python interop/web/blend_to_web.py -- \
        --out web/ [--frame 120] [--lightmap] [--atlas 2048] [--lm-samples 256] [--anim] [--probe x,y,z]

What it writes into --out:
  scene.glb      geometry (modifiers, curves, text and instances made real), materials. Procedural
                 materials are baked with Cycles onto a per-scene UV atlas (TEXCOORD_1): base color,
                 roughness/metallic (glTF ORM), tangent normal (incl. bump), emission.
  lightmap.png   (--lightmap) Cycles diffuse lighting (direct + indirect, no albedo) on the same atlas,
                 sRGB-encoded linear light / `lightmap.scale`: a viewer multiplies albedo by it (three.js
                 lightMap, intensity = pi * scale), so diffuse global illumination matches Cycles.
  probe.hdr      Cycles equirectangular render from inside the scene for reflections (lights included).
  world.hdr      the world alone (HDRI or colour), for the background and the path tracer.
  scene.json     camera (+ sampled film path), lights and world in NeoBlender IR terms (Z-up, Blender
                 energy units), view transform / look / exposure, atlas facts and timings.

Static scenes: everything is baked at --frame. --anim keeps object animation (glTF) and skips lightmaps
for animated objects. Run with --disable-autoexec: scripts embedded in a downloaded .blend never run.
"""
import bpy, json, math, os, sys, time

import numpy as np

T0 = time.time()
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def arg(name, default=None, flag=False):
    if flag:
        return name in argv
    if name in argv:
        return argv[argv.index(name) + 1]
    return default


OUT = os.path.abspath(arg("--out", "web"))
os.makedirs(OUT, exist_ok=True)
FRAME = arg("--frame")
LIGHTMAP = arg("--lightmap", flag=True)
ANIM = arg("--anim", flag=True)
ATLAS = int(arg("--atlas", "2048"))
LM_SAMPLES = int(arg("--lm-samples", "256"))
LM_SEED = int(arg("--lm-seed", "0"))
MAT_SAMPLES = int(arg("--mat-samples", "4"))
BAKE_DEVICE = (arg("--bake-device") or "").upper() or None  # CPU when the GPU is shared with other work
PROBE_SAMPLES = int(arg("--probe-samples", "128"))
PROBE = arg("--probe")
# center: probe inside the scene (dioramas, places). studio: probe at the film camera with only the world and
# the reflection cards (product shots: the object must not reflect its own inside); the path tracer then
# lights with it too, so cards that only show in reflections still show.
PROBE_MODE = arg("--probe-mode", "center")
MAX_TEX = int(arg("--max-tex", "2048"))
WORLD_W = int(arg("--world-width", "2048"))
PATH_STEP = int(arg("--path-step", "2"))
DENSITY_PATH = arg("--density-path", flag=True)
# Far geometry (from the film camera's path) is decimated: full detail within --decimate-near metres.
DECIMATE_NEAR = float(arg("--decimate-near", "0"))
PREVIEW = float(arg("--preview", "0"))  # > 0: also write preview.raw.glb, decimated to this ratio
PREVIEW_TEX = int(arg("--preview-tex", "512"))
PROBE_W = int(arg("--probe-width", "1024"))
SKY_W = int(arg("--sky-width", "4096"))
DENSITY_NEAR = float(arg("--density-near", "5"))
DENSITY_FLOOR = float(arg("--density-floor", "0.06"))
MARGIN = int(arg("--margin", "8"))
log = []


def note(msg):
    t = time.time() - T0
    print(f"[web {t:7.1f}s] {msg}", flush=True)
    log.append([round(t, 1), msg])


sc = bpy.context.scene
vl = bpy.context.view_layer
if FRAME is not None:
    sc.frame_set(int(FRAME))
FRAME = sc.frame_current

# ------------------------------------------------------------------ Cycles on the GPU
sc.render.engine = "CYCLES"
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                for d in prefs.devices:
                    d.use = True
                sc.cycles.device = "GPU"
                note(f"Cycles device {kind}")
                break
        except Exception:
            continue
except Exception as e:
    note(f"Cycles on CPU ({e})")


# ------------------------------------------------------------------ what renders
def _hidden_collections():
    hidden = set()

    def walk(lc, parent_hidden):
        h = parent_hidden or lc.exclude or lc.collection.hide_render
        if h:
            hidden.add(lc.collection.name)
        for c in lc.children:
            walk(c, h)

    walk(vl.layer_collection, False)
    return hidden


HIDDEN_COLLECTIONS = _hidden_collections()


# An animation keeps what any frame shows: parts keyed visible later stay in the file, hidden until then.
ever_shown = set()
if ANIM and sc.frame_end > sc.frame_start:
    for f in range(sc.frame_start, sc.frame_end + 1, 1):
        sc.frame_set(f)
        ever_shown.update(o.name for o in sc.objects if not o.hide_render)
    sc.frame_set(FRAME)


def renders(o):
    if (o.hide_render and o.name not in ever_shown) or o.name not in vl.objects:
        return False
    return not any(c.name in HIDDEN_COLLECTIONS for c in o.users_collection)


GEOM = {"MESH", "CURVE", "FONT", "SURFACE", "META"}
bpy.ops.object.select_all(action="DESELECT")
for o in list(sc.objects):
    if o.type == "EMPTY" and o.instance_type in {"COLLECTION"} and renders(o):
        o.select_set(True)
    elif o.type in GEOM | {"CURVES", "POINTCLOUD"} and renders(o) and (
        o.particle_systems or any(m.type == "NODES" for m in o.modifiers)
    ):
        o.select_set(True)
if bpy.context.selected_objects:
    vl.objects.active = bpy.context.selected_objects[0]
    try:
        bpy.ops.object.duplicates_make_real(use_base_parent=True, use_hierarchy=True)
        note(f"instances made real ({len(bpy.context.selected_objects)} objects)")
    except Exception as e:
        note(f"duplicates_make_real: {e}")

# Everything that renders becomes a plain mesh object (modifiers, curves, text), keeping transforms,
# parents and animation.
keep = [o for o in sc.objects if o.type in GEOM and renders(o)]
bpy.ops.object.select_all(action="DESELECT")
for o in keep:
    try:
        o.hide_set(False)
        o.hide_viewport = False
        o.select_set(True)
    except Exception:
        pass
if keep:
    vl.objects.active = keep[0]
    if not ANIM:
        # shape keys block modifier application; a static bake wants the evaluated shape anyway
        pass
    bpy.ops.object.convert(target="MESH", keep_original=False)
meshes = [o for o in sc.objects if o.type == "MESH" and renders(o)]
meshes = [o for o in meshes if o.data.polygons]
# Reflection cards: invisible to the camera, seen only in reflections. They stay out of the file and show
# up through the reflection probe instead.
cards = [o for o in meshes if not o.visible_camera]
meshes = [o for o in meshes if o.visible_camera]
# Drop what does not render, so nothing hidden ends up in the file.
for o in list(sc.objects):
    if o.type in GEOM | {"CURVES", "POINTCLOUD", "VOLUME", "GPENCIL", "GREASEPENCIL"} and o not in meshes and o not in cards:
        bpy.data.objects.remove(o, do_unlink=True)
note(f"{len(meshes)} mesh objects, {sum(len(o.data.polygons) for o in meshes)} faces")


def camera_stops(n=120):
    """Film camera positions along the timeline (the places a viewer starts from)."""
    if not sc.camera:
        return []
    out = []
    for f in range(sc.frame_start, sc.frame_end + 1, max(1, (sc.frame_end - sc.frame_start) // n)):
        sc.frame_set(f)
        out.append(sc.camera.matrix_world.translation.copy())
    sc.frame_set(FRAME)
    return out


def distance_to(o, stops):
    from mathutils import Vector as _V

    corners = [o.matrix_world @ _V(c) for c in o.bound_box]
    lo_ = _V(map(min, *corners))
    hi_ = _V(map(max, *corners))
    return min(_V([max(lo_[i] - p[i], 0.0, p[i] - hi_[i]) for i in range(3)]).length for p in stops)


STOPS = camera_stops() if (DECIMATE_NEAR > 0 or DENSITY_PATH) else []
if DECIMATE_NEAR > 0 and STOPS:
    before = sum(len(o.data.polygons) for o in meshes)
    for o in meshes:
        d = distance_to(o, STOPS)
        if d <= DECIMATE_NEAR or len(o.data.polygons) < 2000:
            continue
        ratio = max(0.12, DECIMATE_NEAR / d)
        if o.data.users > 1:
            o.data = o.data.copy()
        m = o.modifiers.new("nb_far", "DECIMATE")
        m.ratio = ratio
        m.use_collapse_triangulate = True
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        vl.objects.active = o
        bpy.ops.object.modifier_apply(modifier=m.name)
    note(f"far geometry decimated: {before} -> {sum(len(o.data.polygons) for o in meshes)} faces")

animated = set()
if ANIM:
    for o in meshes:
        p = o
        while p:
            if p.animation_data and (p.animation_data.action or p.animation_data.drivers):
                animated.add(o.name)
                break
            p = p.parent

# Parts the film shows and hides by keyframe (hide_render): glTF has no visibility track, so the
# viewer gets the switches as [frame, visible] lists.
visibility = {}
if ANIM and sc.frame_end > sc.frame_start:
    seen = {o.name: [] for o in meshes}
    for f in range(sc.frame_start, sc.frame_end + 1):
        sc.frame_set(f)
        for o in meshes:
            v = 0 if o.hide_render else 1
            k = seen[o.name]
            if not k or k[-1][1] != v:
                k.append([f, v])
    visibility = {n: k for n, k in seen.items() if len(k) > 1}
    sc.frame_set(FRAME)
    if visibility:
        note(f"{len(visibility)} objects switch visibility during the film")


# ------------------------------------------------------------------ material analysis
def out_surface(mat):
    if not (mat and mat.use_nodes and mat.node_tree):
        return None
    outs = [n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
    act = [n for n in outs if n.is_active_output] or outs
    if not act:
        return None
    s = act[0].inputs["Surface"]
    return act[0], (s.links[0].from_node if s.links else None)


def principled_of(mat):
    """The Principled BSDF that decides the look (through mix/add shaders), else None."""
    r = out_surface(mat)
    if not r or not r[1]:
        return None
    stack, seen = [r[1]], set()
    found = []
    while stack:
        n = stack.pop()
        if n.name in seen:
            continue
        seen.add(n.name)
        if n.bl_idname == "ShaderNodeBsdfPrincipled":
            found.append(n)
        for i in n.inputs:
            if i.type == "SHADER":
                for l in i.links:
                    stack.append(l.from_node)
    return found[0] if found else None


SIMPLE = {
    "ShaderNodeTexImage", "ShaderNodeUVMap", "ShaderNodeMapping", "ShaderNodeTexCoord",
    "ShaderNodeNormalMap", "ShaderNodeSeparateColor", "ShaderNodeSeparateRGB", "ShaderNodeBsdfPrincipled",
    "ShaderNodeOutputMaterial", "NodeFrame", "NodeReroute",
}


def classify(mat):
    """'const' (factors only), 'image' (glTF can say it), 'bake' (procedural / other shaders)."""
    if not (mat and mat.use_nodes and mat.node_tree):
        return "const"
    r = out_surface(mat)
    if not r or not r[1]:
        return "const"
    if r[1].bl_idname != "ShaderNodeBsdfPrincipled":
        return "bake"
    upstream = set()
    stack = [r[1]]
    while stack:
        n = stack.pop()
        for i in n.inputs:
            for l in i.links:
                if l.from_node.name not in upstream:
                    upstream.add(l.from_node.name)
                    stack.append(l.from_node)
    nodes = [mat.node_tree.nodes[n] for n in upstream]
    if not nodes:
        return "const"
    if all(n.bl_idname in SIMPLE for n in nodes):
        return "image"
    return "bake"


def uses_transparency(mat):
    """Transparent BSDF anywhere, or a Principled alpha below one / driven by nodes."""
    if not (mat and mat.use_nodes and mat.node_tree):
        return False
    for n in mat.node_tree.nodes:
        if n.bl_idname == "ShaderNodeBsdfTransparent":
            return True
        if n.bl_idname == "ShaderNodeBsdfPrincipled":
            a = n.inputs["Alpha"]
            if a.links or a.default_value < 0.99:
                return True
    return False


mats = {}
for o in meshes:
    for s in o.material_slots:
        if s.material:
            mats[s.material.name] = s.material
MATERIALS = arg("--materials", "bake")


def simplify(mat):
    """--materials simplify: keep a procedural material's photo texture (and its UVs) instead of baking it
    onto the atlas. For scenes with too many small parts for one atlas (hundreds of thousands of stones):
    the colour grading and per-object variation go, the texture detail stays."""
    p = principled_of(mat)
    if p is None:
        return False
    nt = mat.node_tree
    seen, stack, images = set(), [l.from_node for l in p.inputs["Base Color"].links], []
    while stack:
        n = stack.pop()
        if n.name in seen:
            continue
        seen.add(n.name)
        if n.bl_idname == "ShaderNodeTexImage" and n.image:
            images.append(n)
        for i in n.inputs:
            for l in i.links:
                stack.append(l.from_node)
    if not images:
        return False
    img = max(images, key=lambda n: n.image.size[0] * n.image.size[1])
    # Where does the texture's vector come from? UV maps export as they are; object/generated/box
    # projections (common on modelled-by-script parts without UVs) become a triplanar spec the viewer
    # samples in world space.
    chain, st, uv = set(), [img], False
    while st:
        n = st.pop()
        if n.name in chain:
            continue
        chain.add(n.name)
        if n.bl_idname == "ShaderNodeUVMap":
            uv = True
        if n.bl_idname == "ShaderNodeTexCoord":
            uv = uv or any(o.links and o.name == "UV" for o in n.outputs)
        for i in n.inputs:
            for l in i.links:
                st.append(l.from_node)
    vec = img.inputs["Vector"]
    if img.projection == "BOX" or (vec.links and not uv):
        scale = [1.0, 1.0, 1.0]
        for name in chain:
            n = nt.nodes[name]
            if n.bl_idname == "ShaderNodeMapping" and not n.inputs["Scale"].links:
                scale = [scale[i] * n.inputs["Scale"].default_value[i] for i in range(3)]
        os.makedirs(os.path.join(OUT, "tex"), exist_ok=True)
        fname = "tex/" + "".join(c if c.isalnum() else "-" for c in img.image.name).strip("-") + ".jpg"
        path = os.path.join(OUT, fname)
        if not os.path.exists(path):
            im = img.image.copy()
            im.scale(*[max(1, int(v * min(1.0, TRI_TEX / max(img.image.size)))) for v in img.image.size])
            im.filepath_raw = path
            im.file_format = "JPEG"
            im.save()
            bpy.data.images.remove(im)
        # Colour grading between the photo and the shader (Hue/Saturation/Value), as one brightness factor.
        tint, st2, seen2 = 1.0, [img], set()
        while st2:
            n = st2.pop()
            if n.name in seen2 or n == p:
                continue
            seen2.add(n.name)
            if n.bl_idname == "ShaderNodeHueSaturation":
                vin = n.inputs["Value"]
                if vin.links and vin.links[0].from_node.bl_idname == "ShaderNodeMapRange":
                    mr = vin.links[0].from_node
                    tint *= 0.5 * (mr.inputs["To Min"].default_value + mr.inputs["To Max"].default_value)
                elif not vin.links:
                    tint *= vin.default_value
            for o in n.outputs:
                for l in o.links:
                    st2.append(l.to_node)
        triplanar[mat.name] = {"file": fname, "scale": scale, "tint": round(tint, 4),
                               "blend": float(getattr(img, "projection_blend", 0.2)) or 0.2}
        for l in list(p.inputs["Base Color"].links):
            nt.links.remove(l)
        p.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1)
    else:
        nt.links.new(img.outputs["Color"], p.inputs["Base Color"])
    for k in ("Roughness", "Metallic", "Specular IOR Level"):
        i = p.inputs.get(k)
        if i is not None and i.links and i.links[0].from_node.bl_idname != "ShaderNodeTexImage":
            nt.links.remove(i.links[0])
    n_in = p.inputs["Normal"]
    if n_in.links and n_in.links[0].from_node.bl_idname != "ShaderNodeNormalMap":
        nt.links.remove(n_in.links[0])
    return True


triplanar = {}
TRI_TEX = int(arg("--triplanar-tex", "1024"))
simplified = set()
BAKE_NEAR = float(arg("--bake-near", "0"))
BAKE_NEAR_SIZE = float(arg("--bake-near-size", "20"))
if MATERIALS == "simplify" and BAKE_NEAR > 0 and sc.camera:
    # What the film camera looks at from close by keeps its full procedural material (baked onto the atlas,
    # which these few small objects get to themselves); everything else is simplified.
    from mathutils import Vector as _V

    eye = sc.camera.matrix_world.translation
    near = []
    for o in meshes:
        cs = [o.matrix_world @ _V(c) for c in o.bound_box]
        lo_, hi_ = _V(map(min, *cs)), _V(map(max, *cs))
        d = _V([max(lo_[i] - eye[i], 0.0, eye[i] - hi_[i]) for i in range(3)]).length
        if d <= BAKE_NEAR and (hi_ - lo_).length <= BAKE_NEAR_SIZE:
            near.append(o)
    for o in near:
        if o.data.users > 1:
            o.data = o.data.copy()
        for sl in o.material_slots:
            if sl.material and classify(sl.material) == "bake":
                sl.material = sl.material.copy()
                sl.material.name = sl.material.name.rsplit(".", 1)[0] + " (near)"
                mats[sl.material.name] = sl.material
    note(f"kept full materials near the camera: {', '.join(o.name for o in near)}")
if MATERIALS == "simplify":
    simplified = {n for n, m in mats.items() if classify(m) == "bake" and not n.endswith(" (near)") and simplify(m)}
    note(f"simplified {len(simplified)} materials ({len(triplanar)} triplanar)")
kinds = {n: classify(m) for n, m in mats.items()}
for n in simplified:
    # what is left of a simplified material is either a UV photo texture or constants: never baked
    if kinds[n] == "bake":
        kinds[n] = "image" if n not in triplanar else "const"
        m = principled_of(mats[n])
        for k in ("Roughness", "Metallic", "Normal", "Alpha"):
            i = m.inputs.get(k) if m else None
            if i is not None and i.links and i.links[0].from_node.bl_idname not in ("ShaderNodeTexImage", "ShaderNodeNormalMap"):
                mats[n].node_tree.links.remove(i.links[0])
alpha_mats = {n for n, m in mats.items() if uses_transparency(m)}
# Transparency needs its own bake, so those materials are baked whatever their nodes.
for n in alpha_mats:
    kinds[n] = "bake"
bake_mats = {n for n, k in kinds.items() if k == "bake"}
note("materials: " + ", ".join(f"{k} {sum(1 for v in kinds.values() if v == k)}" for k in ("const", "image", "bake")))

needs_atlas = []
for o in meshes:
    uses_bake = any(s.material and s.material.name in bake_mats for s in o.material_slots)
    lm = LIGHTMAP and o.name not in animated
    if uses_bake or lm:
        needs_atlas.append(o)

# ------------------------------------------------------------------ atlas UVs
if needs_atlas:
    if LIGHTMAP:
        # Lightmaps differ per object: no shared mesh data among lightmapped objects.
        seen = {}
        for o in needs_atlas:
            if o.data.users > 1 or o.data.name in seen:
                o.data = o.data.copy()
            seen[o.data.name] = o
    for o in needs_atlas:
        me = o.data
        if not me.uv_layers:
            me.uv_layers.new(name="UVMap")
        # keep the UV map the textures read (active render) as TEXCOORD_0, drop the rest
        render_uv = next((u for u in me.uv_layers if u.active_render), me.uv_layers[0])
        for u in list(me.uv_layers):
            if u.name != render_uv.name and u.name != "nb_atlas":
                me.uv_layers.remove(u)
        if "nb_atlas" not in me.uv_layers:
            me.uv_layers.new(name="nb_atlas")
        me.uv_layers["nb_atlas"].active = True
        me.uv_layers[0].active_render = True
    bpy.ops.object.select_all(action="DESELECT")
    for o in needs_atlas:
        o.select_set(True)
    vl.objects.active = needs_atlas[0]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=0.0, area_weight=0.0,
                             correct_aspect=True, scale_to_bounds=False)
    # smart_project fills 0..1 per object: give every island the same texel density first.
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    if DENSITY_PATH and sc.camera:
        # Spend texels where the film camera goes: near walls stay sharp, the far range takes few.
        bpy.ops.object.mode_set(mode="OBJECT")
        for o in needs_atlas:
            d = distance_to(o, STOPS)
            w = min(1.0, max(DENSITY_FLOOR, DENSITY_NEAR / max(d, DENSITY_NEAR)))
            uv = o.data.uv_layers["nb_atlas"].data
            a = np.empty(len(uv) * 2, dtype=np.float32)
            uv.foreach_get("uv", a)
            a = a.reshape(-1, 2)
            c = a.mean(axis=0)
            uv.foreach_set("uv", ((a - c) * w + c).ravel())
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        note("atlas density follows the camera path")
    margin = (MARGIN + 2) / ATLAS
    try:
        bpy.ops.uv.pack_islands(udim_source="CLOSEST_UDIM", rotate=True, scale=True, margin_method="FRACTION",
                                margin=margin, shape_method="AABB")
    except TypeError:
        bpy.ops.uv.pack_islands(rotate=True, margin=margin)
    bpy.ops.object.mode_set(mode="OBJECT")
    note(f"atlas UVs for {len(needs_atlas)} objects ({ATLAS}px)")


# ------------------------------------------------------------------ baking helpers
def new_image(name, float_buffer, color=(0, 0, 0, 1)):
    if name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[name])
    img = bpy.data.images.new(name, ATLAS, ATLAS, alpha=False, float_buffer=float_buffer)
    img.generated_color = color
    if not float_buffer:
        img.colorspace_settings.name = "Non-Color"
    return img


def set_targets(img, objs):
    """Make `img` the active Image Texture node in every material of `objs`."""
    added = []
    for o in objs:
        for s in o.material_slots:
            m = s.material
            if not m:
                continue
            if not m.use_nodes:
                m.use_nodes = True
            nt = m.node_tree
            n = nt.nodes.get("nb_bake_target") or nt.nodes.new("ShaderNodeTexImage")
            n.name = "nb_bake_target"
            n.image = img
            nt.nodes.active = n
            added.append(m)
    return added


def bake(kind, img, objs, samples, pass_filter=None):
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
    set_targets(img, objs)
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    vl.objects.active = objs[0]
    kw = dict(type=kind, margin=MARGIN, margin_type="EXTEND", use_clear=True, target="IMAGE_TEXTURES",
              uv_layer="nb_atlas")
    if pass_filter is not None:
        kw["pass_filter"] = pass_filter
    if kind == "NORMAL":
        kw.update(normal_space="TANGENT")
    t = time.time()
    bpy.ops.object.bake(**kw)
    note(f"baked {kind} {sorted(pass_filter or [])} {samples} spp in {time.time() - t:.1f}s")


def pixels(img):
    a = np.empty(img.size[0] * img.size[1] * 4, dtype=np.float32)
    img.pixels.foreach_get(a)
    a = a.reshape(img.size[1], img.size[0], 4)[::-1]  # rows top to bottom
    note(f"  {img.name}: mean {a[..., :3].mean():.4g} max {a[..., :3].max():.4g}")
    return a


def save_png(arr, path, srgb_encode=False):
    """Save float [0,1] RGB(A) rows top-to-bottom as an 8-bit PNG via Blender."""
    h, w = arr.shape[:2]
    a = np.ones((h, w, 4), dtype=np.float32)
    a[..., : arr.shape[2]] = arr[..., :4] if arr.shape[2] >= 3 else arr
    if srgb_encode:
        c = np.clip(a[..., :3], 0, 1)
        a[..., :3] = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)
    img = bpy.data.images.new("nb_save", w, h, alpha=True, float_buffer=False)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(np.ascontiguousarray(a[::-1]).ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


class EmitSwap:
    """Temporarily route Principled inputs (or stand-ins) into an Emission shader on the output: one colour
    socket as is, or up to three scalar sockets packed into R, G, B."""

    def __init__(self, mats_, socket, fallback):
        self.saved = []
        packed = isinstance(socket, (list, tuple))
        for m in mats_:
            r = out_surface(m)
            if not r:
                continue
            out, src = r
            nt = m.node_tree
            made = []
            em = nt.nodes.new("ShaderNodeEmission")
            made.append(em)
            em.inputs["Strength"].default_value = 1.0
            p = principled_of(m)
            if packed:
                cc = nt.nodes.new("ShaderNodeCombineColor")
                made.append(cc)
                for i, (sock, fb) in enumerate(zip(socket, fallback)):
                    inp = p.inputs.get(sock) if p else None
                    if inp is not None and inp.links:
                        nt.links.new(inp.links[0].from_socket, cc.inputs[i])
                    else:
                        cc.inputs[i].default_value = float(inp.default_value if inp is not None else fb(m, src))
                nt.links.new(cc.outputs[0], em.inputs["Color"])
            else:
                inp = p.inputs.get(socket) if p else None
                if inp is not None and inp.links:
                    nt.links.new(inp.links[0].from_socket, em.inputs["Color"])
                else:
                    v = inp.default_value if inp is not None else fallback(m, src)
                    if isinstance(v, float) or not hasattr(v, "__len__"):
                        v = (v, v, v, 1)
                    em.inputs["Color"].default_value = tuple(v)[:3] + (1,)
            old = out.inputs["Surface"].links[0].from_socket if out.inputs["Surface"].links else None
            nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
            self.saved.append((m, out, old, made))

    def restore(self):
        for m, out, old, made in self.saved:
            nt = m.node_tree
            if old is not None:
                nt.links.new(old, out.inputs["Surface"])
            for n in made:
                nt.nodes.remove(n)


class CoordSwap:
    """The bake proxy joins many objects into one, so Object and Generated texture coordinates are read from
    per-vertex attributes that keep each part's own values (procedural patterns stay where they were)."""

    def __init__(self, mats_):
        self.saved = []
        for m in mats_:
            nt = m.node_tree if m and m.use_nodes else None
            if nt is None:
                continue
            attrs = {}

            def attr(name):
                if name not in attrs:
                    a = nt.nodes.new("ShaderNodeAttribute")
                    a.attribute_type = "GEOMETRY"
                    a.attribute_name = name
                    attrs[name] = a
                return attrs[name].outputs["Vector"]

            for n in list(nt.nodes):
                if n.bl_idname == "ShaderNodeTexCoord" and n.object is None:
                    for out_name, name in (("Object", "nb_obj"), ("Generated", "nb_gen")):
                        o = n.outputs[out_name]
                        targets = [l.to_socket for l in o.links]
                        for t in targets:
                            nt.links.new(attr(name), t)
                        if targets:
                            self.saved.append((nt, o, targets))
                elif (n.bl_idname.startswith("ShaderNodeTex") and n.bl_idname not in
                      ("ShaderNodeTexImage", "ShaderNodeTexEnvironment", "ShaderNodeTexCoord")):
                    v = n.inputs.get("Vector")
                    if v is not None and not v.links and not v.hide_value:
                        nt.links.new(attr("nb_gen"), v)
                        self.saved.append((nt, None, [v]))
            self.saved.append((nt, "nodes", list(attrs.values())))

    def restore(self):
        for nt, o, targets in reversed(self.saved):
            if o == "nodes":
                for a in targets:
                    nt.nodes.remove(a)
            elif o is None:
                for t in targets:
                    for l in list(t.links):
                        nt.links.remove(l)
            else:
                for t in targets:
                    nt.links.new(o, t)


def bake_proxy(objs):
    """Join world-space copies of `objs` into one mesh: Cycles then syncs the scene once per pass instead of
    once per object (hundreds of parts took minutes per pass). Originals are hidden while it exists."""
    dups = []
    for o in objs:
        me = o.data.copy()
        n = len(me.vertices)
        co = np.empty(n * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        lo, hi = co.min(axis=0), co.max(axis=0)
        gen = (co - lo) / np.maximum(hi - lo, 1e-6)
        for name, arr in (("nb_obj", co), ("nb_gen", gen)):
            if name in me.attributes:
                me.attributes.remove(me.attributes[name])
            a = me.attributes.new(name, "FLOAT_VECTOR", "POINT")
            a.data.foreach_set("vector", np.ascontiguousarray(arr, dtype=np.float32).ravel())
        d = bpy.data.objects.new("nb_proxy_part", me)
        sc.collection.objects.link(d)
        d.matrix_world = o.matrix_world.copy()
        for i, sl in enumerate(o.material_slots):
            if sl.link == "OBJECT" and i < len(d.material_slots):
                d.material_slots[i].link = "OBJECT"
                d.material_slots[i].material = sl.material
        dups.append(d)
    bpy.ops.object.select_all(action="DESELECT")
    for d in dups:
        d.select_set(True)
    vl.objects.active = dups[0]
    if len(dups) > 1:
        bpy.ops.object.join()
    proxy = vl.objects.active
    proxy.name = "nb_bake_proxy"
    proxy.data.uv_layers["nb_atlas"].active = True
    hidden = [o for o in objs if not o.hide_render]
    for o in hidden:
        o.hide_render = True

    def done():
        for o in hidden:
            o.hide_render = False
        me = proxy.data
        bpy.data.objects.remove(proxy, do_unlink=True)
        bpy.data.meshes.remove(me)

    return proxy, done


class TransparencySwap:
    """Route a mirror of the surface shader to the output: Transparent BSDF -> white emission, Principled ->
    emission of (1 - alpha), every other closure -> black, mix/add shaders kept with their factors. Baking
    EMIT then gives the transparency the renderer sees."""

    CLOSURE_SKIP = {"ShaderNodeMixShader", "ShaderNodeAddShader"}

    def __init__(self, mats_):
        self.saved = []
        for m in mats_:
            r = out_surface(m)
            if not r or not r[1]:
                continue
            out, src = r
            nt = m.node_tree
            made = []

            def emit(value=None, link=None, invert=False):
                e = nt.nodes.new("ShaderNodeEmission")
                made.append(e)
                if link is not None:
                    if invert:
                        mth = nt.nodes.new("ShaderNodeMath")
                        made.append(mth)
                        mth.operation = "SUBTRACT"
                        mth.inputs[0].default_value = 1.0
                        nt.links.new(link, mth.inputs[1])
                        nt.links.new(mth.outputs[0], e.inputs["Color"])
                    else:
                        nt.links.new(link, e.inputs["Color"])
                else:
                    e.inputs["Color"].default_value = (value, value, value, 1)
                return e.outputs["Emission"]

            def mirror(node, depth=0):
                if node is None or depth > 32:
                    return emit(0.0)
                k = node.bl_idname
                if k == "ShaderNodeBsdfTransparent":
                    return emit(1.0)
                if k == "ShaderNodeBsdfPrincipled":
                    a = node.inputs["Alpha"]
                    if a.links:
                        return emit(link=a.links[0].from_socket, invert=True)
                    return emit(1.0 - a.default_value)
                if k in ("ShaderNodeMixShader", "ShaderNodeAddShader"):
                    mix = nt.nodes.new(k)
                    made.append(mix)
                    shader_inputs = [i for i in node.inputs if i.type == "SHADER"]
                    targets = [i for i in mix.inputs if i.type == "SHADER"]
                    if k == "ShaderNodeMixShader":
                        f = node.inputs[0]
                        if f.links:
                            nt.links.new(f.links[0].from_socket, mix.inputs[0])
                        else:
                            mix.inputs[0].default_value = f.default_value
                    for si, ti in zip(shader_inputs, targets):
                        child = si.links[0].from_node if si.links else None
                        nt.links.new(mirror(child, depth + 1), ti)
                    return mix.outputs[0]
                return emit(0.0)

            old = out.inputs["Surface"].links[0].from_socket
            nt.links.new(mirror(src), out.inputs["Surface"])
            self.saved.append((m, out, old, made))

    def restore(self):
        for m, out, old, made in self.saved:
            nt = m.node_tree
            nt.links.new(old, out.inputs["Surface"])
            for n in made:
                nt.nodes.remove(n)


REFLECTIVE = {"ShaderNodeBsdfPrincipled", "ShaderNodeBsdfDiffuse", "ShaderNodeBsdfGlossy",
              "ShaderNodeBsdfGlass", "ShaderNodeBsdfAnisotropic", "ShaderNodeBsdfToon", "ShaderNodeBsdfSheen",
              "ShaderNodeBsdfMetallic", "ShaderNodeSubsurfaceScattering", "ShaderNodeBsdfTranslucent",
              "ShaderNodeBsdfRefraction"}


def fallback_color(m, src):
    # A material with nothing that reflects light (an emitter, emission mixed with transparency like an
    # aurora curtain, a photo shown as light) has no surface colour of its own.
    stack, seen, reflective = [src], set(), None
    while stack:
        n = stack.pop()
        if n is None or n.name in seen:
            continue
        seen.add(n.name)
        if n.bl_idname in REFLECTIVE:
            reflective = n
            break
        for i in n.inputs:
            if i.type == "SHADER":
                stack += [l.from_node for l in i.links]
    if reflective is None:
        return (0.0, 0.0, 0.0, 1.0)
    src = reflective
    if src is not None:
        for k in ("Color", "Base Color"):
            if k in src.inputs:
                return src.inputs[k].default_value
    return m.diffuse_color


def const_fallback(v):
    return lambda m, src: v


# ------------------------------------------------------------------ bake material maps
baked_maps = {}
lm_info = None
bake_objs = [o for o in needs_atlas if any(s.material and s.material.name in bake_mats for s in o.material_slots)]
lm_objs = [o for o in needs_atlas if o.name not in animated] if LIGHTMAP else []
if needs_atlas:
    proxy, proxy_done = bake_proxy(needs_atlas)
    proxy_mats = [s.material for s in proxy.material_slots if s.material]
    # The lightmap first, on the untouched materials (a diffuse bake after the emission swaps came back
    # black on some scenes).
    # ------------------------------------------------------------------ bake the lightmap
    if lm_objs:
        # One long GPU bake (a 4K atlas at hundreds of samples) can outlive the GPU watchdog and come back
        # black: bake in passes of about 200 million samples with different seeds and average them.
        passes = max(1, math.ceil(ATLAS * ATLAS * LM_SAMPLES / 2.0e8))
        if BAKE_DEVICE:
            sc.cycles.device = BAKE_DEVICE
        lm = None
        for i in range(passes):
            sc.cycles.seed = LM_SEED + i
            for attempt in range(3):
                # a fresh image every pass: re-baking into the same one sometimes reads back cleared
                img = new_image(f"nb_lightmap_{i}_{attempt}", True)
                bake("DIFFUSE", img, [proxy], max(1, LM_SAMPLES // passes), {"DIRECT", "INDIRECT"})
                part = pixels(img)[..., :3].copy()
                if part.max() > 0:
                    break
                # A discarded Metal command buffer comes back black: one more try on the GPU, then the CPU.
                device = "GPU" if attempt == 0 and (BAKE_DEVICE or "GPU") == "GPU" else "CPU"
                note(f"empty lightmap pass, baking it again on the {device}")
                sc.cycles.device = device
            sc.cycles.device = BAKE_DEVICE or "GPU"  # one bad pass doesn't send the rest to the CPU
            lm = part if lm is None else lm + part
        lm /= passes
        # A Metal command buffer lost to another process's GPU fault returns an all-black bake: retry,
        # then fall back to the CPU.
        lit = lm[lm.max(axis=2) > 1e-6]
        p99 = float(np.percentile(lit.max(axis=1), 99.5)) if lit.size else 1.0
        scale = max(1e-4, min(float(lm.max()), 1.5 * p99))
        save_png(np.clip(lm / scale, 0, 1), os.path.join(OUT, "lightmap.png"), srgb_encode=True)
        lm_info = {"file": "lightmap.png", "scale": scale, "uv": 1, "objects": len(lm_objs),
                   "clipped": float((lm.max(axis=2) > scale).mean())}
        note(f"lightmap scale {scale:.4g} (p99.5 {p99:.4g})")
    coords = CoordSwap(proxy_mats)
    try:
        if bake_objs:
            sw = EmitSwap(proxy_mats, "Base Color", fallback_color)
            img = new_image("nb_base", True)
            try:
                bake("EMIT", img, [proxy], MAT_SAMPLES)
            finally:
                sw.restore()
            baked_maps["base"] = pixels(img)
            sw = EmitSwap(proxy_mats, ("Roughness", "Metallic"), (const_fallback(0.5), const_fallback(0.0)))
            img = new_image("nb_rm", True)
            try:
                bake("EMIT", img, [proxy], MAT_SAMPLES)
            finally:
                sw.restore()
            rm = pixels(img)
            baked_maps["rough"], baked_maps["metal"] = rm[..., 0], rm[..., 1]
            if alpha_mats:
                sw = TransparencySwap(proxy_mats)
                img = new_image("nb_transparency", True)
                try:
                    bake("EMIT", img, [proxy], MAT_SAMPLES)
                finally:
                    sw.restore()
                baked_maps["alpha"] = 1.0 - np.clip(pixels(img)[..., 0], 0, 1)
            else:
                baked_maps["alpha"] = np.ones(baked_maps["base"].shape[:2], dtype=np.float32)
            img = new_image("nb_normal", True, (0.5, 0.5, 1, 1))
            bake("NORMAL", img, [proxy], MAT_SAMPLES)
            baked_maps["normal"] = pixels(img)
            img = new_image("nb_emission", True)
            bake("EMIT", img, [proxy], MAT_SAMPLES)
            baked_maps["emission"] = pixels(img)
        coords.restore()
        coords = None
    finally:
        if coords is not None:
            coords.restore()
        proxy_done()

# ------------------------------------------------------------------ replace baked materials
for m in mats.values():
    if m.node_tree and "nb_bake_target" in m.node_tree.nodes:
        m.node_tree.nodes.remove(m.node_tree.nodes["nb_bake_target"])

if baked_maps:
    base = baked_maps["base"][..., :3]
    rough = baked_maps["rough"]
    metal = baked_maps["metal"]
    alpha = baked_maps["alpha"]
    save_png(np.clip(base, 0, 1), os.path.join(OUT, "_base.png"), srgb_encode=True)
    orm = np.stack([np.ones_like(rough), np.clip(rough, 0, 1), np.clip(metal, 0, 1)], axis=2)
    save_png(orm, os.path.join(OUT, "_orm.png"))
    save_png(np.clip(baked_maps["normal"][..., :3], 0, 1), os.path.join(OUT, "_normal.png"))
    emi = baked_maps["emission"][..., :3]
    # The bake weights emission by coverage; blending multiplies by alpha again, so undo it once here.
    emi = emi / np.maximum(alpha, 0.05)[..., None]
    # The brightest emitter sets the scale: neon and lamps keep their full strength (8-bit sRGB keeps the
    # dim ones usable).
    emax = float(emi.max()) if (emi > 0).any() else 0.0
    has_emission = emax > 1e-4
    if has_emission:
        save_png(np.clip(emi / emax, 0, 1), os.path.join(OUT, "_emission.png"), srgb_encode=True)
    has_alpha = bool(alpha_mats)

    def load(name, colorspace):
        img = bpy.data.images.load(os.path.join(OUT, name), check_existing=False)
        img.colorspace_settings.name = colorspace
        img.name = name
        return img

    i_base = load("_base.png", "sRGB")
    i_orm = load("_orm.png", "Non-Color")
    i_nrm = load("_normal.png", "Non-Color")
    i_emi = load("_emission.png", "sRGB") if has_emission else None
    if has_alpha:
        a = np.concatenate([np.clip(base, 0, 1), np.clip(alpha, 0, 1)[..., None]], axis=2)
        save_png(a, os.path.join(OUT, "_base.png"), srgb_encode=True)
        i_base.reload()
    replaced = {}
    for name in sorted(bake_mats):
        old = mats[name]
        p = principled_of(old)
        nm = bpy.data.materials.new(old.name + " (baked)")
        nm.use_nodes = True
        nt = nm.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        uv = nt.nodes.new("ShaderNodeUVMap")
        uv.uv_map = "nb_atlas"

        def tex(img):
            t = nt.nodes.new("ShaderNodeTexImage")
            t.image = img
            t.interpolation = "Linear"
            nt.links.new(uv.outputs["UV"], t.inputs["Vector"])
            return t

        tb = tex(i_base)
        nt.links.new(tb.outputs["Color"], bsdf.inputs["Base Color"])
        if name in alpha_mats:
            nt.links.new(tb.outputs["Alpha"], bsdf.inputs["Alpha"])
            try:
                nm.surface_render_method = "BLENDED"
            except Exception:
                nm.blend_method = "BLEND"
        to = tex(i_orm)
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(to.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
        tn = tex(i_nrm)
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.uv_map = "nb_atlas"
        nt.links.new(tn.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
        if i_emi is not None:
            te = tex(i_emi)
            nt.links.new(te.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = emax
        if p is not None:
            for k in ("IOR", "Transmission Weight", "Coat Weight", "Coat Roughness", "Anisotropic", "Anisotropic Rotation"):
                if k in p.inputs and k in bsdf.inputs and not p.inputs[k].links:
                    bsdf.inputs[k].default_value = p.inputs[k].default_value
        replaced[name] = nm
    for o in bake_objs:
        for s in o.material_slots:
            if s.material and s.material.name in replaced:
                s.material = replaced[s.material.name]
    note(f"{len(replaced)} baked materials")

# Big source textures are resized for the web.
for img in bpy.data.images:
    if img.users and img.size[0] > MAX_TEX and img.source == "FILE":
        s = MAX_TEX / max(img.size)
        try:
            img.scale(max(1, int(img.size[0] * s)), max(1, int(img.size[1] * s)))
        except Exception as e:
            note(f"resize {img.name}: {e}")

# ------------------------------------------------------------------ world, probe
w = sc.world
world = {"color": [0.05, 0.05, 0.05], "strength": 1.0, "hdri": None, "rotation_deg": 0.0}
if w is not None and w.use_nodes:
    for n in w.node_tree.nodes:
        if n.bl_idname == "ShaderNodeBackground":
            world["color"] = list(n.inputs["Color"].default_value)[:3]
            world["strength"] = float(n.inputs["Strength"].default_value)
            if n.inputs["Color"].links:
                world["linked"] = True
        if n.bl_idname == "ShaderNodeTexEnvironment" and n.image:
            world["hdri"] = n.image
        if n.bl_idname == "ShaderNodeMapping":
            try:
                world["rotation_deg"] = math.degrees(n.inputs["Rotation"].default_value[2])
            except Exception:
                pass
elif w is not None:
    world["color"] = list(w.color)


def look_matrix_three(cam_obj):
    m = cam_obj.matrix_world
    return m


def render_equirect(path, pos, samples, w_, h_, world_only=False, studio=False, display=False):
    cam_data = bpy.data.cameras.new("nb_pano")
    cam_data.type = "PANO"
    try:
        cam_data.panorama_type = "EQUIRECTANGULAR"
    except Exception:
        cam_data.cycles.panorama_type = "EQUIRECTANGULAR"
    cam = bpy.data.objects.new("nb_pano", cam_data)
    sc.collection.objects.link(cam)
    cam.location = pos
    cam.rotation_euler = (math.pi / 2, 0, -math.pi / 2)  # look along +X, Z up: u=0.5 faces +X
    prev = (sc.camera, sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage,
            sc.render.image_settings.file_format, sc.render.filepath, sc.cycles.samples, sc.cycles.use_denoising,
            sc.render.film_transparent)
    hidden = []
    shown = []
    if world_only or studio:
        for o in sc.objects:
            if (o.type == "MESH" and o not in cards or o.type == "LIGHT" and world_only) and not o.hide_render:
                o.hide_render = True
                hidden.append(o)
        if world_only:
            for o in cards:
                o.hide_render = True
                hidden.append(o)
    if studio:
        for o in cards:
            o.visible_camera = True
            shown.append(o)
    sc.camera = cam
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = w_, h_, 100
    sc.render.image_settings.file_format = "JPEG" if display else "HDR"
    if display:
        sc.render.image_settings.quality = 84
    sc.render.filepath = path
    sc.cycles.samples = samples
    sc.cycles.use_denoising = not world_only
    sc.render.film_transparent = False
    vt = sc.view_settings.view_transform
    if not display:
        sc.view_settings.view_transform = "Standard"
    t = time.time()
    bpy.ops.render.render(write_still=True)
    note(f"{os.path.basename(path)} {w_}x{h_} {samples} spp in {time.time() - t:.1f}s")
    sc.view_settings.view_transform = vt
    for o in hidden:
        o.hide_render = False
    for o in shown:
        o.visible_camera = False
    (sc.camera, sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage,
     sc.render.image_settings.file_format, sc.render.filepath, sc.cycles.samples, sc.cycles.use_denoising,
     sc.render.film_transparent) = prev
    bpy.data.objects.remove(cam, do_unlink=True)


# bounds of what renders
from mathutils import Vector  # noqa: E402

lo = Vector((1e9, 1e9, 1e9))
hi = Vector((-1e9, -1e9, -1e9))
for o in meshes:
    for c in o.bound_box:
        p = o.matrix_world @ Vector(c)
        lo = Vector(map(min, lo, p))
        hi = Vector(map(max, hi, p))
center = (lo + hi) / 2
if PROBE:
    probe_pos = Vector([float(x) for x in PROBE.split(",")])
elif PROBE_MODE == "studio" and sc.camera:
    probe_pos = sc.camera.matrix_world.translation.copy()
elif max(hi - lo) > 200 and sc.camera:
    # A landscape: light and reflect what the visitor stands in, not the middle of the valley.
    probe_pos = sc.camera.matrix_world.translation.copy()
else:
    probe_pos = center.copy()
    probe_pos.z = lo.z + 0.6 * (hi.z - lo.z)


class LightingWorld:
    """Worlds often show the camera one thing and light the scene with another (Light Path 'Is Camera Ray'
    into a Mix Shader). A panorama camera only ever sees the camera branch, so while this is active every
    Light Path output reads 0: the probe and the lighting map get the world as light and reflections see it."""

    def __init__(self):
        self.saved = []
        w = sc.world
        if not (w and w.use_nodes):
            return
        nt = w.node_tree
        for n in list(nt.nodes):
            if n.bl_idname != "ShaderNodeLightPath":
                continue
            for o in n.outputs:
                for l in list(o.links):
                    v = nt.nodes.new("ShaderNodeValue")
                    v.outputs[0].default_value = 0.0
                    to = l.to_socket
                    nt.links.new(v.outputs[0], to)
                    self.saved.append((nt, o, to, v))

    def restore(self):
        for nt, o, to, v in self.saved:
            nt.links.new(o, to)
            nt.nodes.remove(v)

    @property
    def active(self):
        return bool(self.saved)


lighting = LightingWorld()
try:
    render_equirect(os.path.join(OUT, "probe.hdr"), probe_pos, PROBE_SAMPLES, PROBE_W, PROBE_W // 2,
                    studio=PROBE_MODE == "studio")
    split_world = lighting.active
    if split_world:
        render_equirect(os.path.join(OUT, "world_light.hdr"), probe_pos, 32, 256, 128, world_only=True)
finally:
    lighting.restore()
# The path tracer lights with a small linear world map. An HDRI world is also the visible background: that
# one is rendered through the scene's own view transform, look and exposure into a sharp sRGB JPEG, so it
# matches the film without shipping a large float image.
ww = min(WORLD_W, 512) if world["hdri"] else 256
render_equirect(os.path.join(OUT, "world.hdr"), probe_pos, 64 if world["hdri"] else 32, ww, ww // 2, world_only=True)
sky = None
if world["hdri"]:
    render_equirect(os.path.join(OUT, "sky.jpg"), probe_pos, 64, SKY_W, SKY_W // 2, world_only=True, display=True)
    img = bpy.data.images.load(os.path.join(OUT, "sky.jpg"))
    img.scale(1024, 512)
    img.filepath_raw = os.path.join(OUT, "sky.preview.jpg")
    img.file_format = "JPEG"
    img.save()
    bpy.data.images.remove(img)
    sky = {"file": "sky.jpg", "preview": "sky.preview.jpg"}

# ------------------------------------------------------------------ lights, camera
lights = []
for o in sc.objects:
    if o.type != "LIGHT" or not renders(o):
        continue
    L = o.data
    mw = o.matrix_world
    pos = list(mw.translation)
    fwd = (mw.to_3x3() @ Vector((0, 0, -1))).normalized()
    tgt = list(mw.translation + fwd)
    col = list(L.color)
    if L.type == "SUN":
        kind = {"type": "sun", "direction": list(fwd), "angle_deg": math.degrees(L.angle)}
    elif L.type == "AREA":
        sx = L.size * mw.to_scale()[0]
        sy = (L.size_y if L.shape in {"RECTANGLE", "ELLIPSE"} else L.size) * mw.to_scale()[1]
        kind = {"type": "area", "position": pos, "target": tgt, "size": [sx, sy]}
    elif L.type == "SPOT":
        kind = {"type": "spot", "position": pos, "target": tgt, "spot_deg": math.degrees(L.spot_size),
                "blend": L.spot_blend}
    else:
        kind = {"type": "point", "position": pos, "radius": L.shadow_soft_size}
    rec = {"id": o.name, "kind": kind, "color": col, "energy": float(L.energy)}
    if not o.visible_glossy:
        rec["glossy"] = False  # lights surfaces, but no highlight or mirror image (Blender ray visibility)
    lights.append(rec)


def card_emission(o):
    """Emission colour x strength of a reflection card's material (Emission node or Principled)."""
    for sl in o.material_slots:
        m = sl.material
        if not (m and m.use_nodes):
            continue
        for n in m.node_tree.nodes:
            if n.bl_idname == "ShaderNodeEmission":
                c, k = n.inputs["Color"].default_value, n.inputs["Strength"].default_value
                return [c[0] * k, c[1] * k, c[2] * k]
            if n.bl_idname == "ShaderNodeBsdfPrincipled":
                c = n.inputs["Emission Color"].default_value
                k = n.inputs["Emission Strength"].default_value
                if k > 0:
                    return [c[0] * k, c[1] * k, c[2] * k]
    return None


# Reflection cards become area lights: invisible to the camera, seen in reflections, exactly what a
# camera-invisible emitting card is in Cycles. Power P = radiance x pi x area (Cycles area-light units).
scene_center = (lo + hi) / 2
for o in cards:
    em = card_emission(o)
    if not em or max(em) <= 0:
        continue
    mw = o.matrix_world
    corners = [mw @ Vector(c) for c in o.bound_box]
    center = sum(corners, Vector()) / 8
    ax_u = (mw.to_3x3() @ Vector((1, 0, 0)))
    ax_v = (mw.to_3x3() @ Vector((0, 1, 0)))
    sx = o.dimensions.x or ax_u.length * 2 * max(abs(c[0]) for c in o.bound_box)
    sy = o.dimensions.y or ax_v.length * 2 * max(abs(c[1]) for c in o.bound_box)
    n = (mw.to_3x3() @ Vector((0, 0, 1))).normalized()
    if n.dot(scene_center - center) < 0:
        n = -n
    radiance = max(em)
    colour = [c / radiance for c in em]
    lights.append({"id": o.name, "reflection_only": True, "color": colour,
                   "energy": float(radiance * math.pi * sx * sy),
                   "kind": {"type": "area", "position": list(center), "target": list(center + n), "size": [sx, sy]}})


def cam_record(cam):
    mw = cam.matrix_world
    pos = mw.translation
    fwd = (mw.to_3x3() @ Vector((0, 0, -1))).normalized()
    up = (mw.to_3x3() @ Vector((0, 1, 0))).normalized()
    d = cam.data
    aspect = sc.render.resolution_x * sc.render.pixel_aspect_x / (sc.render.resolution_y * sc.render.pixel_aspect_y)
    sw = d.sensor_width
    if d.sensor_fit == "VERTICAL" or (d.sensor_fit == "AUTO" and aspect < 1):
        fov_y = 2 * math.atan(d.sensor_height / 2 / d.lens) if d.sensor_fit == "VERTICAL" else 2 * math.atan(sw / 2 / d.lens)
        if d.sensor_fit == "AUTO":
            fov_y = 2 * math.atan(sw / 2 / d.lens)
    else:
        fov_x = 2 * math.atan(sw / 2 / d.lens)
        fov_y = 2 * math.atan(math.tan(fov_x / 2) / aspect)
    focus = None
    if d.dof.use_dof:
        focus = d.dof.focus_distance
        if d.dof.focus_object:
            focus = (d.dof.focus_object.matrix_world.translation - pos).length
    return {
        "position": [round(v, 5) for v in pos],
        "forward": [round(v, 5) for v in fwd],
        "up": [round(v, 5) for v in up],
        "fov_y_deg": round(math.degrees(fov_y), 4),
        "lens_mm": d.lens,
        "fstop": d.dof.aperture_fstop if d.dof.use_dof else None,
        "focus": focus,
        # Orthographic cameras: the viewer and the path tracer stand far back with a long lens.
        "ortho_scale": d.ortho_scale if d.type == "ORTHO" else None,
    }


camera = None
path = []
if sc.camera:
    camera = cam_record(sc.camera)
    if not ANIM or True:
        for f in range(sc.frame_start, sc.frame_end + 1, PATH_STEP):
            sc.frame_set(f)
            r = cam_record(sc.camera)
            # Focus distance and f-stop ride along: films pull focus as the camera moves.
            path.append([f] + r["position"] + r["forward"] + r["up"] + [r["fov_y_deg"],
                         round(r["focus"], 4) if r["focus"] else -1, r["fstop"] or 0])
        sc.frame_set(FRAME)
    if len(set(tuple(p[1:]) for p in path)) <= 1:
        path = []

# ------------------------------------------------------------------ glTF
# Objects whose materials are all baked or constant no longer read their own UVs: keep only the atlas
# (one float UV set instead of two). The viewer reads the lightmap from the last UV set.
image_mats = {n for n, k in kinds.items() if k == "image"}
dropped = 0
for o in needs_atlas:
    if any(sl.material and sl.material.name in image_mats for sl in o.material_slots):
        continue
    me = o.data
    for u in [u for u in me.uv_layers if u.name != "nb_atlas"]:
        me.uv_layers.remove(u)
        dropped += 1
if dropped:
    note(f"dropped {dropped} unused UV sets")
bpy.ops.object.select_all(action="DESELECT")
for o in meshes:
    try:
        o.select_set(True)
    except Exception:
        pass
glb = os.path.join(OUT, "scene.raw.glb")
kw = dict(filepath=glb, export_format="GLB", use_selection=True, export_apply=True, export_texcoords=True,
          export_normals=True, export_materials="EXPORT", export_cameras=False, export_lights=False,
          export_yup=True, export_animations=bool(ANIM and animated), export_image_format="WEBP",
          export_image_quality=88)
if ANIM and animated:
    # SCENE mode samples everything that moves (actions, drivers, constraints) into one timeline.
    kw.update(export_animation_mode="SCENE", export_frame_range=True, export_force_sampling=True,
              export_frame_step=PATH_STEP, export_optimize_animation_size=True)
try:
    bpy.ops.export_scene.gltf(**kw)
except TypeError as e:
    note(f"gltf option fallback: {e}")
    for k in ("export_image_quality", "export_optimize_animation_size", "export_animation_mode", "export_frame_step"):
        kw.pop(k, None)
    bpy.ops.export_scene.gltf(**kw)
note(f"scene.raw.glb {os.path.getsize(glb) / 1e6:.1f} MB")

if PREVIEW > 0:
    # A small first stage: decimated geometry and PREVIEW_TEX textures, shown while the full file streams.
    for o in meshes:
        if len(o.data.polygons) < 400:
            continue
        m = o.modifiers.new("nb_preview", "DECIMATE")
        m.ratio = PREVIEW
        m.use_collapse_triangulate = True
    for img in bpy.data.images:
        if img.users and max(img.size) > PREVIEW_TEX and img.source in {"FILE", "GENERATED"}:
            s_ = PREVIEW_TEX / max(img.size)
            img.scale(max(1, int(img.size[0] * s_)), max(1, int(img.size[1] * s_)))
    pkw = dict(kw)
    pkw.update(filepath=os.path.join(OUT, "preview.raw.glb"), export_animations=False)
    for k in ("export_animation_mode", "export_frame_range", "export_force_sampling", "export_frame_step",
              "export_optimize_animation_size"):
        pkw.pop(k, None)
    bpy.ops.export_scene.gltf(**pkw)
    note(f"preview.raw.glb {os.path.getsize(pkw['filepath']) / 1e6:.1f} MB")

for name in ("_base.png", "_orm.png", "_normal.png", "_emission.png"):
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        os.remove(p)

vs = sc.view_settings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tonemap_lut import write_lut  # noqa: E402
from planar import planar_materials  # noqa: E402

tonemap = write_lut(sc, os.path.join(OUT, "tonemap.png"))
info = {
    "format": "neoblender-web-v1",
    "source": bpy.data.filepath and os.path.basename(bpy.data.filepath),
    "blender": bpy.app.version_string,
    "frame": FRAME,
    "fps": sc.render.fps / sc.render.fps_base,
    "frames": [sc.frame_start, sc.frame_end],
    "resolution": [sc.render.resolution_x, sc.render.resolution_y],
    "engine": "EEVEE" if "EEVEE" in str(bpy.data.scenes[0].get("nb_engine", "")) else None,
    "view": {"transform": vs.view_transform, "look": vs.look, "exposure": vs.exposure, "gamma": vs.gamma},
    # The view as a lookup table (tonemap_lut.py): viewers show exactly Blender's colour management.
    "tonemap": tonemap,
    # Wet ground and other flat, smooth materials the viewer mirrors the scene in (planar.py).
    "planar": {"materials": [] if animated else planar_materials(sc, meshes)},
    "camera": camera,
    "unit_scale": sc.unit_settings.scale_length,
    "path": {"step": PATH_STEP, "fields": "frame,pos3,fwd3,up3,fov_y_deg,focus,fstop", "keys": path},
    "lights": lights,
    "world": {"color": world["color"], "strength": world["strength"], "file": "world.hdr",
              "hdri": bool(world["hdri"]), "rotation_deg": world["rotation_deg"], "sky": sky},
    "probe": {"file": "probe.hdr", "position": list(probe_pos), "mode": PROBE_MODE},
    # What the path tracer lights with: the world, or the studio probe (world + reflection cards).
    # What lights the scene: the world's lighting branch when it differs from what the camera sees.
    "trace_world": "world_light.hdr" if split_world else "world.hdr",
    "cards": [o.name for o in cards],
    # Materials the viewer textures in world space (box / object projections without UVs).
    "triplanar": triplanar,
    "lightmap": lm_info,
    "atlas": {"size": ATLAS, "objects": len(needs_atlas), "baked_materials": sorted(bake_mats),
              "transparent_materials": sorted(alpha_mats)},
    "bounds": [list(lo), list(hi)],
    "animated": sorted(animated),
    "visibility": visibility,
    # The film's motion blur, for the viewer's still frame (shutter in frames).
    "motion_blur": ({"shutter": sc.render.motion_blur_shutter, "position": sc.render.motion_blur_position}
                    if ANIM and animated and sc.render.use_motion_blur else None),
    "stats": {"objects": len(meshes), "faces": sum(len(o.data.polygons) for o in meshes),
              "materials": {k: sum(1 for v in kinds.values() if v == k) for k in ("const", "image", "bake")}},
    "log": log,
}
with open(os.path.join(OUT, "scene.json"), "w") as f:
    json.dump(info, f, indent=1)
note("done")
