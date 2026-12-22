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
import bpy, bmesh, json, math, os, sys, time, zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake_checks import Passes, emitting_ids, material_means  # noqa: E402
from cutouts import drawn_as  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402
from flat_styles import (CULL, Lit, Occlusion, Unlit, explicit_emission, for_eevee, reads_back,  # noqa: E402
                         reads_shader, sky_light, take_off_shell, trees)
from legacy import modernize  # noqa: E402
from near_light import small_islands, smooth  # noqa: E402
from no_zero import NoZero  # noqa: E402
from clip_wall import turn_away  # noqa: E402
from bump_loss import Unbumped, bumpy, losses  # noqa: E402
from node_groups import open_groups  # noqa: E402
from portal import apply as apply_portals, find as find_portals  # noqa: E402
from rays import Unseen, unseen  # noqa: E402
from light_nodes import blackbody, light_shader  # noqa: E402
from density import claimed_twice, face_weights, grid, shorten, split_pages, uv_islands  # noqa: E402
from facing import behind, drawn_part, patches, viewpoints  # noqa: E402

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
MAT_SAMPLES = int(arg("--mat-samples", "16"))  # cloth finer than a texel came out in patches at 4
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
DENSITY_VIEW = not arg("--no-density-view", flag=True)  # with --orbit-limit: texels go where a visitor sees them
DENSITY_NEAR = float(arg("--density-near", "5"))
DENSITY_FLOOR = float(arg("--density-floor", "0.06"))
# Texels baked past each island's edge. Every island pays for it on all sides: at 8, a scene of small parts kept
# its atlas for the gaps (Cozy Kitchen: 35,515 islands on 2% of the page). What is left between is filled in.
MARGIN = int(arg("--margin", "2"))
# Several atlas pages (material maps and lightmap each), objects split between them by surface area, for scenes
# too big for one: each page gets the full --atlas resolution.
PAGES = max(1, int(arg("--pages", "1")))
# Sets built for one camera: the viewer keeps the orbit within this many degrees of the film's view.
ORBIT_LIMIT = float(arg("--orbit-limit", "0"))
PIVOT = float(arg("--pivot", "0"))  # metres in front of the camera the orbit turns around (0: see pivot.py)
# Lightmaps go through OIDN (Blender's compositor Denoise node): a few hundred samples per texel left dark scenes
# lit by small lamps speckled.
LM_DENOISE = not arg("--no-lm-denoise", flag=True)
log = []


def note(msg):
    t = time.time() - T0
    print(f"[web {t:7.1f}s] {msg}", flush=True)
    log.append([round(t, 1), msg])


sc = bpy.context.scene
# The bakes and the export read the view layer the file was left on, renders the ones switched on: the Barcelona Pavilion
# opens on a layer that is off and paints everything matte white, and every colour baked black.
if not bpy.context.view_layer.use and any(v.use for v in sc.view_layers):
    bpy.context.window.view_layer = next(v for v in sc.view_layers if v.use)
vl = bpy.context.view_layer
if FRAME is not None:
    sc.frame_set(int(FRAME))
FRAME = sc.frame_current

# ------------------------------------------------------------------ Cycles on the GPU
EEVEE = sc.render.engine != "CYCLES"  # what the scene was made for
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


# What things are scattered on is often not drawn itself (Object > Instancing > Show Instancer > Render off).
# Blender leaves it out only while it scatters; made real, it would lie there as a plain white plate.
not_drawn = set()


def renders(o):
    if (o.hide_render and o.name not in ever_shown) or o.name not in vl.objects or o.name in not_drawn:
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
    before = set(sc.objects)
    plates = {o.name for o in bpy.context.selected_objects if o.type in GEOM and not o.show_instancer_for_render
              and (o.particle_systems or o.instance_type != "NONE")}
    try:
        bpy.ops.object.duplicates_make_real(use_base_parent=True, use_hierarchy=True)
        note(f"instances made real ({len(bpy.context.selected_objects)} objects)")
        not_drawn |= plates
        if plates:
            note(f"not drawn, only scattered on: {', '.join(sorted(plates))}")
        # The mesh a curve's or a text's nodes make counts as an instance of it: it came out here and once more below.
        # Two copies in one place shade each other (DOGWALK's patches of snow were black).
        twice = [c for c in set(sc.objects) - before
                 if c.parent in before and c.type != "MESH" and c.data is not None and c.data == c.parent.data]
        for c in twice:
            bpy.data.objects.remove(c, do_unlink=True)
        if twice:
            note(f"{len(twice)} curves with nodes came out twice: one copy kept")
    except Exception as e:
        note(f"duplicates_make_real: {e}")

# Collection instances from a linked library (Classroom's desks and lamps) bring linked meshes and materials.
# Linked data is read-only: the older-shader fold and the material bakes never reached it, and the desks baked
# grey. Everything that renders is made local.
_linked = [o for o in sc.objects if renders(o) and (
    o.library or getattr(o.data, "library", None) or any(s.material and s.material.library for s in o.material_slots))]
if _linked:
    bpy.ops.object.select_all(action="DESELECT")
    for o in _linked:
        try:
            o.select_set(True)
        except Exception:
            pass
    if bpy.context.selected_objects:
        vl.objects.active = bpy.context.selected_objects[0]
        try:
            bpy.ops.object.make_local(type="ALL")
            note(f"linked data made local ({len(_linked)} objects)")
        except Exception as e:
            note(f"make_local: {e}")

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
# A part without a material is a matte light grey in Cycles. In the file it had no light either: a wall and six posts of
# the Barcelona Pavilion were a flat grey.
bare = [o for o in meshes if not o.material_slots or any(sl.material is None for sl in o.material_slots)]
if bare:
    plain = bpy.data.materials.new("nb_plain")
    plain.use_nodes = True
    for name, v in (("Base Color", (0.8, 0.8, 0.8, 1)), ("Roughness", 1.0), ("Specular IOR Level", 0.0)):
        plain.node_tree.nodes["Principled BSDF"].inputs[name].default_value = v
    for o in bare:
        if not o.material_slots:
            o.data.materials.append(plain)
        for sl in o.material_slots:
            if sl.material is None:
                sl.material = plain
    note(f"{len(bare)} parts without a material get Cycles' grey: " + ", ".join(o.name for o in bare[:8]))
# Reflection cards: invisible to the camera, seen only in reflections. They stay out of the file and show
# up through the reflection probe instead.
cards = [o for o in meshes if not o.visible_camera]
meshes = [o for o in meshes if o.visible_camera]
# Drop what does not render, so nothing hidden ends up in the file. What hangs on a dropped object stays where it
# is: Classroom's window blinds are children of planes without faces, and without them all eight fell in one place
# near the room's origin, leaving the windows bare and the sun in the room.
doomed = {o for o in sc.objects
          if o.type in GEOM | {"CURVES", "POINTCLOUD", "VOLUME", "GPENCIL", "GREASEPENCIL"}
          and o not in meshes and o not in cards}
if ANIM:
    # Its motion may be what moves them: a dropped object with children left stays (it has nothing to show).
    def carries(o):
        return any(c not in doomed or carries(c) for c in o.children)

    doomed = {o for o in doomed if not carries(o)}
vl.update()
orphans = [(c, c.matrix_world.copy()) for o in doomed for c in o.children if c not in doomed]
for c, m in orphans:
    c.parent = None
    c.matrix_world = m
if orphans:
    note(f"{len(orphans)} objects keep their place without a parent that doesn't render")
for o in doomed:
    bpy.data.objects.remove(o, do_unlink=True)
note(f"{len(meshes)} mesh objects, {sum(len(o.data.polygons) for o in meshes)} faces")
if not ANIM:
    # The glTF exporter puts armatures in their rest pose, and what hangs on a bone went there with it: DOGWALK's girl
    # lost her head and nose to a place near the origin.
    held = [o for o in meshes if o.parent and o.parent_type == "BONE"]
    for o in held:
        m = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = m
    if held:
        note(f"{len(held)} parts on bones stay where the pose has them")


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
        if n.bl_idname == "ShaderNodeBsdfTransparent" and n.name != CULL:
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
# Back faces left out: EEVEE does, Cycles never. The file says so too (glTF's doubleSided).
culled = {n for n, m in mats.items() if EEVEE and for_eevee(m)}
for n, m in mats.items():
    m.use_backface_culling = n in culled
if culled:
    note(f"{len(culled)} materials show no back faces")
    if not ANIM:
        shells = [x for o in meshes if (x := take_off_shell(o, culled))]
        meshes += shells
        if shells:
            note(f"{len(shells)} outline shells made parts of their own")
opened = [n for n, m in mats.items() if open_groups(m)]
if opened:
    note(f"{len(opened)} materials keep their shader in a node group: opened")
plugged = [n for n, m in mats.items() if explicit_emission(m)]
if plugged:
    note(f"{len(plugged)} materials plug a colour into the output: it is their light")
# Graded through EEVEE's Shader to RGB (flat_styles.py).
graded = {n for n, m in mats.items() if reads_shader(m)}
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
# Sky portals (window cards lighting the room with the sky): found now, while the slots still hold the original
# materials; they light the bakes and give way to the world afterwards (portal.py).
try:
    # Cards hidden from the camera (only lighting) count too.
    portals = find_portals([o for o in sc.objects if o.type == "MESH" and renders(o) and o.data.polygons])
except Exception as e:  # a check that fails leaves the scene as it was
    portals = None
    note(f"sky portal check skipped: {e}")
note("materials: " + ", ".join(f"{k} {sum(1 for v in kinds.values() if v == k)}" for k in ("const", "image", "bake")))

needs_atlas = []
for o in meshes:
    uses_bake = any(s.material and s.material.name in bake_mats for s in o.material_slots)
    lm = LIGHTMAP and o.name not in animated
    if uses_bake or lm:
        needs_atlas.append(o)


def orbit_centre(lo, hi):
    """The point the viewer's orbit turns around: its own rule, the middle of the box, unless pivot.py says otherwise."""
    at = sc.camera.matrix_world.translation
    return (lo + hi) / 2 if not PIVOT else np.array(
        at + (sc.camera.matrix_world.to_3x3() @ Vector((0, 0, -1))).normalized() * PIVOT)


if sc.camera and sc.camera.data.type == "PERSP" and not PIVOT and meshes:
    from pivot import centre_distance, seen

    _cam, _dg = sc.camera, bpy.context.evaluated_depsgraph_get()
    _pts = np.array([o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box])
    _ahead = np.array((_cam.matrix_world.to_3x3() @ Vector((0, 0, -1))).normalized())
    _dof = _cam.data.dof
    _focus = None
    if _dof.use_dof:
        _focus = _dof.focus_distance if not _dof.focus_object else (
            _dof.focus_object.matrix_world.translation - _cam.matrix_world.translation).length
    PIVOT = centre_distance(float(((_pts.min(0) + _pts.max(0)) / 2 - np.array(_cam.matrix_world.translation)) @ _ahead),
                            _focus, seen(sc, _dg, 1.0), seen(sc, _dg, 0.5)) or 0
if PIVOT:
    note(f"the orbit turns around a point {PIVOT:.2f} m ahead")


def is_glass(mat):
    return bool(mat and mat.use_nodes and mat.node_tree) and any(
        n.bl_idname in ("ShaderNodeBsdfGlass", "ShaderNodeBsdfRefraction")
        or (n.bl_idname == "ShaderNodeBsdfPrincipled"
            and (n.inputs["Transmission Weight"].links or n.inputs["Transmission Weight"].default_value > 0.01))
        for n in mat.node_tree.nodes)


def see_through(mat):
    return uses_transparency(mat) or is_glass(mat)


def seen_from_orbit(w=256, h=144):
    """For each object, what each of its faces is seen at (density.py): the nearest distance a ray from the film's
    camera or the viewer's orbit met it, its distance from the film's camera, and whether any of them sees the object.
    Glass doesn't hide what is behind it."""
    from mathutils import Vector as _V
    from mathutils.bvhtree import BVHTree

    clear_mat = {n: see_through(m) for n, m in mats.items()}
    verts, tris, owner, poly, base, info = [], [], [], [], 0, {}
    cam_, m = np.array(sc.camera.matrix_world.translation), sc.camera.matrix_world.to_3x3()
    for k, o in enumerate(meshes):
        me = o.data
        nv, nf = len(me.vertices), len(me.polygons)
        read = lambda coll, name, n, t: (lambda a: (coll.foreach_get(name, a), a)[1])(np.empty(n, t))  # noqa: E731
        M = np.array(o.matrix_world, dtype=np.float64)
        co = read(me.vertices, "co", nv * 3, np.float32).reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        names = [s.material.name if s.material else "" for s in o.material_slots] or [""]
        glass = np.array([clear_mat.get(n, False) for n in names])[
            np.minimum(read(me.polygons, "material_index", nf, np.int32), len(names) - 1)]
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        t = read(me.loop_triangles, "vertices", nt * 3, np.int32).reshape(-1, 3)
        f = read(me.loop_triangles, "polygon_index", nt, np.int32)
        mid = read(me.polygons, "center", nf * 3, np.float32).reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        away = np.linalg.norm(mid - cam_, axis=1)
        info[o.name] = [np.where(glass, away, np.inf), away, bool(glass.any())]
        solid = ~glass[f]
        verts.append(co)
        tris.append(t[solid] + base)
        owner.append(np.full(int(solid.sum()), k))
        poly.append(f[solid])
        base += nv
    allv, owner, poly = np.concatenate(verts), np.concatenate(owner), np.concatenate(poly)
    lo_, hi_ = allv.min(axis=0), allv.max(axis=0)
    fwd = np.array(m @ _V((0, 0, -1)))
    cam_, ring = viewpoints(cam_, fwd, orbit_centre(lo_, hi_), ORBIT_LIMIT)
    aim = cam_ + fwd * max(0.02, float((orbit_centre(lo_, hi_) - cam_) @ fwd))
    tree = BVHTree.FromPolygons(allv.tolist(), np.concatenate(tris).tolist(), all_triangles=True)
    aspect = sc.render.resolution_x / sc.render.resolution_y
    half = math.tan(sc.camera.data.angle / 2)
    half /= max(aspect, 1.0)  # Blender's angle spans the longer side
    start = sc.camera.data.clip_start
    met = np.full(len(owner), np.inf)
    for v in (cam_, *ring):
        at = _V(v)
        for d in grid(v, fwd if v is cam_ else aim - v, np.array(m @ _V((0, 1, 0))), half, aspect, w, h):
            d = _V(d)
            hit = tree.ray_cast(at + d * start, d)
            if hit[2] is not None:
                met[hit[2]] = min(met[hit[2]], hit[3] + start)
    for i in np.flatnonzero(np.isfinite(met)):
        e = info[meshes[owner[i]].name]
        e[0][poly[i]] = min(e[0][poly[i]], met[i])
        e[2] = True
    return info


def turn_to_viewer(objs, samples=12):
    """Turns round the faces a visitor sees from behind (facing.py), so their light is baked on the side in view.

    Glass doesn't hide what is in it and isn't turned itself: its front tells rays whether they enter or leave."""
    from mathutils import Vector as _V
    from mathutils.bvhtree import BVHTree

    clear_mat = {n: see_through(m) for n, m in mats.items()}
    both = {n for n, m in mats.items() if m.use_nodes and m.node_tree and any(
        x.bl_idname == "ShaderNodeNewGeometry" and x.outputs["Backfacing"].links for x in m.node_tree.nodes)}
    rng = np.random.default_rng(1)
    verts, tris, base = [], [], 0
    pts, nrm, own, area, where = [], [], [], [], []
    turnable, count = set(objs), 0
    for o in meshes:
        me = o.data
        nv, nf, nl = len(me.vertices), len(me.polygons), len(me.loops)
        read = lambda coll, name, n, t: (lambda a: (coll.foreach_get(name, a), a)[1])(np.empty(n, t))  # noqa: E731
        M = np.array(o.matrix_world, dtype=np.float64)
        co = read(me.vertices, "co", nv * 3, np.float32).reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        slot = read(me.polygons, "material_index", nf, np.int32)
        names = [s.material.name if s.material else "" for s in o.material_slots] or [""]
        glass = np.array([clear_mat.get(n, False) for n in names])[np.minimum(slot, len(names) - 1)]
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        t = read(me.loop_triangles, "vertices", nt * 3, np.int32).reshape(-1, 3)
        t = t[~glass[read(me.loop_triangles, "polygon_index", nt, np.int32)]]
        verts.append(co)
        tris.append(t + base)
        base += nv
        if o not in turnable or glass.all():
            continue
        lv = read(me.loops, "vertex_index", nl, np.int32)
        starts = read(me.polygons, "loop_start", nf, np.int32)
        face = np.repeat(np.arange(nf), np.diff(np.r_[starts, nl]))
        edges = read(me.edges, "vertices", len(me.edges) * 2, np.int32).reshape(-1, 2)
        label = patches(read(me.loops, "edge_index", nl, np.int32), lv, edges[:, 0], face, nf)
        # samples: the middles of triangles (a concave face's own middle can lie outside it)
        ti = read(me.loop_triangles, "vertices", nt * 3, np.int32).reshape(-1, 3)
        tf = read(me.loop_triangles, "polygon_index", nt, np.int32)
        n = np.cross(co[ti[:, 1]] - co[ti[:, 0]], co[ti[:, 2]] - co[ti[:, 0]]) * np.sign(np.linalg.det(M[:3, :3]))
        a = np.linalg.norm(n, axis=1) / 2
        n /= np.maximum(2 * a, 1e-30)[:, None]
        skip = (glass | np.array([x in both for x in names])[np.minimum(slot, len(names) - 1)])[tf] | (a <= 0)
        # up to `samples` triangles of each patch, bigger ones likelier
        ids = np.flatnonzero(~skip)
        ids = ids[np.lexsort((rng.exponential(size=len(ids)) / a[ids], label[tf[ids]]))]
        first = np.flatnonzero(np.r_[True, np.diff(label[tf[ids]]) != 0]) if len(ids) else np.zeros(0, int)
        rank = np.arange(len(ids)) - np.repeat(first, np.diff(np.r_[first, len(ids)]))
        size = np.bincount(label[tf], a, nf)
        ids = ids[rank < samples]
        pts.append(co[ti[ids]].mean(axis=1))
        nrm.append(n[ids])
        own.append(label[tf[ids]] + count)
        area.append(size[label[tf[ids]]])
        where.append((count, o, label))
        count += nf
    if not where:
        return
    allv = np.concatenate(verts)
    lo_, hi_ = allv.min(axis=0), allv.max(axis=0)
    diag = float(np.linalg.norm(hi_ - lo_))
    cm = sc.camera.matrix_world
    fwd = np.array(cm.to_3x3() @ _V((0, 0, -1)))
    cam_ = np.array(cm.translation) - (fwd * 30 * diag if sc.camera.data.type == "ORTHO" else 0)
    centre = np.array(orbit_centre(lo_, hi_), dtype=float)
    target = cam_ + fwd * max(0.02, float((centre - cam_) @ fwd))  # as viewpoints() has it
    # clear_clip_start's limit: below it the clip hides nothing that matters.
    near = sc.camera.data.clip_start if sc.camera.data.type == "PERSP" and sc.camera.data.clip_start >= 0.3 else 0.0
    cam_, ring = viewpoints(cam_, fwd, centre, ORBIT_LIMIT)
    tree = BVHTree.FromPolygons(allv.tolist(), np.concatenate(tris).tolist(), all_triangles=True)
    eps = 1e-5 * diag

    def clear(p, v):
        d = _V(v) - _V(p)
        far = drawn_part(p, v, target, near) if near else d.length
        if far <= 2 * eps:
            return False
        d.normalize()
        return tree.ray_cast(_V(p) + d * eps, d, far - 2 * eps)[0] is None

    pts, nrm, own, area = (np.concatenate(x) for x in (pts, nrm, own, area))
    big = area > 1e-9 * diag * diag  # specks don't matter, and there can be a great many
    turned = behind(pts[big], nrm[big], own[big], cam_, ring, clear)
    total, names = 0, []
    for start, o, label in where:
        faces = np.flatnonzero(np.isin(label + start, list(turned))) if turned else []
        if not len(faces):
            continue
        if o.data.users > 1:
            o.data = o.data.copy()
        me = o.data
        custom = None
        if me.has_custom_normals:
            custom = read(me.corner_normals, "vector", len(me.loops) * 3, np.float32).reshape(-1, 3)
        for f in faces:
            p = me.polygons[int(f)]
            p.flip()  # keeps the first corner and reverses the rest, UVs and all
            if custom is not None:
                a, b = p.loop_start, p.loop_start + p.loop_total
                custom[a:b] = -np.r_[custom[a:a + 1], custom[a + 1:b][::-1]]
        if custom is not None:
            me.normals_split_custom_set(custom.tolist())
        me.update()
        total += len(faces)
        names.append(o.name)
    if total:
        note(f"{total} faces on {len(names)} objects turned to where they are seen from: " + ", ".join(names[:12]))


if needs_atlas and sc.camera:
    try:
        turn_to_viewer([o for o in needs_atlas if o.name not in animated])
    except Exception as e:  # a scene this can't read is baked as it was modelled
        note(f"check for faces seen from behind skipped: {e}")

seen_at = {}  # object name -> what its faces are seen at, when texels go by that
if (needs_atlas and DENSITY_VIEW and LIGHTMAP and not ANIM and ORBIT_LIMIT > 0 and sc.camera
        and sc.camera.data.type == "PERSP"):
    seen_at = seen_from_orbit()
    note(f"texels go where a visitor sees them: {sum(e[2] for e in seen_at.values())} of {len(seen_at)} objects")

# ------------------------------------------------------------------ atlas UVs
def world_area(o):
    me = o.data
    n = len(me.polygons)
    if not n:
        return 0.0
    a = np.empty(n, dtype=np.float32)
    me.polygons.foreach_get("area", a)
    if o.name in seen_at:  # the room its islands will take, not its size
        a = a * face_weights(np.arange(n), *seen_at[o.name]) ** 2
    sx, sy, sz = (abs(v) for v in o.matrix_world.to_scale())
    return float(a.sum()) * (sx * sy + sy * sz + sx * sz) / 3.0


def pack_atlas(objs):
    """One atlas page: every island at the same texel density, packed into 0..1 of nb_atlas."""
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    vl.objects.active = objs[0]

    def unwrap():
        bpy.ops.object.mode_set(mode="EDIT")
        # Faces hidden in edit mode are not selected, so they kept their own UVs on top of the packed ones.
        bpy.ops.mesh.reveal(select=True)
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=0.0, area_weight=0.0,
                                 correct_aspect=True, scale_to_bounds=False)
        # smart_project fills 0..1 per object: give every island the same texel density first.
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.average_islands_scale()
        # average_islands_scale measures each mesh in its own space: objects shrunk by their transform (Cozy
        # Kitchen's ropes at 0.003) took most of the page and the scaled-up ground and walls got under a texel.
        # Each object's islands are scaled by its transform's size, so texels follow world area.
        bpy.ops.object.mode_set(mode="OBJECT")
        done_me = set()
        for o in objs:
            if o.data in done_me:
                continue
            done_me.add(o.data)
            ws = abs(o.matrix_world.to_3x3().determinant()) ** (1 / 3)
            if not np.isfinite(ws) or ws <= 0 or abs(ws - 1) < 1e-3:
                continue
            uv = o.data.uv_layers["nb_atlas"].data
            a = np.empty(len(uv) * 2, dtype=np.float32)
            uv.foreach_get("uv", a)
            a = a.reshape(-1, 2)
            c = a.mean(axis=0)
            uv.foreach_set("uv", ((a - c) * ws + c).ravel())
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        if seen_at:
            bpy.ops.object.mode_set(mode="OBJECT")
            weighted = []
            for o in objs:
                me = o.data
                hit, away, seen = seen_at[o.name]
                n = len(me.loops)
                a, lv = np.empty(n * 2, dtype=np.float32), np.empty(n, dtype=np.int32)
                me.uv_layers["nb_atlas"].data.foreach_get("uv", a)
                me.loops.foreach_get("vertex_index", lv)
                starts = np.empty(len(me.polygons), dtype=np.int32)
                me.polygons.foreach_get("loop_start", starts)
                face = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, n]))
                a = a.reshape(-1, 2)
                label = uv_islands(lv, a, face, len(starts))
                a = a * face_weights(label, hit, np.maximum(away, 1e-6), seen)[face][:, None]
                lo, hi = np.full((len(starts), 2), np.inf), np.full((len(starts), 2), -np.inf)
                np.minimum.at(lo, label[face], a)
                np.maximum.at(hi, label[face], a)
                own = np.unique(label)
                nxt = np.arange(1, n + 1)
                nxt[np.r_[starts[1:], n] - 1] = starts
                twice = np.bincount(face, a[:, 0] * a[nxt, 1] - a[nxt, 0] * a[:, 1], len(starts))
                weighted.append((me, a, label[face], own, (hi - lo)[own].max(axis=1),
                                 np.bincount(label, np.abs(twice) / 2, len(starts))[own]))
            f = shorten(np.concatenate([x[4] for x in weighted]), np.concatenate([x[5] for x in weighted]))
            if (f < 0.99).any():
                note(f"{int((f < 0.99).sum())} long islands made shorter (to {f.min():.2f}) so that the page fills")
            for me, a, island, own, *_ in weighted:
                a *= f[np.searchsorted(own, island)][:, None]
                f = f[len(own):]
                me.uv_layers["nb_atlas"].data.foreach_set("uv", a.astype(np.float32).ravel())
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.select_all(action="SELECT")
        elif DENSITY_PATH and sc.camera:
            # Spend texels where the film camera goes: near walls stay sharp, the far range takes few.
            bpy.ops.object.mode_set(mode="OBJECT")
            for o in objs:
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

    def pack(kw):
        try:
            bpy.ops.uv.pack_islands(udim_source="CLOSEST_UDIM", rotate=True, scale=True, **kw)
        except TypeError:
            bpy.ops.uv.pack_islands(rotate=True, margin=kw["margin"])
        bpy.ops.object.mode_set(mode="OBJECT")
        uvs = []
        for o in objs:
            d = o.data.uv_layers["nb_atlas"].data
            a = np.empty(len(d) * 2, dtype=np.float32)
            d.foreach_get("uv", a)
            uvs.append(a.reshape(-1, 2))
        allv = np.concatenate(uvs)
        return uvs, allv.min(axis=0), allv.max(axis=0)

    def fits(lo, hi):
        return lo.min() >= -2e-3 and hi.max() <= 1 + 2e-3

    # A fixed pixel margin around every island. With hundreds of objects (chairs made real) the default one no
    # longer fits a tile and the packer spills into others (islands up to u 2.9), which the 0..1 bakes wrap
    # onto each other: smaller pixel margins and convex island shapes next. Margins that scale with each
    # island are the last resort: on Cozy Kitchen's 2,000 objects they left 96% of the page empty and walls
    # under a texel.
    tries = [dict(margin_method="FRACTION", margin=(MARGIN + 2) / ATLAS, shape_method="AABB")]
    tries += [dict(margin_method="FRACTION", margin=px / ATLAS, shape_method="CONVEX") for px in (4, 2, 1)]
    tries += [dict(margin_method="SCALED", margin=0.003, shape_method="CONCAVE")]
    unwrap()
    bpy.ops.object.mode_set(mode="OBJECT")
    start = []
    for o in objs:
        d = o.data.uv_layers["nb_atlas"].data
        a = np.empty(len(d) * 2, dtype=np.float32)
        d.foreach_get("uv", a)
        start.append(a)
    corners, owner, at = [], [], 0  # every face as a fan of triangles, their corners' places in all the objects' loops
    for k, o in enumerate(objs):
        me = o.data
        first, sides = np.empty(len(me.polygons), dtype=np.int32), np.empty(len(me.polygons), dtype=np.int32)
        me.polygons.foreach_get("loop_start", first)
        me.polygons.foreach_get("loop_total", sides)
        for j in range(1, int(sides.max(initial=0)) - 1):
            c = first[sides > j + 1] + at
            corners.append(np.stack([c, c + j, c + j + 1], axis=1))
            owner.append(np.full(len(c), k))
        at += len(me.loops)
    corners, owner = np.concatenate(corners), np.concatenate(owner)
    best = None
    for i, kw in enumerate(tries):
        if i:
            for o, a in zip(objs, start):
                o.data.uv_layers["nb_atlas"].data.foreach_set("uv", a)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        uvs, lo, hi = pack(kw)
        if not fits(lo, hi):
            continue
        # The packer sometimes lays islands on another object's (DOGWALK's bark and boulders on its icy path).
        twice = claimed_twice(np.concatenate(uvs)[corners], owner)
        if best is None or twice < best[0]:
            best = twice, i, uvs, lo, hi
        if twice < 5e-4:
            break
        note(f"packing {i + 1}: {100 * twice:.2f}% of the used texels belong to two objects")
    if best and best[1] != i:
        _, i, uvs, lo, hi = best
        kw = tries[i]
        for o, a in zip(objs, uvs):
            o.data.uv_layers["nb_atlas"].data.foreach_set("uv", a.ravel())
    if i:
        note(f"atlas page of {len(objs)} objects packed with {kw['margin_method'].lower()} margins "
             f"({kw['margin'] * ATLAS:.0f} px)" if kw["margin_method"] == "FRACTION" else
             f"atlas page of {len(objs)} objects packed with island-scaled margins")
    if not fits(lo, hi):
        # Last resort: a uniform fit into 0..1 keeps islands apart.
        k = (1 - 2 * MARGIN / ATLAS) / float((hi - lo).max())
        for o, a in zip(objs, uvs):
            o.data.uv_layers["nb_atlas"].data.foreach_set("uv", ((a - lo) * k + MARGIN / ATLAS).ravel())
        note(f"atlas page refit into 0..1 (was {lo.round(2).tolist()}..{hi.round(2).tolist()})")


pages = []
if needs_atlas:
    if LIGHTMAP:
        # Lightmaps differ per object: no shared mesh data among lightmapped objects.
        seen = {}
        for o in needs_atlas:
            if o.data.users > 1 or o.data.name in seen:
                o.data = o.data.copy()
            seen[o.data.name] = o
    # UV maps that materials ask for by name (a second one for the paper's grain, say).
    named_uvs = {getattr(n, k) for m in mats.values() for nt in trees(m) for n in nt.nodes
                 for k in ("uv_map", "attribute_name") if getattr(n, k, "")}
    for o in needs_atlas:
        me = o.data
        if not me.uv_layers:
            me.uv_layers.new(name="UVMap")
        # keep the UV map the textures read (active render) as TEXCOORD_0, drop the rest. Those read by name stay for
        # the bakes where every material is baked: the atlas alone goes into the file then.
        main = next((u.name for u in me.uv_layers if u.active_render), me.uv_layers[0].name)
        extra = named_uvs if all(kinds.get(sl.material.name) != "image" for sl in o.material_slots if sl.material) else ()
        for name in [u.name for u in me.uv_layers]:
            if name not in (main, "nb_atlas") and name not in extra:
                me.uv_layers.remove(me.uv_layers[name])
        if "nb_atlas" not in me.uv_layers:
            me.uv_layers.new(name="nb_atlas")
        me.uv_layers["nb_atlas"].active = True
        me.uv_layers[main].active_render = True
    n_pages = min(PAGES, len(needs_atlas))
    pages = [[] for _ in range(n_pages)]
    asked = [world_area(o) for o in needs_atlas]
    page = split_pages(asked, n_pages)
    for i in np.argsort(-np.asarray(asked), kind="stable"):
        pages[page[i]].append(needs_atlas[i])
    for k, objs in enumerate(pages):
        pack_atlas(objs)
        if n_pages > 1:
            for o in objs:
                o["nb_page"] = k
    note(f"atlas UVs for {len(needs_atlas)} objects ({ATLAS}px" + (f", {n_pages} pages)" if n_pages > 1 else ")"))
    if DENSITY_PATH and sc.camera:
        note("atlas density follows the camera path")


# ------------------------------------------------------------------ baking helpers
def new_image(name, float_buffer, color=(0, 0, 0, 1)):
    if name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[name])
    img = bpy.data.images.new(name, ATLAS, ATLAS, alpha=True, float_buffer=float_buffer)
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


def bake(kind, img, objs, samples, pass_filter=None, normal_space="TANGENT", margin=MARGIN):
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
    set_targets(img, objs)
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    vl.objects.active = objs[0]
    kw = dict(type=kind, margin=margin, margin_type="EXTEND", use_clear=True, target="IMAGE_TEXTURES",
              uv_layer="nb_atlas")
    if pass_filter is not None:
        kw["pass_filter"] = pass_filter
    if kind == "NORMAL":
        kw.update(normal_space=normal_space)
    t = time.time()
    bpy.ops.object.bake(**kw)
    note(f"baked {kind} {sorted(pass_filter or [])} {samples} spp in {time.time() - t:.1f}s")


def unkey(path):
    """Drop the keyframes and driver of a scene setting: Blender puts their value back over ours at every update."""
    sc.driver_remove(path)
    action = sc.animation_data and sc.animation_data.action
    for bag in [b for l in action.layers for s in l.strips for b in s.channelbags] if action else []:
        for fc in [f for f in bag.fcurves if f.data_path == path]:
            bag.fcurves.remove(fc)
            note(f"{path} was animated: keyframes dropped")


def pixels(img):
    a = np.empty(img.size[0] * img.size[1] * 4, dtype=np.float32)
    img.pixels.foreach_get(a)
    a = a.reshape(img.size[1], img.size[0], 4)[::-1]  # rows top to bottom
    note(f"  {img.name}: mean {a[..., :3].mean():.4g} max {a[..., :3].max():.4g}")
    return a


def fill_gaps(arr, covered):
    """The texels no island covers take the colours around them (averages of ever larger squares), so neither the
    denoiser nor a smaller mip level mixes black into the islands' edges."""
    levels, a, w = [], arr * covered[..., None], covered.astype(np.float32)
    while True:
        levels.append((a, w))
        h, v = w.shape
        if h < 2 or v < 2 or h % 2 or v % 2:
            break
        n = w.reshape(h // 2, 2, v // 2, 2).sum(axis=(1, 3))
        a = (a * w[..., None]).reshape(h // 2, 2, v // 2, 2, -1).sum(axis=(1, 3)) / np.maximum(n, 1)[..., None]
        w = (n > 0).astype(np.float32)
    out = levels[-1][0]
    for a, w in reversed(levels[:-1]):
        out = np.where(w[..., None] > 0, a, out.repeat(2, axis=0).repeat(2, axis=1))
    return out.astype(np.float32)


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


SPECULAR = "Specular IOR Level"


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
    """The bake proxy joins many objects into one, so Object and Generated texture coordinates and Object Info are read
    from per-vertex attributes that keep each part's own values (procedural patterns stay where they were, a forest
    whose trees take their hue from the object's colour keeps its hues)."""

    SOCKETS = {
        "ShaderNodeTexCoord": (("Object", "nb_obj", "Vector"), ("Generated", "nb_gen", "Vector")),
        "ShaderNodeObjectInfo": (("Color", "nb_color", "Color"), ("Location", "nb_place", "Vector"),
                                 ("Random", "nb_random", "Fac")),
    }
    # For the material maps, once parts were turned over: their back is what the film shows.
    BACK = {"ShaderNodeNewGeometry": (("Backfacing", "nb_back", "Fac"),)}

    def __init__(self, mats_, back=False):
        self.saved = []
        sockets = self.SOCKETS | (self.BACK if back else {})
        for nt in dict.fromkeys(t for m in mats_ for t in trees(m)):
            attrs = {}

            def attr(name, out="Vector"):
                if name not in attrs:
                    a = nt.nodes.new("ShaderNodeAttribute")
                    a.attribute_type = "GEOMETRY"
                    a.attribute_name = name
                    attrs[name] = a
                return attrs[name].outputs[out]

            for n in list(nt.nodes):
                if n.bl_idname in sockets and getattr(n, "object", None) is None:
                    for out_name, name, kind in sockets[n.bl_idname]:
                        o = n.outputs[out_name]
                        targets = [l.to_socket for l in o.links]
                        for t in targets:
                            nt.links.new(attr(name, kind), t)
                        if targets:
                            self.saved.append((nt, o, targets))
                elif n.bl_idname == "ShaderNodeVertexColor" and not n.layer_name:
                    n.layer_name = "nb_vcol"
                    self.saved.append((nt, "layer", [n]))
                elif (n.bl_idname.startswith("ShaderNodeTex") and n.bl_idname not in
                      ("ShaderNodeTexImage", "ShaderNodeTexEnvironment", "ShaderNodeTexCoord",
                       "ShaderNodeTexWhiteNoise")):
                    # With nothing plugged in they read Generated (white noise reads its own value). Their sockets hide
                    # the value for just that reason; passed over for it, a lemon's grain came out as wide as the
                    # whole stall is to the lemon.
                    v = n.inputs.get("Vector")
                    if v is not None and not v.links:
                        nt.links.new(attr("nb_gen"), v)
                        self.saved.append((nt, None, [v]))
            self.saved.append((nt, "nodes", list(attrs.values())))

    def restore(self):
        for nt, o, targets in reversed(self.saved):
            if o == "nodes":
                for a in targets:
                    nt.nodes.remove(a)
            elif o == "layer":
                targets[0].layer_name = ""
            elif o is None:
                for t in targets:
                    for l in list(t.links):
                        nt.links.remove(l)
            else:
                for t in targets:
                    nt.links.new(o, t)


def unmirror(me, world, sign=1):
    """Puts a mirrored part (negative scale) in the world with its faces and shading normals the right way out
    (`sign` -1: the shading normals turn over too, for a part that isn't mirrored: `faces_away`).

    Joining it as it is leaves its faces inside out, and its light is baked on the wrong side: Classroom's door and
    nine of the papers on its boards, all mirrored copies, came out black in the live view."""
    corners = normals = None
    if me.has_custom_normals:
        n = np.empty(len(me.corner_normals) * 3, dtype=np.float32)
        me.corner_normals.foreach_get("vector", n)
        normals = n.reshape(-1, 3) @ np.linalg.inv(np.array(world.to_3x3(), dtype=np.float64))
        normals *= sign / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        corners = []  # flip_normals reverses each face's corners after its first
        for p in me.polygons:
            c = range(p.loop_start, p.loop_start + p.loop_total)
            corners += [c[0], *c[:0:-1]]
    me.transform(world)
    me.flip_normals()
    if normals is not None:
        me.normals_split_custom_set(normals[corners].tolist())


PART_ATTRS = ("nb_obj", "nb_gen", "nb_color", "nb_place", "nb_random", "nb_back", "nb_unseen")
page_images = {}  # baked page image -> its size in the file
unnamed_colors = any(n.bl_idname == "ShaderNodeVertexColor" and not n.layer_name
                     for m in mats.values() for nt in trees(m) for n in nt.nodes)
turned = set()  # the objects turned over to face the film camera (faces_away)


def faces_away(o, eye):
    """An open sheet the film sees from behind, of a material that looks different there (it reads Backfacing). Light is
    baked on the side a face's normal points to: DOGWALK's patches of snow, single sheets with their normals down, came
    out black."""
    if not any(reads_back(sl.material) for sl in o.material_slots if sl.material):
        return False
    me, m = o.data, np.array(o.matrix_world, dtype=np.float64)
    if not len(me.polygons) or np.linalg.det(m[:3, :3]) <= 1e-12:
        return False
    e = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("edge_index", e)
    if (np.bincount(e) != 1).all():
        return False  # closed
    n, c, area = (np.empty(len(me.polygons) * k, dtype=np.float32) for k in (3, 3, 1))
    me.polygons.foreach_get("normal", n)
    me.polygons.foreach_get("center", c)
    me.polygons.foreach_get("area", area)
    n = n.reshape(-1, 3) @ np.linalg.inv(m[:3, :3])
    c = c.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    away = ((np.array(eye) - c) * n).sum(axis=1) < 0
    return area[away].sum() > 0.9 * area.sum()


def part_attrs(me, o):
    """What CoordSwap reads, on mesh `me` of object `o`."""
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    lo, hi = co.min(axis=0), co.max(axis=0)
    # Blender's own Random isn't in the Python API: any number that stays with the object will do.
    values = (co, (co - lo) / np.maximum(hi - lo, 1e-6), tuple(o.color)[:3], tuple(o.matrix_world.translation),
              (zlib.crc32(o.name.encode()) / 2**32,) * 3, (float(o.name in turned),) * 3, unseen(o))
    for name, v in zip(PART_ATTRS, values):
        if name in me.attributes:
            me.attributes.remove(me.attributes[name])
        a = me.attributes.new(name, "FLOAT_VECTOR", "POINT")
        a.data.foreach_set("vector", np.broadcast_to(np.asarray(v, dtype=np.float32), (n, 3)).ravel())
    # A Color Attribute node without a name reads the active one, which has another name on another part.
    if "nb_vcol" in me.attributes:
        me.attributes.remove(me.attributes["nb_vcol"])
    k = me.color_attributes.render_color_index
    if unnamed_colors and 0 <= k < len(me.color_attributes):
        src = me.color_attributes[k]
        c = np.empty(len(src.data) * 4, dtype=np.float32)
        src.data.foreach_get("color", c)
        c = c.reshape(-1, 4)
        if src.domain == "POINT":
            lv = np.empty(len(me.loops), dtype=np.int32)
            me.loops.foreach_get("vertex_index", lv)
            c = c[lv]
        me.color_attributes.new("nb_vcol", "FLOAT_COLOR", "CORNER").data.foreach_set("color", c.ravel())


def bake_proxy(objs):
    """Join world-space copies of `objs` into one mesh: Cycles then syncs the scene once per pass instead of
    once per object (hundreds of parts took minutes per pass). Originals are hidden while it exists."""
    dups = []
    for o in objs:
        me = o.data.copy()
        part_attrs(me, o)
        # Joining matches UV maps by name, and only the first part's stays the one textures read: parts whose map is
        # called something else lost their pictures (Lynxsdesign: 35 materials). All read a copy with one name.
        main = next((u.name for u in me.uv_layers if u.active_render), None)
        if main is not None:
            uv = np.empty(len(me.loops) * 2, dtype=np.float32)
            me.uv_layers[main].uv.foreach_get("vector", uv)
            if main not in named_uvs and main != "nb_atlas":
                me.uv_layers.remove(me.uv_layers[main])
            me.uv_layers.new(name="nb_main").uv.foreach_set("vector", uv)
            me.uv_layers["nb_main"].active_render = True
        d = bpy.data.objects.new("nb_proxy_part", me)
        sc.collection.objects.link(d)
        if o.matrix_world.to_3x3().determinant() < 0:
            unmirror(me, o.matrix_world)
        else:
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
    if "nb_main" in proxy.data.uv_layers:
        proxy.data.uv_layers["nb_main"].active_render = True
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


def without(proxy, names):
    """A copy of the proxy without the faces of the materials called `names`; the proxy itself is hidden meanwhile."""
    me = proxy.data.copy()
    slots = np.array([bool(s.material and s.material.name in names) for s in proxy.material_slots])
    at = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("material_index", at)
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[int(i)] for i in np.flatnonzero(slots[at])], context="FACES")
    bm.to_mesh(me)
    bm.free()
    bare = bpy.data.objects.new("nb_bake_bare", me)
    sc.collection.objects.link(bare)
    bare.matrix_world = proxy.matrix_world.copy()
    proxy.hide_render = True

    def done():
        proxy.hide_render = False
        bpy.data.objects.remove(bare, do_unlink=True)
        bpy.data.meshes.remove(me)

    return bare, done


class TransparencySwap:
    """Route a mirror of the surface shader to the output: Transparent BSDF -> white emission, Principled ->
    emission of (1 - alpha), every other closure -> black, mix/add shaders kept with their factors. Baking
    EMIT then gives the transparency the renderer sees.

    With `colour` the same tree emits the surface's colour instead, as much of it as is not see-through."""

    CLOSURE_SKIP = {"ShaderNodeMixShader", "ShaderNodeAddShader"}

    def __init__(self, mats_, colour=False):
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

            def tinted(node):
                e = nt.nodes.new("ShaderNodeEmission")
                made.append(e)
                for i, x in ((e.inputs["Color"], node.inputs.get("Base Color") or node.inputs.get("Color")),
                             (e.inputs["Strength"], node.inputs.get("Alpha"))):
                    if x is not None and x.links:
                        nt.links.new(x.links[0].from_socket, i)
                    else:
                        i.default_value = x.default_value if x is not None else 1.0
                return e.outputs["Emission"]

            def mirror(node, depth=0):
                if node is None or depth > 32:
                    return emit(0.0)
                k = node.bl_idname
                if colour and k in REFLECTIVE:
                    return tinted(node)
                if k == "ShaderNodeBsdfTransparent":
                    return emit(0.0 if colour else 1.0)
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
lm_info = None
bake_objs = [o for o in needs_atlas if any(s.material and s.material.name in bake_mats for s in o.material_slots)]
lm_objs = [o for o in needs_atlas if o.name not in animated] if LIGHTMAP else []
if sc.camera:
    for o in lm_objs:
        if faces_away(o, sc.camera.matrix_world.translation) and not any(
                sl.material and sl.material.name in culled for sl in o.material_slots):
            unmirror(o.data, Matrix(), -1)
            turned.add(o.name)
    if turned:
        note(f"{len(turned)} sheets seen from behind turned over")


def sss_of(m):
    """Subsurface scattering sets the colour you see (Blender 4+ counts the scattered light as diffuse)."""
    pr = principled_of(m)
    if pr is not None:
        w = pr.inputs.get("Subsurface Weight")
        return w is not None and (bool(w.links) or w.default_value > 0.01)
    r = out_surface(m)
    return bool(r and r[1] and r[1].bl_idname == "ShaderNodeSubsurfaceScattering")


# Subsurface materials: the raster multiplies albedo by irradiance and the path tracer has no subsurface, so
# both would show the plain base colour where Cycles shows the scattered one. Their texels get an effective
# albedo (Cycles' diffuse result over the irradiance's brightness in the scene's light colour) and that light as
# their lightmap instead.
sss_mats = {n for n, m in mats.items() if n in bake_mats and sss_of(m)} if LIGHTMAP else set()


class MaskSwap:
    """White emission on the named materials, black elsewhere: which texels belong to them."""

    def __init__(self, mats_, names):
        self.saved = []
        for m in mats_:
            r = out_surface(m)
            if not r:
                continue
            out, _ = r
            nt = m.node_tree
            em = nt.nodes.new("ShaderNodeEmission")
            v = 1.0 if m.name in names else 0.0
            em.inputs["Color"].default_value = (v, v, v, 1)
            old = out.inputs["Surface"].links[0].from_socket if out.inputs["Surface"].links else None
            nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
            self.saved.append((m, out, old, em))

    def restore(self):
        for m, out, old, em in self.saved:
            if old is not None:
                m.node_tree.links.new(old, out.inputs["Surface"])
            m.node_tree.nodes.remove(em)


class IdSwap:
    """Each material emits its number (1, 2, ...), so one bake tells which material every texel belongs to."""

    def __init__(self, mats_):
        mats_ = list(dict.fromkeys(mats_))
        self.saved, self.names = [], [m.name for m in mats_]
        for i, m in enumerate(mats_):
            r = out_surface(m)
            if not r:
                continue
            out, _ = r
            nt = m.node_tree
            em = nt.nodes.new("ShaderNodeEmission")
            em.inputs["Color"].default_value = (1, 1, 1, 1)
            em.inputs["Strength"].default_value = float(i + 1)
            old = out.inputs["Surface"].links[0].from_socket if out.inputs["Surface"].links else None
            nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
            self.saved.append((m, out, old, em))

    restore = MaskSwap.restore


def small_places(proxy):
    """For near_light.smooth: where each texel of the proxy is, which way it faces and how large it is in the world (0 on
    islands large enough for the denoiser). None when all are."""
    me, n = proxy.data, len(proxy.data.loops)
    uv, lv = np.empty(n * 2, dtype=np.float32), np.empty(n, dtype=np.int32)
    me.uv_layers["nb_atlas"].uv.foreach_get("vector", uv)
    me.loops.foreach_get("vertex_index", lv)
    starts = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("loop_start", starts)
    count = np.diff(np.r_[starts, n])
    face, uv = np.repeat(np.arange(len(starts)), count), uv.reshape(-1, 2)
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    m = np.array(proxy.matrix_world)
    co = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    nxt = np.arange(1, n + 1)
    nxt[starts + count - 1] = starts
    cross = np.cross(co[lv], co[lv[nxt]])
    area = np.linalg.norm([np.bincount(face, cross[:, i], len(starts)) for i in range(3)], axis=0) / 2
    texel = small_islands(uv_islands(lv, uv, face, len(starts)), uv, face, area, ATLAS)
    if not texel.any():
        return None
    me.attributes.new("nb_texel", "FLOAT", "FACE").data.foreach_set("value", texel)
    lo = co.min(axis=0)
    span = float((co.max(axis=0) - lo).max()) or 1.0
    probe = bpy.data.materials.new("nb_place")
    probe.use_nodes = True
    nt = probe.node_tree
    nt.nodes.clear()
    at, big, move, glow, out = (nt.nodes.new("ShaderNode" + k) for k in (
        "NewGeometry", "Attribute", "VectorMath", "Emission", "OutputMaterial"))
    big.attribute_name = "nb_texel"
    move.operation = "MULTIPLY_ADD"
    move.inputs[1].default_value, move.inputs[2].default_value = (1 / span,) * 3, tuple(-lo / span)
    nt.links.new(at.outputs["Position"], move.inputs[0])
    nt.links.new(glow.outputs[0], out.inputs[0])
    slots = [(sl, sl.material) for sl in proxy.material_slots]
    clamps = sc.cycles.sample_clamp_direct, sc.cycles.sample_clamp_indirect
    sc.cycles.sample_clamp_direct = sc.cycles.sample_clamp_indirect = 0
    try:
        for sl, _ in slots:
            sl.material = probe
        got = []
        for socket in (move.outputs[0], big.outputs["Color"]):
            nt.links.new(socket, glow.inputs["Color"])
            img = new_image("nb_places", True)
            bake("EMIT", img, [proxy], 1)
            got.append(pixels(img)[..., :3].copy())
            bpy.data.images.remove(img)
    finally:
        sc.cycles.sample_clamp_direct, sc.cycles.sample_clamp_indirect = clamps
        for sl, m in slots:
            sl.material = m
        bpy.data.materials.remove(probe)
        me.attributes.remove(me.attributes["nb_texel"])
    return got[0] * span, got[1][..., 0]


def bake_lightmap(proxy, tag, with_color, light=("DIRECT", "INDIRECT"), samples=LM_SAMPLES):
    """Cycles' diffuse irradiance on one page (and, for subsurface pages, the coloured diffuse result)."""
    # One long GPU bake (a 4K atlas at hundreds of samples) can outlive the GPU watchdog and come back
    # black: bake in passes of about 200 million samples with different seeds and average them.
    passes = max(1, math.ceil(ATLAS * ATLAS * samples / 2.0e8))
    if BAKE_DEVICE:
        sc.cycles.device = BAKE_DEVICE
    unkey("cycles.seed")  # Classroom keys it: all 11 passes had the same noise, and the average kept it
    jobs = {"irr": set(light)}
    if with_color:
        jobs["full"] = {"COLOR", "DIRECT", "INDIRECT"}
    sums, covered = {k: Passes() for k in jobs}, np.zeros((ATLAS, ATLAS), dtype=bool)

    def one(key, i, attempts):
        for attempt in attempts:
            sc.cycles.seed = LM_SEED + i
            # a fresh image every pass: re-baking into the same one sometimes reads back cleared
            img = new_image(f"nb_{key}{tag}_{i}_{attempt}", True)
            bake("DIFFUSE", img, [proxy], max(1, samples // passes), jobs[key])
            part = pixels(img)
            covered[part[..., 3] > 0] = True
            part = part[..., :3].copy()
            bpy.data.images.remove(img)
            if part.max() > 0:
                break
            # A discarded Metal command buffer comes back black: one more try on the GPU, then the CPU.
            device = "GPU" if attempt == 0 and (BAKE_DEVICE or "GPU") == "GPU" else "CPU"
            note(f"empty lightmap pass, baking it again on the {device}")
            sc.cycles.device = device
        sc.cycles.device = BAKE_DEVICE or "GPU"  # one bad pass doesn't send the rest to the CPU
        return part

    for i in range(passes):
        for key in jobs:
            again = sums[key].add(i, one(key, i, range(3)))
            while again:
                j, was = again.pop()
                note(f"lightmap pass {j} ({key}) lacks part of its light, baking it again")
                if sums[key].add(j, one(key, j, range(3, 6)), was=was):
                    note(f"lightmap pass {j} ({key}) lost light twice, baking it on the CPU")
                    sc.cycles.device = "CPU"
                    sums[key].add(j, one(key, j, range(6, 9)), trust=True)
    acc = {k: sums[k].finish() if k in sums else None for k in ("irr", "full")}
    normals = None
    if LM_DENOISE:
        img = new_image(f"nb_guide{tag}", True)
        # Fine bumps (cloth) turn from texel to texel: one sample each made a noisy guide, and the light kept its noise.
        bake("NORMAL", img, [proxy], 32, normal_space="OBJECT")
        n = pixels(img)
        normals = np.where(covered[..., None], n[..., :3] * 2 - 1, 0).astype(np.float32)
        bpy.data.images.remove(img)
    irr, full = (None if acc[k] is None else fill_gaps(acc[k] / passes, covered) for k in ("irr", "full"))
    return irr, full, normals


def bake_maps(proxy, proxy_mats, with_mask, flat=None):
    """Base colour, roughness/metal, transparency, normal and emission of one page's baked materials."""
    maps = {}
    lit = None
    if flat is not None:
        img = new_image("nb_flat", True)
        a = np.ones((ATLAS, ATLAS, 4), dtype=np.float32)
        a[..., :3] = flat
        img.pixels.foreach_set(np.ascontiguousarray(a[::-1]).ravel())
        lit = Lit([m for m in proxy_mats if m.name in graded], img, "nb_atlas")
    coords = CoordSwap(proxy_mats, back=bool(turned))
    shade = Occlusion(proxy_mats if EEVEE else [])
    try:
        if shade.mats:
            img = new_image("nb_occlusion", True)
            shells = culled - {m.name for m in shade.mats}  # a basket seen from one side still needs its own
            bare, bare_done = without(proxy, shells)
            shade.show()
            try:
                bake("EMIT", img, [bare], MAT_SAMPLES)
            finally:
                shade.restore()
                bare_done()
            pixels(img)
            shade.answer(img, "nb_atlas")
        sw = EmitSwap(proxy_mats, "Base Color", fallback_color)
        img = new_image("nb_base", True)
        try:
            bake("EMIT", img, [proxy], MAT_SAMPLES)
        finally:
            sw.restore()
        maps["base"] = pixels(img)
        sw = EmitSwap(proxy_mats, ("Roughness", "Metallic", SPECULAR), [const_fallback(v) for v in (0.5, 0.0, 0.5)])
        img = new_image("nb_rm", True)
        try:
            bake("EMIT", img, [proxy], MAT_SAMPLES)
        finally:
            sw.restore()
        rm = pixels(img)
        maps["rough"], maps["metal"], spec = rm[..., 0], rm[..., 1], rm[..., 2]
        if alpha_mats:
            sw = TransparencySwap(proxy_mats)
            img = new_image("nb_transparency", True)
            try:
                bake("EMIT", img, [proxy], MAT_SAMPLES)
            finally:
                sw.restore()
            maps["alpha"] = 1.0 - np.clip(pixels(img)[..., 0], 0, 1)
            # A texel on the edge of a cut-out takes its colour from what is there: the see-through part's own, black,
            # drew a grey line along DOGWALK's icy path.
            sw = TransparencySwap([m for m in proxy_mats if m.name in alpha_mats], colour=True)
            img = new_image("nb_tinted", True)
            try:
                bake("EMIT", img, [proxy], MAT_SAMPLES)
            finally:
                sw.restore()
            solid, base = maps["alpha"], maps["base"]
            edge = (solid < 0.996) & (base[..., 3] > 0)
            seen = pixels(img)[..., :3] / np.maximum(solid, 1e-3)[..., None]
            known = (base[..., 3] > 0) & (solid > 0.03)
            base[..., :3][edge] = fill_gaps(np.where(edge[..., None], seen, base[..., :3]), known)[edge]
        else:
            maps["alpha"] = np.ones(maps["base"].shape[:2], dtype=np.float32)
        img = new_image("nb_normal", True, (0.5, 0.5, 1, 1))
        bake("NORMAL", img, [proxy], MAT_SAMPLES)
        maps["normal"] = pixels(img)
        img = new_image("nb_emission", True)
        bake("EMIT", img, [proxy], MAT_SAMPLES)
        maps["emission"] = pixels(img)
        shine = [p for p in map(principled_of, proxy_mats) if p and p.inputs[SPECULAR].links]
        if shine or (maps["emission"][..., :3] > 0).any():
            sw = IdSwap(proxy_mats)
            img = new_image("nb_ids", True)
            # The scene's own clamp would cut the numbers (Classroom clamps direct light at 5.5).
            clamps = sc.cycles.sample_clamp_direct, sc.cycles.sample_clamp_indirect
            sc.cycles.sample_clamp_direct = sc.cycles.sample_clamp_indirect = 0
            try:
                # No margin: past an island's edge Blender averages the numbers around it into one of nobody's.
                bake("EMIT", img, [proxy], 1, margin=0)
            finally:
                sc.cycles.sample_clamp_direct, sc.cycles.sample_clamp_indirect = clamps
                sw.restore()
            maps["ids"] = pixels(img)[..., 0].copy()
            maps["id_names"] = sw.names
            means = material_means(spec, maps["ids"]) if shine else {}
            maps["specular"] = {n: means[i + 1] for i, n in enumerate(sw.names) if i + 1 in means}
        if with_mask:
            sw = MaskSwap(proxy_mats, sss_mats)
            img = new_image("nb_sss", True)
            try:
                bake("EMIT", img, [proxy], 1)
            finally:
                sw.restore()
            maps["sss"] = pixels(img)[..., 0] > 0.5
    finally:
        shade.restore()
        coords.restore()
        if lit is not None:
            lit.restore()
    return maps


def denoise(arr, tag, normals):
    """OIDN on a float RGB atlas through a throwaway compositor scene; the array back, or as it was on failure.
    The surface normals tell it where each island ends: without them it took the noise of whole patches (Cozy
    Kitchen's counter and wall ends) for texture and left it in."""
    h, w = arr.shape[:2]
    work = sc
    try:
        imgs = {}
        for socket, x in (("Image", arr), ("Normal", normals), ("Albedo", np.full_like(arr, 0.8))):
            imgs[socket] = bpy.data.images.new(f"nb_dn_{tag}_{socket}", w, h, alpha=True, float_buffer=True)
            a = np.ones((h, w, 4), dtype=np.float32)
            a[..., :3] = x
            imgs[socket].pixels.foreach_set(np.ascontiguousarray(a[::-1]).ravel())
        tmp = bpy.data.scenes.new(f"nb_dn_{tag}")
        tmp.render.resolution_x, tmp.render.resolution_y, tmp.render.resolution_percentage = w, h, 100
        tmp.render.image_settings.file_format = "OPEN_EXR"
        tmp.render.image_settings.color_depth = "32"
        tmp.view_settings.view_transform = "Standard"
        tree = bpy.data.node_groups.new(f"nb_dn_{tag}", "CompositorNodeTree")
        tmp.compositing_node_group = tree
        n_dn = tree.nodes.new("CompositorNodeDenoise")
        for k in ("use_hdr", "hdr"):
            if hasattr(n_dn, k):
                setattr(n_dn, k, True)
        if "HDR" in n_dn.inputs:
            n_dn.inputs["HDR"].default_value = True
        tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        n_out = tree.nodes.new("NodeGroupOutput")
        for socket, img in imgs.items():
            n_img = tree.nodes.new("CompositorNodeImage")
            n_img.image = img
            tree.links.new(n_img.outputs["Image"], n_dn.inputs[socket])
        if "Prefilter" in n_dn.inputs:
            n_dn.inputs["Prefilter"].default_value = "Accurate"
        tree.links.new(n_dn.outputs["Image"], n_out.inputs[0])
        tmp.render.use_compositing = True
        path = os.path.join(OUT, f"_dn_{tag}.exr")
        tmp.render.filepath = path
        t = time.time()
        bpy.ops.render.render(write_still=True, scene=tmp.name)
        res = bpy.data.images.load(path, check_existing=False)
        b = np.empty(w * h * 4, dtype=np.float32)
        res.pixels.foreach_get(b)
        out = b.reshape(h, w, 4)[::-1][..., :3].copy()
        for x in (res, *imgs.values()):
            bpy.data.images.remove(x)
        bpy.data.scenes.remove(tmp)
        bpy.data.node_groups.remove(tree)
        os.remove(path)
        if not np.isfinite(out).all() or out.max() <= 0:
            raise ValueError("empty result")
        note(f"lightmap {tag} denoised in {time.time() - t:.1f}s")
        return np.maximum(out, 0)
    except Exception as e:  # noqa: BLE001
        note(f"lightmap {tag} not denoised ({e})")
        return arr
    finally:
        if bpy.context.window is not None:
            bpy.context.window.scene = work


def coord_attrs(objs):
    """PART_ATTRS on the objects' own meshes, as the bake proxy carries them: with CoordSwap on, everything
    that lights or shades a lightmap bake reads its own Object and Generated coordinates. Returns the undo."""
    added = []
    for me, o in {o.data: o for o in objs if o.type == "MESH"}.items():
        if len(me.vertices) and "nb_obj" not in me.attributes:
            part_attrs(me, o)
            added.append(me)

    def undo():
        for me in added:
            for name in (*PART_ATTRS, "nb_vcol"):
                if name in me.attributes:
                    me.attributes.remove(me.attributes[name])

    return undo


lm_set, bake_set = set(lm_objs), set(bake_objs)
hiding = [o.name for o in lm_objs if any(unseen(o))]
if hiding:
    note(f"{len(hiding)} parts that shadows or bounced light don't see stay so: " + ", ".join(hiding[:6]))
page_lm, page_full, page_maps = [None] * len(pages), [None] * len(pages), [{} for _ in pages]
page_loss = [None] * len(pages)
page_flat = [None] * len(pages)  # the light Shader to RGB reads
def bump_loss(proxy, tag):
    """What the bumps of the page's materials cost them in light, per texel, or None (bump_loss.py). Measured on a
    small bake of the scene's own light: the average over a material needs no more."""
    looks = [sl.material for sl in proxy.material_slots if sl.material]
    if not any(bumpy(m) for m in looks):
        return None
    size, light = max(256, ATLAS // 4), []
    if BAKE_DEVICE:
        sc.cycles.device = BAKE_DEVICE
    for plain in (False, True):
        swap = Unbumped(looks) if plain else None
        img = bpy.data.images.new(f"nb_bump{tag}_{plain}", size, size, alpha=True, float_buffer=True)
        img.colorspace_settings.name = "Non-Color"
        try:
            bake("DIFFUSE", img, [proxy], 64, {"DIRECT", "INDIRECT"}, margin=0)
        finally:
            if swap:
                swap.restore()
        light.append(pixels(img)[..., :3].copy())
        bpy.data.images.remove(img)
    if min(x.max() for x in light) <= 0:
        note("bumps: a pass came back empty, their loss of light is not measured")
        return None
    clamps = sc.cycles.sample_clamp_direct, sc.cycles.sample_clamp_indirect
    sc.cycles.sample_clamp_direct = sc.cycles.sample_clamp_indirect = 0
    swap = IdSwap(looks)
    img = new_image(f"nb_bump_ids{tag}", True)
    try:
        bake("EMIT", img, [proxy], 1, margin=0)
    finally:
        swap.restore()
        sc.cycles.sample_clamp_direct, sc.cycles.sample_clamp_indirect = clamps
    ids = np.rint(pixels(img)[..., 0]).astype(np.int32)
    bpy.data.images.remove(img)
    step = ATLAS // size
    lost = {i: v for i, v in losses(*light, ids[step // 2::step, step // 2::step]).items()
            if swap.names[i - 1] in bake_mats}  # the others keep their own maps, whole
    if not lost:
        return None
    note("bumps lose light, taken from the colour: " + ", ".join(
        f"{swap.names[i - 1]} {v:.2f}" for i, v in sorted(lost.items(), key=lambda x: x[1])[:12]))
    table = np.ones(max(int(ids.max()), max(lost)) + 1, dtype=np.float32)
    for i, v in lost.items():
        table[i] = v
    return fill_gaps(np.repeat(table[ids][..., None], 3, axis=2), ids > 0)[..., :1]


page_sss = [bool(sss_mats & {s.material.name for o in objs for s in o.material_slots if s.material}) for objs in pages]
# The lightmaps first, on the untouched materials (a diffuse bake after the emission swaps came back black on
# some scenes, and the light should bounce off the materials Cycles renders).
for k, objs in enumerate(pages):
    if not any(o in lm_set for o in objs):
        continue
    proxy, proxy_done = bake_proxy(objs)
    # Joined into the proxy, a material's Object and Generated coordinates are the proxy's: the Monster's
    # softboxes, whose strength follows an object-space gradient, gave off almost nothing and the room baked at
    # a quarter of Cycles' light. The material bakes already read per-part coordinates (CoordSwap); the
    # lightmap does too, and so does everything around the proxy that lights it.
    around = [o for o in sc.objects if o.type == "MESH" and o is not proxy and not o.hide_render]
    undo_attrs = coord_attrs(around)
    looks = [mats[n] for n in sorted(graded)]
    # Parts some rays don't see (a sky that casts no shadow) stay so in the proxy (rays.py).
    partly = sorted({sl.material.name for o in objs if any(unseen(o)) for sl in o.material_slots
                     if sl.material and sl.material.name in mats})
    if graded & {sl.material.name for sl in proxy.material_slots if sl.material}:
        # What Shader to RGB sees: the lamps and the sky on a white surface, no bounces (as in EEVEE), and no light
        # from meshes that glow, such as Gaku's painted sky.
        shown = {sl.material for o in around + [proxy] for sl in o.material_slots if sl.material}
        white = Unlit([m for m in shown if m.use_nodes], 1.0)
        coords = CoordSwap(shown)
        through = Unseen([mats[n] for n in partly], "nb_unseen")
        sky, world = sky_light(sc, OUT) if LM_DENOISE else None, sc.world
        if sky:
            sc.world = None
        try:
            x, _, normals = bake_lightmap(proxy, f"_{k}_flat", False, ("DIRECT",), min(LM_SAMPLES, 48))
            page_flat[k] = denoise(x, f"flat{k}", normals) if LM_DENOISE else x
            if sky:
                page_flat[k] = page_flat[k] + sky(normals)
        finally:
            sc.world = world
            through.restore()
            coords.restore()
            white.restore()
    if all(sl.material and (sl.material.name in graded or not any(
            n.bl_idname in REFLECTIVE for nt in trees(sl.material) for n in nt.nodes)) for sl in proxy.material_slots):
        note(f"page {k}: nothing reflects light, no lightmap to bake")
        page_lm[k] = np.zeros((ATLAS, ATLAS, 3), dtype=np.float32)
        undo_attrs()
        proxy_done()
        continue
    dark = Unlit(looks, 0.0)
    zeros = NoZero({sl.material for o in around + [proxy] for sl in o.material_slots if sl.material})
    coords = CoordSwap({sl.material for o in around + [proxy] for sl in o.material_slots if sl.material})
    through = Unseen([mats[n] for n in partly], "nb_unseen")
    try:
        page_lm[k], page_full[k], normals = bake_lightmap(proxy, f"_{k}", page_sss[k])
        places = small_places(proxy) if LM_DENOISE else None
        page_loss[k] = bump_loss(proxy, f"_{k}")
    finally:
        through.restore()
        coords.restore()
        zeros.restore()
        dark.restore()
        undo_attrs()
        proxy_done()
    if LM_DENOISE:
        for name, page in (("irr", page_lm), ("full", page_full)):
            if page[k] is None:
                continue
            clean = denoise(page[k], f"{name}{k}", normals)
            if places is not None:
                t, small = time.time(), places[1] > 0
                clean[small] = smooth(page[k], places[0], normals, places[1])[small]
                note(f"light on small islands smoothed: {100 * small.mean():.0f}% of the page, {time.time() - t:.0f}s")
            page[k] = clean
# Older shader trees (Diffuse, Glossy, ... joined by Mix shaders) as one Principled, so the bakes read their
# colours and textures (legacy.py).
modernized = [n for n in sorted(bake_mats) if modernize(mats[n])]
if modernized:
    note(f"{len(modernized)} older shader trees baked through a Principled BSDF")
for k, objs in enumerate(pages):
    if not any(o in bake_set for o in objs):
        continue
    proxy, proxy_done = bake_proxy(objs)
    try:
        page_maps[k] = bake_maps(proxy, [s.material for s in proxy.material_slots if s.material], page_sss[k],
                                 page_flat[k])
    finally:
        proxy_done()

# Diffuse and translucent layers added up can return more than all the light (Barcelona Pavilion's lilies: 0.8 and
# 0.7). An image stops at 1, each channel on its own, and the petals came out dark and pink: what is over goes into
# the light on them.
for k, maps in enumerate(page_maps):
    if maps and page_lm[k] is not None:
        base = maps["base"][..., :3]
        over = np.maximum(1.0, base.max(axis=2))
        if (over > 1.004).any():
            note(f"page {k}: {100 * float((over > 1.004).mean()):.1f}% of the texels return up to {over.max():.2f} "
                 "of the light: the rest went into the lightmap")
            base /= over[..., None]
            page_lm[k] = page_lm[k] * over[..., None]

for k, maps in enumerate(page_maps):
    if maps and page_loss[k] is not None and page_lm[k] is not None:
        maps["base"][..., :3] *= page_loss[k]
        page_lm[k] = page_lm[k] / page_loss[k]

if any(x is not None for x in page_lm):
    for k in range(len(pages)):
        if page_full[k] is not None and "sss" in page_maps[k]:
            mask = page_maps[k]["sss"]
            irr = page_lm[k]
            grey = (0.2126 * irr[..., 0] + 0.7152 * irr[..., 1] + 0.0722 * irr[..., 2])[..., None]
            # The light's colour, from the texels that scatter nothing: the lightmap keeps it and the albedo loses
            # it, so Render (whose lights have that colour) doesn't tint the scattered colour a second time.
            plain = (~mask) & (grey[..., 0] > 1e-3)
            tint = np.ones(3, dtype=np.float32)
            if plain.any():
                tint = (irr[plain] / grey[plain]).mean(axis=0)
                tint = tint / max(1e-4, float(0.2126 * tint[0] + 0.7152 * tint[1] + 0.0722 * tint[2]))
            light = grey * tint
            eff = page_full[k] / np.maximum(light, 1e-4)
            page_maps[k]["base"][..., :3][mask] = np.clip(eff[mask], 0, 1)
            irr[mask] = light[mask]
            note(f"page {k}: {int(mask.sum())} subsurface texels get their scattered colour as albedo "
                 f"(light tint {np.round(tint, 3).tolist()})")
    lit = np.concatenate([x[x.max(axis=2) > 1e-6] for x in page_lm if x is not None])
    p99 = float(np.percentile(lit.max(axis=1), 99.5)) if lit.size else 1.0
    top = max(float(x.max()) for x in page_lm if x is not None)
    scale = max(1e-4, min(top, 1.5 * p99))
    files = []
    for k, x in enumerate(page_lm):
        name = "lightmap.png" if k == 0 else f"lightmap_{k}.png"
        if x is None:
            x = np.zeros((ATLAS, ATLAS, 3), dtype=np.float32)
        save_png(np.clip(x / scale, 0, 1), os.path.join(OUT, name), srgb_encode=True)
        files.append(name)
    lm_info = {"file": files[0], "scale": scale, "uv": 1, "objects": len(lm_objs),
               "clipped": float(np.mean([(x.max(axis=2) > scale).mean() for x in page_lm if x is not None]))}
    if len(files) > 1:
        lm_info["pages"] = files
    note(f"lightmap scale {scale:.4g} (p99.5 {p99:.4g})" + (f", {len(files)} pages" if len(files) > 1 else ""))

# ------------------------------------------------------------------ replace baked materials
for m in mats.values():
    if m.node_tree and "nb_bake_target" in m.node_tree.nodes:
        m.node_tree.nodes.remove(m.node_tree.nodes["nb_bake_target"])


def page_files(k):
    sfx = "" if k == 0 else f"_{k}"
    return [f"_base{sfx}.png", f"_orm{sfx}.png", f"_normal{sfx}.png", f"_emission{sfx}.png"]


def baked_page_materials(k, maps, objs):
    """Write one page's maps and give its objects materials that read them through nb_atlas."""
    f_base, f_orm, f_nrm, f_emi = page_files(k)
    base = maps["base"][..., :3]
    rough = maps["rough"]
    metal = maps["metal"]
    alpha = maps["alpha"]
    covered = maps["base"][..., 3] > 0
    base = fill_gaps(base, covered)
    save_png(np.clip(base, 0, 1), os.path.join(OUT, f_base), srgb_encode=True)
    orm = np.stack([np.ones_like(rough), np.clip(rough, 0, 1), np.clip(metal, 0, 1)], axis=2)
    save_png(fill_gaps(orm, covered), os.path.join(OUT, f_orm))
    save_png(np.clip(fill_gaps(maps["normal"][..., :3], covered), 0, 1), os.path.join(OUT, f_nrm))
    emi = maps["emission"][..., :3]
    # The bake weights emission by coverage; blending multiplies by alpha again, so undo it once here.
    emi = emi / np.maximum(alpha, 0.05)[..., None]
    # The brightest emitter sets the scale: neon and lamps keep their full strength (8-bit sRGB keeps the
    # dim ones usable).
    emax = float(emi.max()) if (emi > 0).any() else 0.0
    has_emission = emax > 1e-4
    # The materials with a lit texel in the map as it is written (8-bit sRGB). Only they get it: a material that
    # reads the shared map counts as a light as a whole, and the path tracer then samples every triangle of the
    # scene for light (Monster Under the Bed: 499,983 triangles, of which 9,324 are on materials that emit).
    # WebP also leaves a faint glow around the lit texels, which the others would pick up.
    emits = set()
    if has_emission:
        save_png(np.clip(emi / emax, 0, 1), os.path.join(OUT, f_emi), srgb_encode=True)
        ids = emitting_ids(maps["ids"], emi.max(axis=2) / emax > 0.5 / 255 / 12.92)
        emits = {maps["id_names"][i - 1] for i in ids or () if i <= len(maps["id_names"])}
        if not emits or max(ids) > len(maps["id_names"]):
            note(f"page {k}: can't tell which materials emit, all of them get the emission map")
            emits = set(maps["id_names"])
    has_alpha = bool(alpha_mats)

    def load(name, colorspace):
        img = bpy.data.images.load(os.path.join(OUT, name), check_existing=False)
        img.colorspace_settings.name = colorspace
        img.name = name
        return img

    i_base = load(f_base, "sRGB")
    i_orm = load(f_orm, "Non-Color")
    i_nrm = load(f_nrm, "Non-Color")
    i_emi = load(f_emi, "sRGB") if has_emission else None
    page_images.update({i_base.name: ATLAS, i_orm.name: ATLAS // 2, i_nrm.name: ATLAS // 2})
    if i_emi:  # hand-graded looks have all their colours here
        page_images[i_emi.name] = ATLAS if graded else ATLAS // 2
    if has_alpha:
        a = np.concatenate([np.clip(base, 0, 1), np.clip(alpha, 0, 1)[..., None]], axis=2)
        save_png(a, os.path.join(OUT, f_base), srgb_encode=True)
        i_base.reload()
    names = sorted({s.material.name for o in objs for s in o.material_slots if s.material} & bake_mats)
    replaced, solid, solid_faces = {}, {}, {}

    def sort_alpha(name):
        """drawn_as for one material: {object: which of its faces are solid}, how to draw the rest, its opacity."""
        uvs, faces, own, count = [], [], [], 0
        for o in objs:
            slots = [i for i, s in enumerate(o.material_slots) if s.material and s.material.name == name]
            if o not in bake_set or not slots:
                continue
            me = o.data
            me.calc_loop_triangles()
            n = len(me.loop_triangles)
            loops, poly = np.empty(n * 3, dtype=np.int32), np.empty(n, dtype=np.int32)
            me.loop_triangles.foreach_get("loops", loops)
            me.loop_triangles.foreach_get("polygon_index", poly)
            slot = np.empty(len(me.polygons), dtype=np.int32)
            me.polygons.foreach_get("material_index", slot)
            uv = np.empty(len(me.loops) * 2, dtype=np.float32)
            me.uv_layers["nb_atlas"].uv.foreach_get("vector", uv)
            mine = np.isin(slot[poly], slots)
            uvs.append(uv.reshape(-1, 2)[loops.reshape(-1, 3)[mine]])
            faces.append(poly[mine] + count)
            own.append((o, slot, slots, count))
            count += len(me.polygons)
        if not count or not sum(map(len, uvs)):
            return None
        up = alpha[::-1]  # rows from v = 0
        whole, how, mean = drawn_as(up, np.concatenate(uvs), np.concatenate(faces), count)
        return {o: whole[c:c + len(slot)] & np.isin(slot, slots) for o, slot, slots, c in own}, how, mean

    for name in names:
        old = mats[name]
        p = principled_of(old)
        nm = bpy.data.materials.new(old.name + (" (baked)" if len(pages) == 1 else f" (baked {k})"))
        nm.use_nodes = True
        nm.use_backface_culling = name in culled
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
        drawn = sort_alpha(name) if name in alpha_mats else None
        if drawn:
            solid_faces[name], how, mean = drawn
            opacity = tb.outputs["Alpha"]
            if how == "MASK":
                cut = nt.nodes.new("ShaderNodeMath")  # the exporter reads a rounded alpha as a cut-out at 0.5
                cut.operation = "ROUND"
                nt.links.new(opacity, cut.inputs[0])
                opacity = cut.outputs[0]
            elif how == "BLEND" and mean > 0.55 and not is_glass(old):
                nm["nb_layers"] = 1  # leaves over leaves: the viewer lets them hide what is behind
            if how:
                nt.links.new(opacity, bsdf.inputs["Alpha"])
                nm.surface_render_method = "BLENDED"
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
        if name in emits:
            te = tex(i_emi)
            nt.links.new(te.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = emax
        if p is not None:
            for kk in ("IOR", "Transmission Weight", "Coat Weight", "Coat Roughness", "Anisotropic",
                       "Anisotropic Rotation"):
                if kk in p.inputs and kk in bsdf.inputs and not p.inputs[kk].links:
                    bsdf.inputs[kk].default_value = p.inputs[kk].default_value
            # glTF's own is 0.5. A texture for it would be one more page: its mean over the material is close enough.
            bsdf.inputs[SPECULAR].default_value = (maps.get("specular", {}).get(name, 0.5) if p.inputs[SPECULAR].links
                                                   else p.inputs[SPECULAR].default_value)
        replaced[name] = nm
        if drawn and how and any(f.any() for f in solid_faces[name].values()):
            solid[name] = whole = nm.copy()
            whole.name = nm.name + " solid"
            whole.pop("nb_layers", None)
            whole.surface_render_method = "DITHERED"
            i = whole.node_tree.nodes["Principled BSDF"].inputs["Alpha"]
            whole.node_tree.links.remove(i.links[0])
            i.default_value = 1.0
    if solid_faces:
        ways = [replaced[n].node_tree.nodes["Principled BSDF"].inputs["Alpha"].links for n in solid_faces]
        note(f"page {k}: of {len(ways)} materials with alpha {sum(not x for x in ways)} are solid all over, "
             f"{sum(bool(x) and x[0].from_node.type == 'MATH' for x in ways)} cut out")
    if has_emission:
        note(f"page {k}: {len(emits & set(names))} of {len(names)} baked materials emit: "
             + ", ".join(sorted(emits & set(names))[:12]))
    for o in objs:
        if o not in bake_set:
            continue
        used = [s.material.name if s.material else None for s in o.material_slots]
        for s in o.material_slots:
            if s.material and s.material.name in replaced:
                s.material = replaced[s.material.name]
        for name in {n for n in used if n in solid}:
            whole = solid_faces[name][o]
            if whole.any():
                slot = np.empty(len(whole), dtype=np.int32)
                o.data.polygons.foreach_get("material_index", slot)
                o.data.materials.append(solid[name])
                slot[whole] = len(o.data.materials) - 1
                o.data.polygons.foreach_set("material_index", slot)
    return len(replaced)


baked_maps = any(page_maps)
if baked_maps:
    n_baked = sum(baked_page_materials(k, maps, pages[k]) for k, maps in enumerate(page_maps) if maps)
    note(f"{n_baked} baked materials")

# Big source textures are resized for the web. The baked pages are not such pictures: at 1024 of 4096 texels their
# small islands ran into each other (Italian Flat's cushions and rug were speckled). Colours stay whole, the pages of
# normals and roughness/metal take half.
for img in bpy.data.images:
    limit = max(MAX_TEX, page_images.get(img.name, 0))
    if img.users and max(img.size) > limit and img.source == "FILE":
        s = limit / max(img.size)
        try:
            img.scale(max(1, int(img.size[0] * s)), max(1, int(img.size[1] * s)))
        except Exception as e:
            note(f"resize {img.name}: {e}")

def clear_clip_start():
    """Interiors shot through a wall: the film camera stands behind it with a clip start of a metre or two, and
    Cycles never sees what is nearer. The live view and the path tracer have no such clip, so after the bakes
    (which keep the wall's light and shadow) the faces nearer than the clip start inside the camera's view are only
    there from their far side (clip_wall.py)."""
    cam = sc.camera
    if cam is None or cam.data.type != "PERSP" or cam.data.clip_start < 0.3:
        return
    cs = cam.data.clip_start
    inv = np.array(cam.matrix_world.inverted(), dtype=np.float64)
    rx, ry = sc.render.resolution_x * sc.render.pixel_aspect_x, sc.render.resolution_y * sc.render.pixel_aspect_y
    tx = math.tan(cam.data.angle_x / 2) if rx >= ry else math.tan(cam.data.angle_y / 2) * rx / ry
    ty = tx * ry / rx
    # A phone's picture is taller than the film's and a visitor turns: what hangs on that wall above the frame would
    # hang before them (Italian Flat's pictures). What stands beside or below it is the ground of the room; it stays.
    top, side = max(ty, 1.3 * tx), tx + math.tan(math.radians(min(ORBIT_LIMIT, 30)))
    gone = 0
    for o in meshes:
        me = o.data
        n = len(me.vertices)
        if not n:
            continue
        co = np.empty(n * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        m = inv @ np.array(o.matrix_world, dtype=np.float64)
        p = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        depth = -p[:, 2]
        if depth.min() >= cs:
            continue
        near = []
        for f in me.polygons:
            idx = list(f.vertices)
            d = depth[idx]
            if d.max() >= cs or d.max() <= 0:
                continue
            # Some part of the face inside the view: at its depth it covers the frame.
            dd = np.maximum(d, 1e-3)
            x, y = p[idx, 0] / dd, p[idx, 1] / dd
            wide = side if y.min() > ty else tx
            if x.max() < -wide or x.min() > wide or y.max() < -ty or y.min() > top:
                continue
            near.append(f.index)
        if near:
            gone += len(near)
            if me.users > 1:
                o.data = me = me.copy()
            turn_away(me, near, m)
    if gone:
        note(f"{gone} faces nearer than the film camera's clip start ({cs:g}) are drawn from their far side only")


try:
    clear_clip_start()
except Exception as e:  # noqa: BLE001
    note(f"clip start not applied: {e}")


if portals:
    try:
        _shown = {o for o in cards if not o.hide_render}
        _msg = apply_portals(sc, portals, meshes)
        # A card whose sky went into the world must not light the room a second time as an area light.
        cards = [o for o in cards if o not in _shown or not o.hide_render]
    except Exception as e:
        _msg = f"sky portal left as baked: {e}"
    if _msg:
        note(_msg)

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
        # (the Barcelona Pavilion's evening is a photo in a plain Image Texture)
        if n.bl_idname in ("ShaderNodeTexEnvironment", "ShaderNodeTexImage") and n.image:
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
portals_ = []
for o in sc.objects:
    if o.type != "LIGHT" or not renders(o):
        continue
    L = o.data
    if L.type == "AREA" and L.cycles.is_portal:
        portals_.append(o.name)  # gives no light: it tells Cycles where the sky comes in
        continue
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
    # Cycles' light is its power and colour times what its node tree emits (light_nodes.py): Emission strength
    # and colour (Blackbody), Light Falloff, a Ray Length fade. The lightmaps see all of it; the path tracer only
    # what is written here.
    shader = light_shader(L)
    col = [c * t for c, t in zip(col, shader["tint"])]
    if getattr(L, "use_temperature", False):
        col = [c * t for c, t in zip(col, blackbody(L.temperature))]
    energy = float(L.energy) * shader["strength"] * 2.0 ** float(getattr(L, "exposure", 0.0))
    rec = {"id": o.name, "kind": kind, "color": col, "energy": energy}
    if shader["falloff"]:
        rec["falloff"] = shader["falloff"]
    for n in shader["notes"]:
        note(f"light {o.name}: {n}")
    if not o.visible_glossy:
        rec["glossy"] = False  # lights surfaces, but no highlight or mirror image (Blender ray visibility)
    lights.append(rec)
if portals_:
    note(f"{len(portals_)} light portals left out: {', '.join(portals_)}")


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
        "clip_start": round(d.clip_start, 4),
        **({"pivot": round(PIVOT, 4)} if PIVOT else {}),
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
          export_image_quality=88,
          # Materials are factors, images or baked maps by now; pack.py would keep the colours, and viewers multiply
          # by them.
          export_vertex_color="NONE", export_all_vertex_colors=False,
          # Pages: each object carries its atlas page (`nb_page`) for the viewer's lightmap.
          export_extras=len(pages) > 1 or any("nb_layers" in m or "nb_wall" in m for m in bpy.data.materials),
          # Otherwise the exporter goes to frame 0 first: what is keyed left the place it was baked in (DOGWALK's trees).
          export_current_frame=not (ANIM and animated))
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
    pkw.update(filepath=os.path.join(OUT, "preview.raw.glb"), export_animations=False,
               export_current_frame=True)
    for k in ("export_animation_mode", "export_frame_range", "export_force_sampling", "export_frame_step",
              "export_optimize_animation_size"):
        pkw.pop(k, None)
    bpy.ops.export_scene.gltf(**pkw)
    note(f"preview.raw.glb {os.path.getsize(pkw['filepath']) / 1e6:.1f} MB")

for name in [f for k in range(max(1, len(pages))) for f in page_files(k)]:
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
    # Sets built for one camera: the orbit stays within this many degrees of the film's view.
    "orbit_limit": ORBIT_LIMIT or None,
    "atlas": {"size": ATLAS, "pages": max(1, len(pages)), "objects": len(needs_atlas),
              "baked_materials": sorted(bake_mats),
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
