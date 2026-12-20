"""Sky portals: window cards that light a room with the sky, as the world instead.

Archviz scenes (Classroom) often light an interior through cards in the window openings: a Mix Shader of a
Transparent BSDF and an Emission whose colour is a Sky or Environment texture, looked up through Texture
Coordinate > Reflection, and a black world. The lightmap bakes see the cards as Cycles does. The path tracer has
no such cards (emissive meshes reach it only by chance hits, and the sun inside the emission never), so Render
came out darker than the live view and without the patches of sunlight.

After the bakes, `apply` moves the portal's sky into the world, mirrored across the window plane the way the
reflection lookup sees it, and takes the cards out of what renders and exports: the probe, the path tracer's
world map and the live view's background then show that sky through the same windows.
"""
import bpy
from mathutils import Vector

SKY = {"ShaderNodeTexSky", "ShaderNodeTexEnvironment"}
# Inputs that only say where to look: the copy reads the mirrored world direction instead.
WHERE = {"ShaderNodeTexCoord", "ShaderNodeNewGeometry", "ShaderNodeUVMap"}
SKIP_PROPS = {
    "name", "label", "location", "location_absolute", "width", "height", "dimensions", "parent", "select",
    "color", "use_custom_color", "hide", "mute", "show_options", "show_preview", "show_texture", "warning_propagation",
    "color_tag",
}


def _surface(mat):
    if not (mat and mat.use_nodes and mat.node_tree):
        return None
    outs = [n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
    act = [n for n in outs if n.is_active_output] or outs
    if not act or not act[0].inputs["Surface"].links:
        return None
    return act[0].inputs["Surface"].links[0].from_node


def emission_of(mat):
    """The Emission node of a sky portal material, else None."""
    mix = _surface(mat)
    if mix is None or mix.bl_idname != "ShaderNodeMixShader":
        return None
    subs = [i.links[0].from_node for i in list(mix.inputs)[1:] if i.links]
    if sorted(n.bl_idname for n in subs) != ["ShaderNodeBsdfTransparent", "ShaderNodeEmission"]:
        return None
    em = next(n for n in subs if n.bl_idname == "ShaderNodeEmission")
    seen, stack = set(), [em]
    while stack:
        n = stack.pop()
        if n.name in seen:
            continue
        seen.add(n.name)
        if n.bl_idname in SKY:
            return em
        for i in n.inputs:
            for link in i.links:
                stack.append(link.from_node)
    return None


def find(meshes, *, static_basis=False):
    """Sky portals among the meshes, before any material is swapped for a baked one:
    {"emission": node, "normal": Vector, "faces": [(object, slot indices, every face is portal)]}, or None."""
    found, best = [], (0.0, None, None)
    for o in meshes:
        idx = {i for i, s in enumerate(o.material_slots) if s.material and emission_of(s.material)}
        if not idx:
            continue
        me = o.data
        polys = [p for p in me.polygons if p.material_index in idx]
        if not polys:
            continue
        found.append((o, idx, len(polys) == len(me.polygons)))
        matrix = o.matrix_basis if static_basis else o.matrix_world
        nm = matrix.inverted().transposed().to_3x3()
        for p in polys:
            a = p.area * abs(matrix.to_3x3().determinant()) ** (2 / 3)
            if a > best[0]:
                best = (a, (nm @ p.normal).normalized(), emission_of(o.material_slots[p.material_index].material))
    if not found or best[1] is None:
        return None
    return {"emission": best[2], "normal": Vector(best[1]), "faces": found}


def _copy_curves(a, b):
    for k in ("black_level", "white_level", "use_clip", "clip_min_x", "clip_min_y", "clip_max_x", "clip_max_y"):
        if hasattr(a, k):
            try:
                setattr(b, k, getattr(a, k))
            except Exception:
                pass
    for ca, cb in zip(a.curves, b.curves):
        while len(cb.points) < len(ca.points):
            cb.points.new(0.0, 0.0)
        while len(cb.points) > len(ca.points):
            cb.points.remove(cb.points[len(cb.points) - 1])
        for pa, pb in zip(ca.points, cb.points):
            pb.location = tuple(pa.location)
            pb.handle_type = pa.handle_type
    b.update()


def _copy(sock, nt, memo, where):
    """The output socket in node tree `nt` that stands for what feeds input `sock` (nodes recreated as needed)."""
    link = sock.links[0]
    n = link.from_node
    if n.bl_idname in WHERE:
        return where
    c = memo.get(n.name)
    if c is None:
        c = nt.nodes.new(n.bl_idname)
        memo[n.name] = c
        for p in n.bl_rna.properties:
            if p.is_readonly or p.identifier in SKIP_PROPS or p.identifier.startswith("bl_"):
                continue
            try:
                setattr(c, p.identifier, getattr(n, p.identifier))
            except Exception:
                pass
        if getattr(n, "mapping", None) is not None and getattr(c, "mapping", None) is not None:
            _copy_curves(n.mapping, c.mapping)
        for i, ci in zip(n.inputs, c.inputs):
            if hasattr(i, "default_value"):
                try:
                    ci.default_value = i.default_value
                except Exception:
                    pass
            if i.links:
                nt.links.new(_copy(i, nt, memo, where), ci)
            elif n.bl_idname in SKY and i.name == "Vector":
                nt.links.new(where, ci)
    return c.outputs[list(n.outputs).index(link.from_socket)]


def _dark(world):
    """The world adds no light of its own (portal scenes keep it black)."""
    if world is None:
        return True
    if not (world.use_nodes and world.node_tree):
        return max(world.color) < 1e-3
    for n in world.node_tree.nodes:
        if n.bl_idname == "ShaderNodeBackground":
            s = n.inputs["Strength"]
            c = n.inputs["Color"]
            if s.links or c.links:
                return False
            if s.default_value * max(tuple(c.default_value)[:3]) > 1e-3:
                return False
    return True


def apply(scene, info, meshes):
    """Sky into the world, cards out of `meshes` and the render. Returns a note, or None when nothing changed."""
    if not info or not _dark(scene.world):
        return None
    em = info["emission"]
    w = bpy.data.worlds.new("nb_portal_sky")
    w.use_nodes = True
    nt = w.node_tree
    bg = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeBackground")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mirror = nt.nodes.new("ShaderNodeVectorMath")
    mirror.operation = "REFLECT"
    nt.links.new(tc.outputs["Generated"], mirror.inputs[0])
    mirror.inputs[1].default_value = tuple(info["normal"])
    col, strength = em.inputs["Color"], em.inputs["Strength"]
    if col.links:
        nt.links.new(_copy(col, nt, {}, mirror.outputs["Vector"]), bg.inputs["Color"])
    else:
        bg.inputs["Color"].default_value = col.default_value
    bg.inputs["Strength"].default_value = strength.default_value if not strength.links else 1.0
    scene.world = w
    import bmesh

    gone, cut = [], 0
    for o, idx, whole in info["faces"]:
        if whole:
            o.hide_render = True
            if o in meshes:
                meshes.remove(o)
            gone.append(o.name)
            continue
        if o.data.users > 1:
            o.data = o.data.copy()
        bm = bmesh.new()
        bm.from_mesh(o.data)
        faces = [f for f in bm.faces if f.material_index in idx]
        cut += len(faces)
        bmesh.ops.delete(bm, geom=faces, context="FACES")
        bm.to_mesh(o.data)
        bm.free()
    return (f"sky portal: the world takes its sky (mirrored across {tuple(round(x, 2) for x in info['normal'])}), "
            f"cards out: {', '.join(gone) or '-'}" + (f", {cut} portal faces cut" if cut else ""))
