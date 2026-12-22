"""Wet ground and other flat, smooth surfaces that should mirror the scene in a real-time viewer.

A reflection probe can't show the shop's neon in a puddle; a planar reflection can. This picks the
materials worth one: their surfaces face up for at least 40% of their area and their roughness goes as
low as 0.2 (a Principled constant, or the low end of a Map Range driving it). The viewer finds the
heights of the meshes using them and renders one mirrored view per height.

A Glass BSDF counts too where it covers at least 2% of the scene's footprint: that is water (Barcelona Pavilion's
pool), not a table top.

    blender -b --disable-autoexec scene.blend --python interop/web/planar.py

blend_to_web.py records the result in scene.json as `planar`.
"""
import bpy
from mathutils import Vector

MAX_ROUGHNESS = 0.2
MIN_UP_AREA = 0.4
MIN_POOL = 0.02


def glass_roughness(mat):
    """Of a material whose surface is a Glass BSDF and nothing else."""
    if not (mat and mat.use_nodes and mat.node_tree):
        return None
    out = mat.node_tree.get_output_node("ALL")
    links = out.inputs["Surface"].links if out else ()
    n = links[0].from_node if links else None
    if n is None or n.bl_idname != "ShaderNodeBsdfGlass" or n.inputs["Roughness"].is_linked:
        return None
    return n.inputs["Roughness"].default_value


def footprint(objects):
    pts = [o.matrix_world @ Vector(c) for o in objects for c in o.bound_box]
    if not pts:
        return 0.0
    return (max(p.x for p in pts) - min(p.x for p in pts)) * (max(p.y for p in pts) - min(p.y for p in pts))


def lowest_roughness(mat):
    if not (mat and mat.use_nodes and mat.node_tree):
        return None
    p = next((n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if not p:
        return None
    i = p.inputs["Roughness"]
    if not i.is_linked:
        return i.default_value
    n = i.links[0].from_node
    if n.bl_idname == "ShaderNodeMapRange":
        return min(n.inputs["To Min"].default_value, n.inputs["To Max"].default_value)
    return None


def planar_materials(scene, objects=None):
    """Names of materials that should get a planar reflection (none for animated scenes)."""
    objects = [o for o in (objects or scene.objects) if o.type == "MESH" and not o.hide_render]
    area, up = {}, {}
    for o in objects:
        nm = o.matrix_world.to_3x3().inverted().transposed()
        for p in o.data.polygons:
            if p.material_index >= len(o.material_slots):
                continue
            m = o.material_slots[p.material_index].material
            if not m:
                continue
            a = p.area * abs(o.matrix_world.determinant()) ** (2 / 3)
            area[m.name] = area.get(m.name, 0.0) + a
            if (nm @ p.normal).normalized().z > 0.98:
                up[m.name] = up.get(m.name, 0.0) + a
    out = []
    for name, total in area.items():
        r = lowest_roughness(bpy.data.materials.get(name))
        if r is None and up.get(name, 0.0) >= MIN_POOL * footprint(objects):
            r = glass_roughness(bpy.data.materials.get(name))
        if r is not None and r <= MAX_ROUGHNESS and total > 0 and up.get(name, 0.0) / total >= MIN_UP_AREA:
            out.append(name)
    return sorted(out)


if __name__ == "__main__":
    print("planar", planar_materials(bpy.context.scene))
