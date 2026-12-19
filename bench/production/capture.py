"""Extract the evaluated RENDER depsgraph in Blender, without executing embedded Python."""

import json
import math
import sys
import time
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parents[1] / "interop/web")]
import portal
from config import out, r, sc
from materials import (
    Materials,
    active,
    color,
    descendants,
    gradient_coords,
    source,
    world,
)

start = time.perf_counter()
materials = Materials()
blocks, lights, profiles, notes = [], [], [], []
result = dict(
    width=r.resolution_x,
    height=r.resolution_y,
    frame=sc.frame_current,
    exposure=sc.view_settings.exposure,
    bounces=sc.cycles.max_bounces,
    limits=dict(
        bounces=[sc.cycles.diffuse_bounces, sc.cycles.glossy_bounces, sc.cycles.transmission_bounces],
        clamp=[sc.cycles.sample_clamp_direct, sc.cycles.sample_clamp_indirect],
        blur=sc.cycles.blur_glossy,
        width=sc.cycles.filter_width,
        source_filter=sc.cycles.pixel_filter_type,
    ),
    lights=lights,
    profiles=profiles,
    materials=materials.table,
    blocks=blocks,
    notes=notes,
    triangles=0,
    curves=0,
)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-20)


def data(coll, attr, width, dtype=np.float32):
    a = np.empty(len(coll) * width, dtype)
    coll.foreach_get(attr, a)
    return a.reshape(-1, width)


def camera(o):
    m, c = o.matrix_world.normalized(), o.data
    if c.type != "PERSP":
        raise ValueError(c.type)
    d = m.to_3x3() @ Vector((0, 0, -1))
    up = m.to_3x3() @ Vector((0, 1, 0))
    focus = c.dof.focus_distance
    if c.dof.focus_object:
        focus = abs((c.dof.focus_object.matrix_world.translation - m.translation).dot(d))
    view = c.view_frame(scene=sc)
    xs = [p.x / -p.z for p in view]
    ys = [p.y / -p.z for p in view]
    result["near"] = c.clip_start
    result["shift"] = [(max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2]
    result["camera"] = dict(
        id=o.name,
        position=list(m.translation),
        target=list(m.translation + d),
        up=list(up),
        sensor_width_mm=(max(xs) - min(xs)) * c.lens,
        lens_mm=c.lens,
        dof_fstop=c.dof.aperture_fstop if c.dof.use_dof else None,
        dof_focus_dist=focus,
    )


def lamp(o, m):
    l = o.data
    if l.type == "AREA" and l.cycles.is_portal:
        notes.append([o.name, "portal sampling unavailable"])
        return
    p = m.translation
    d = -m.col[2].xyz.normalized()
    power, rgb = l.energy, list(l.color)
    root = active(l.node_tree, "OUTPUT_LIGHT")
    nodes = list(descendants(root))
    em = next((n for n in nodes if n.type == "EMISSION"), None)
    reach = 0.0
    if em:
        rgb = [a * b for a, b in zip(rgb, color(em.inputs[0]))]
        v = source(em.inputs[1])
        if not v:
            power *= em.inputs[1].default_value
        elif v.type in ("LIGHT_FALLOFF", "TEX_IES"):
            power *= v.inputs["Strength"].default_value
            notes.append([o.name, v.type + " scalar strength only"])
        else:
            notes.append([o.name, "linked strength"])
        if root.type == "MIX_SHADER":
            mapping = source(root.inputs[0])
            div = source(mapping.inputs[0]) if mapping and mapping.type == "MAP_RANGE" else None
            if (
                div
                and div.type == "MATH"
                and div.operation == "DIVIDE"
                and div.inputs[0].is_linked
                and div.inputs[0].links[0].from_socket.name == "Ray Length"
                and source(root.inputs[1]) == em
                and not root.inputs[2].is_linked
            ):
                reach = div.inputs[1].default_value
            else:
                notes.append([o.name, "light mix not supported"])
    k = dict(type=l.type.lower())
    if l.type == "SUN":
        k.update(direction=list(d), angle_deg=math.degrees(l.angle))
    elif l.type == "POINT":
        k.update(position=list(p), radius=l.shadow_soft_size)
    elif l.type == "SPOT":
        k.update(position=list(p), target=list(p + d), spot_deg=math.degrees(l.spot_size), blend=l.spot_blend)
    else:
        sx = l.size * m.col[0].xyz.length
        sy = (l.size_y if l.shape in ("RECTANGLE", "ELLIPSE") else l.size) * m.col[1].xyz.length
        if l.shape in ("DISK", "ELLIPSE"):
            sx *= math.sqrt(math.pi / 4)
            sy *= math.sqrt(math.pi / 4)
            notes.append([o.name, "disk as equal-area rectangle"])
        k.update(position=list(p), target=list(p + d), size=[sx, sy])
    profiles.append(dict(axis=list(m.col[0].xyz.normalized()), reach=reach))
    lights.append(dict(id=str(len(lights)) + o.name, kind=k, energy=power, color=rgb))


def emit(f, mat, arr, pane=False):
    if not arr.size:
        return
    if not np.isfinite(arr).all():
        raise ValueError("non-finite geometry")
    n = arr.size // 24
    result["triangles"] += n
    if result["triangles"] > 6000000:
        raise RuntimeError("shared machine triangle budget exceeded")
    key = materials.lookup(mat)
    if pane:
        variant = key + " [camera + glossy]"
        if variant not in materials.table:
            materials.table[variant] = dict(materials.table[key], camera_glossy=True)
            materials.audit[variant] = dict(materials.audit[key])
        key = variant
    blocks.append([key, n])
    arr.astype("<f4", copy=False).tofile(f)


def geometry(f, o, m, mesh):
    tri = mesh.loop_triangles
    if not len(tri):
        return
    matrix = np.array(m, np.float32)
    rot = matrix[:3, :3]
    if abs(np.linalg.det(rot)) < 1.0e-18:
        notes.append([o.name, "singular transform"])
        return
    local = data(mesh.vertices, "co", 3)
    pos = local @ rot.T + matrix[:3, 3]
    corners = data(mesh.loops, "vertex_index", 1, np.int32).ravel()
    v = np.empty((len(corners), 8), np.float32)
    v[:, :3] = pos[corners]
    v[:, 3:6] = unit(data(mesh.corner_normals, "vector", 3) @ np.linalg.inv(rot))
    uv = next((a for a in mesh.uv_layers if a.active_render), mesh.uv_layers.active)
    v[:, 6:] = data(uv.data, "uv", 2) if uv else 0.0
    ix = data(tri, "loops", 3, np.int32)
    if np.linalg.det(rot) < 0:
        ix = ix[:, ::-1]
    ids = data(tri, "material_index", 1, np.int32).ravel()
    for slot in np.unique(ids):
        mat = o.material_slots[int(slot)].material if slot < len(o.material_slots) else None
        corners3 = v[ix[ids == slot]]
        plane = gradient_coords(mat, local) if len(tri) <= 16 else None
        if plane is not None:
            materials.planes[mat.name_full] = plane
            lo, hi = plane
            corners3[:, :, 6:] = (local[corners[ix[ids == slot]], :2] - lo[:2]) / (hi - lo)[:2]
        pane = (
            not o.visible_shadow
            and not o.visible_diffuse
            and not o.visible_transmission
            and o.visible_camera
            and o.visible_glossy
        )
        emit(f, mat, corners3, pane)


def ribbons(f, o, m, segments=8):
    # Keep every strand. Subsample length only; widths and positions come from evaluated Curves.
    a = o.data.attributes
    points = data(a["position"].data, "vector", 3)
    rad = data(a["radius"].data, "value", 1)
    offsets = data(o.data.curve_offset_data, "value", 1, np.int32).ravel()
    mat = o.active_material
    roots = None
    attr = a.get("surface_uv_coordinate")
    if attr and attr.domain == "CURVE" and attr.data_type == "FLOAT2" and mat:
        roots = data(attr.data, "vector", 2)
        materials.hair_grid.add(mat.name_full)
    eye = np.array(result["camera"]["position"], np.float32)
    t = np.array(m, np.float32)
    result["curves"] += len(offsets) - 1
    notes.append([o.name, len(points), "curve points to camera-facing ribbons", segments])
    for i in range(0, len(offsets) - 1, 8192):
        b = offsets[i : i + 8193]
        u = np.linspace(0, 1, segments + 1, dtype=np.float32)
        ids = b[:-1, None] + np.rint(np.maximum(np.diff(b) - 1, 0)[:, None] * u).astype(np.int32)
        p = points[ids] @ t[:3, :3].T + t[:3, 3]
        radius = rad[ids] * np.linalg.norm(t[:3, 0])
        tangent = unit(np.gradient(p, axis=1))
        side = unit(np.cross(tangent, eye - p))
        n = unit(np.cross(side, tangent))
        v = np.empty((len(p), segments + 1, 2, 8), np.float32)
        for j, k in enumerate((-1, 1)):
            v[:, :, j, :3] = p + k * radius * side
            v[:, :, j, 3:6] = unit(n + k * side)
            v[:, :, j, 6] = u
            v[:, :, j, 7] = 0.5
        quads = np.concatenate((v[:, :-1], v[:, 1:]), axis=2)
        if roots is not None:
            # Keep samples inside the chart border under bilinear filtering.
            root = np.clip(roots[i : i + len(p)], 0.006, 0.994)
            grid = np.array([(k % 4, k // 4) for k in range(8)], np.float32)
            quads[:, :, :, 6:] = ((root[:, None, :] + grid) / (4, 2))[:, :, None, :]
        emit(f, mat, quads[:, :, [0, 1, 2, 2, 1, 3]])


class Capture(bpy.types.RenderEngine):
    bl_idname = "NB_PRODUCTION"
    bl_label = "NeoBlender production"

    def render(self, dg):
        try:
            assert dg.mode == "RENDER"
            camera(dg.scene_eval.camera)
            with (out / "geometry.bin").open("wb") as f:
                for i in dg.object_instances:
                    if not i.show_self:
                        continue
                    o, m = i.object, i.matrix_world
                    if o.type == "LIGHT":
                        lamp(o, m)
                    elif o.type == "CURVES":
                        ribbons(f, o, m)
                    elif o.type in ("MESH", "CURVE", "SURFACE", "FONT", "META"):
                        if not o.visible_shadow and (not o.visible_camera or not o.visible_diffuse):
                            if (
                                not o.visible_diffuse
                                and not o.visible_transmission
                                and o.visible_camera
                                and o.visible_glossy
                            ):
                                notes.append([o.name, "camera + glossy pane"])
                            else:
                                notes.append([o.name, "ray-selective pane omitted"])
                                continue
                        if o.type == "MESH":
                            geometry(f, o, m, o.data)
                        else:
                            try:
                                mesh = o.to_mesh()
                                if mesh:
                                    geometry(f, o, m, mesh)
                            finally:
                                o.to_mesh_clear()
                    elif o.type in ("VOLUME", "POINTCLOUD"):
                        notes.append([o.name, "unsupported " + o.type])
            self.end_result(self.begin_result(0, 0, 1, 1))
        except Exception:
            result["error"] = traceback.format_exc()


meshes = [o for o in sc.objects if o.type == "MESH"]
change = portal.apply(sc, portal.find(meshes), meshes)
if change:
    notes.append(change)
result["environment"] = world(sc.world)
bpy.utils.register_class(Capture)
r.engine = Capture.bl_idname
bpy.ops.render.render(scene=sc.name)
if "error" in result or not result["triangles"]:
    raise RuntimeError(result.get("error", "empty capture"))
materials.bake()
result["tiles"] = len(materials.tiles)
(out / "scene.json").write_text(json.dumps(result, indent=2))
(out / "audit.json").write_text(json.dumps(materials.audit, indent=2))
print(
    "RESULT "
    + json.dumps(
        dict(
            triangles=result["triangles"],
            curves=result["curves"],
            lights=len(lights),
            materials=len(materials.table),
            tiles=result["tiles"],
            seconds=time.perf_counter() - start,
        )
    )
)
