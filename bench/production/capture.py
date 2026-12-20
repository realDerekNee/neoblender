"""Extract the evaluated RENDER depsgraph in Blender, without executing embedded Python."""

import gzip
import json
import math
import os
import sys
import time
import traceback
import shutil
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parents[1] / "interop/web")]
import portal
from node_graph import bind_instance, corner_uv, strand_offsets, Unsupported
import displacement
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
dependencies = sorted(set(bpy.utils.blend_paths(absolute=True, packed=False)))
load_ms = (time.time_ns() - int(os.environ["NB_BENCH_LAUNCH_NS"])) / 1.0e6
materials = Materials()
blocks, lights, profiles, notes = [], [], [], []
result = dict(
    width=r.resolution_x,
    height=r.resolution_y,
    frame=sc.frame_current,
    exposure=sc.view_settings.exposure,
    cycles={k: getattr(sc.cycles, k) for k in (
        "max_bounces", "diffuse_bounces", "glossy_bounces", "transmission_bounces",
        "transparent_max_bounces", "volume_bounces", "sample_clamp_direct",
        "sample_clamp_indirect", "blur_glossy", "caustics_reflective", "caustics_refractive", "use_light_tree",
        "min_light_bounces", "min_transparent_bounces",
    )},
    bounces=sc.cycles.max_bounces,
    limits=dict(
        bounces=[sc.cycles.diffuse_bounces, sc.cycles.glossy_bounces, sc.cycles.transmission_bounces],
        clamp=[sc.cycles.sample_clamp_direct, sc.cycles.sample_clamp_indirect],
        blur=sc.cycles.blur_glossy,
        width=sc.cycles.filter_width,
        source_filter=sc.cycles.pixel_filter_type,
        ao_bounces=(
            sc.cycles.ao_bounces_render
            if sc.render.use_simplify and sc.cycles.use_fast_gi and sc.cycles.fast_gi_method == "REPLACE"
            else 0
        ),
        ao_distance=getattr(getattr(sc.world, "light_settings", None), "distance", 0.0),
    ),
    lights=lights,
    profiles=profiles,
    portals=[],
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
    result["far"] = c.clip_end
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
        result["portals"].append(
            [
                list(m.translation),
                list(m.col[0].xyz * l.size),
                list(m.col[1].xyz * (l.size_y if l.shape in ("RECTANGLE", "ELLIPSE") else l.size)),
            ]
        )
        notes.append([o.name, "environment sampling portal"])
        return
    p = m.translation
    d = -m.col[2].xyz.normalized()
    power, rgb = l.energy, list(l.color)
    root = active(l.node_tree, "OUTPUT_LIGHT")
    nodes = list(descendants(root))
    em = next((n for n in nodes if n.type == "EMISSION"), None)
    reach = 0.0
    falloff_smooth = 0.0
    falloff_power = 0
    smooth = False
    if em:
        rgb = [a * b for a, b in zip(rgb, color(em.inputs[0]), strict=True)]
        v = source(em.inputs[1])
        if not v:
            power *= em.inputs[1].default_value
        elif v.type in ("LIGHT_FALLOFF", "TEX_IES"):
            power *= v.inputs["Strength"].default_value
            if (
                v.type == "LIGHT_FALLOFF"
                and em.inputs[1].links[0].from_socket.name in ("Quadratic", "Linear", "Constant")
                and not v.inputs["Smooth"].is_linked
                and not v.inputs["Strength"].is_linked
            ):
                falloff_power = ("Quadratic", "Linear", "Constant").index(
                    em.inputs[1].links[0].from_socket.name
                )
                falloff_smooth = max(0.0, v.inputs["Smooth"].default_value)
            else:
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
                smooth = mapping.interpolation_type == "SMOOTHERSTEP"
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
    profiles.append(
        dict(
            axis=list(m.col[0].xyz.normalized()),
            reach=reach,
            smooth=smooth,
            falloff_smooth=falloff_smooth,
            falloff_power=falloff_power,
            cast_shadow=bool(l.use_shadow),
            # The shared Spot IR has no radius. Carry it alongside the other
            # production-only inputs for normalized spot lights.
            spot_radius=l.shadow_soft_size if l.type == "SPOT" and getattr(l, "normalize", True) else 0.0,
            hidden_rays=sum(
                1 << bit
                for bit, ray in enumerate(("diffuse", "glossy", "transmission"), 1)
                if not getattr(o, "visible_" + ray)
            ),
        )
    )
    lights.append(dict(id=str(len(lights)) + o.name, kind=k, energy=power, color=rgb))


def emit(f, mat, arr, matrix, hidden=0, overlay_key=None, node_key=None, particle=None):
    if not arr.size:
        return
    if not np.isfinite(arr).all():
        raise ValueError("non-finite geometry")
    n = arr.size // 24
    result["triangles"] += n
    if result["triangles"] > 14_000_000:
        raise RuntimeError("shared machine triangle budget exceeded")
    key = overlay_key or node_key or materials.lookup(mat)
    # An object-coordinate field follows each instance even when its material is shared.
    if "voronoi" in materials.table[key]:
        inv = np.linalg.inv(matrix)[:3].tolist()
        if "world_to_local" in materials.table[key] and materials.table[key]["world_to_local"] != inv:
            variant = f"{key} [transform {len(blocks)}]"
            materials.table[variant] = dict(materials.table[key])
            materials.audit[variant] = dict(materials.audit[key])
            key = variant
        materials.table[key]["world_to_local"] = inv
    if hidden:
        # Instances sharing a shader can have different Cycles visibility.
        variant = f"{key} [hidden rays {hidden}]"
        if variant not in materials.table:
            materials.table[variant] = dict(materials.table[key], hidden_rays=hidden)
            materials.audit[variant] = dict(materials.audit[key], hidden_rays=hidden)
        key = variant
    needs = materials.table[key].get("node_graph", {}).get("needs", ())
    if "ParticleRandom" in needs or "ParticleIndex" in needs:
        index = 0
        if particle is not None and particle.particle_system is not None:
            # Like Cycles, use the first persistent ID for parent particles
            # and the default particle record for unsupported children.
            candidate = particle.persistent_id[0]
            if 0 <= candidate < len(particle.particle_system.particles):
                index = candidate
        if index >= 1 << 24:
            raise ValueError("particle index exceeds exact float range")
        blocks.append([key, n, False, index])
    else:
        blocks.append([key, n, True] if overlay_key else [key, n])
    if (len(blocks) % 16 == 1 or arr.nbytes > 2**20) and shutil.disk_usage(
        out
    ).free < 512 * 1024 * 1024 + arr.nbytes:
        raise RuntimeError("insufficient space for geometry")
    encoded = np.ascontiguousarray(arr, dtype="<f4")
    if result.get("geometry_gzip"):
        f.write(memoryview(encoded).cast("B"))
    else:
        encoded.tofile(f)


def geometry(f, o, m, mesh, shared=None, attributes=None, rand=0.0, particle=None):
    tri = mesh.loop_triangles
    if not len(tri):
        return
    matrix = np.array(m, np.float32)
    rot = matrix[:3, :3]
    if abs(np.linalg.det(rot)) < 1.0e-18:
        notes.append([o.name, "singular transform"])
        return
    # Copy Blender-owned arrays only once for repeated mesh instances.
    # Restrict pointer keys to stable, evaluated MESH data within this graph.
    key = mesh.as_pointer() if shared is not None else None
    record = shared.get(key) if shared is not None else None
    if record is None:
        local = data(mesh.vertices, "co", 3)
        corners = data(mesh.loops, "vertex_index", 1, np.int32).ravel()
        normals = data(mesh.corner_normals, "vector", 3)
        uv = next((a for a in mesh.uv_layers if a.active_render), mesh.uv_layers.active)
        tex = corner_uv(uv, len(corners), data)
        if uv is not None and tex is None:
            notes.append([o.name, "unavailable render UV", uv.name])
        ix = data(tri, "loops", 3, np.int32)
        ids = data(tri, "material_index", 1, np.int32).ravel()
        slots = np.unique(ids)
        record = local, corners, normals, tex, ix, ids, slots
        if shared is not None and len(tri) >= 1024:
            size = sum(a.nbytes for a in record if a is not None)
            if size <= shared["remaining"]:
                shared[key] = record
                shared["remaining"] -= size
    local, corners, normals, tex, ix, ids, slots = record
    pos = local @ rot.T + matrix[:3, 3]
    v = np.empty((len(corners), 8), np.float32)
    v[:, :3] = np.take(pos, corners, axis=0)
    v[:, 3:6] = unit(normals @ np.linalg.inv(rot))
    v[:, 6:] = tex if tex is not None else 0.0
    if np.linalg.det(rot) < 0:
        ix = ix[:, ::-1]
    hidden = sum(
        1 << bit
        for bit, ray in enumerate(("camera", "diffuse", "glossy", "transmission", "shadow"))
        if not getattr(o, "visible_" + ray)
    )
    for slot in slots:
        mat = o.material_slots[int(slot)].material if slot < len(o.material_slots) else None
        selected = ix if len(slots) == 1 else ix[ids == slot]
        corners3 = np.take(v, selected, axis=0)
        plane = gradient_coords(mat, local) if len(tri) <= 16 else None
        if plane is not None:
            materials.planes[mat.name_full] = plane
        key = materials.lookup(mat)
        if os.environ.get("NB_MATERIAL_NODES", "1") != "0":
            try:
                change = displacement.apply(
                    mat, local, selected, corners, normals, matrix, corners3, mesh, data, sc
                )
                if change:
                    report = materials.audit[key]
                    report.setdefault("displacement", []).append(change)
                    issues = report.get("approximations", [])
                    if "displacement omitted" in issues:
                        issues.remove("displacement omitted")
                        if mat.displacement_method == "BOTH":
                            issues.append("geometric displacement applied, extra shader bump omitted")
            except Unsupported as exc:
                reason = "geometry displacement unsupported: " + str(exc)
                materials.audit[key]["approximations"].append(reason)
                raise RuntimeError(f"{key} requires actual geometry: {reason}") from exc
        if "node_graph" in materials.table[key]:
            name = materials.table[key]["node_graph"].get("uv_name")
            if name:
                layer = mesh.uv_layers.get(name)
                values = corner_uv(layer, len(corners), data)
                if values is not None:
                    corners3[:, :, 6:] = values[selected]
                else:
                    corners3[:, :, 6:] = 0
                    materials.audit[key]["approximations"].append("missing named UV " + name)
            key = bind_instance(
                materials, key, o, mat, matrix, local, mesh, selected, corners, rand, out, data
            )
        if plane is not None and "node_graph" not in materials.table[key]:
            lo, hi = plane
            corners3[:, :, 6:] = (local[corners[selected], :2] - lo[:2]) / (hi - lo)[:2]
        variant = None
        if (
            attributes is not None
            and mat
            and mesh.color_attributes
            and "node_graph" not in materials.table[key]
        ):
            overlay = materials.corner_overlay(mat)
            if overlay:
                name, amount, socket, cuts = overlay
                color_layer = mesh.color_attributes.get(name)
                if color_layer and color_layer.domain == "CORNER":
                    rgb = data(color_layer.data, "color", 4)[:, :3]
                    if np.max(np.ptp(rgb, axis=1)) < 1.0e-5:
                        variant = materials.overlay_variant(mat, socket, cuts, rand)
                        # Overlay(x,g)-x = (2g-1) * min(x,1-x), linear in g.
                        shift = (2 * rgb[selected, 0] - 1) * amount
                        shift.astype("<f4", copy=False).tofile(attributes)
                        result["corner_overlay"] = True
        emit(f, mat, corners3, matrix, hidden, variant, key, particle)


def curves(o, m):
    # One opaque curve set with uniform strand topology. Keep every evaluated
    # control point, radius and root coordinate, independent of the camera.
    offsets = strand_offsets(o.data, data)
    if offsets is None:
        return
    count = len(offsets) - 1
    a = o.data.attributes
    steps = int(offsets[1])
    if result["curves"] or steps < 2 or not np.all(np.diff(offsets) == steps):
        raise ValueError("requires one set of equal-length curves")
    if int(offsets[-1]) > 8000000:
        raise ValueError("shared desktop curve point budget exceeded")
    mat = o.active_material
    attr = a.get("surface_uv_coordinate")
    if not (attr and attr.domain == "CURVE" and attr.data_type == "FLOAT2" and mat):
        raise ValueError("missing root UV or hair material")
    roots = data(attr.data, "vector", 2)
    materials.hair_grid.add(mat.name_full)
    material = materials.lookup(mat)
    points = data(a["position"].data, "vector", 3)
    radius = data(a["radius"].data, "value", 1)
    t = np.array(m, np.float32)
    radii = np.linalg.norm(t[:3, :3], axis=0)
    if not np.allclose(radii, radii[0], rtol=0.001):
        raise ValueError("curves require uniform object scale")
    with (out / "curves.bin").open("wb") as f:
        for i in range(0, len(points), 262144):
            pos = points[i : i + 262144] @ t[:3, :3].T + t[:3, 3]
            r0 = radius[i : i + 262144] * radii[0]
            np.column_stack([pos, r0]).astype("<f4", copy=False).tofile(f)
        roots.astype("<f4", copy=False).tofile(f)
    shape = sc.cycles_curves.shape
    result.update(curves=count, points_per_strand=steps, curve_material=material, curve_shape=shape)
    notes.append([o.name, len(points), f"{shape.lower()} linear curves", count * (steps - 1)])


def particle_ribbons(f, inst):
    # Native curve sets require an opaque scene. Legacy particle paths may
    # coexist with glass. Tessellate camera-facing ribbons on each frame.
    from legacy_ribbons import paths

    o = inst.object
    matrix = np.array(inst.matrix_world, np.float32)
    hidden = sum(
        1 << bit
        for bit, ray in enumerate(("camera", "diffuse", "glossy", "transmission", "shadow"))
        if not getattr(o, "visible_" + ray)
    )
    for mat, tris in paths(o, result["camera"]["position"], 14_000_000 - result["triangles"]):
        if not tris.size:
            continue
        key = materials.lookup(mat)
        graph = materials.table[key].get("node_graph")
        if graph:
            if graph.get("attribute") or graph.get("original_coordinates") or "MikkTSpace" in graph["needs"]:
                raise ValueError("legacy ribbon requires mesh corner data")
            inv = np.linalg.inv(matrix)
            local = tris[:, :, :3].reshape(-1, 3) @ inv[:3, :3].T + inv[:3, 3]
            key = bind_instance(
                materials, key, o, mat, matrix, local, o.data, None, None,
                (inst.random_id & 0xFFFFFFFF) / 4294967295.0, out, data
            )
        emit(f, mat, tris, matrix, hidden, node_key=key)
        notes.append([o.name, key, "legacy PATH camera ribbons", len(tris)])


class Capture(bpy.types.RenderEngine):
    bl_idname = "NB_PRODUCTION"
    bl_label = "NeoBlender production"

    def render(self, dg):
        try:
            self_clock = time.perf_counter()
            assert dg.mode == "RENDER"
            # A snapshot has one geometry stream. Opening it twice would
            # truncate the first layer but retain both sets of block counts.
            if dg.view_layer.name != enabled[0]:
                return
            if "view_layer" in result:
                raise RuntimeError("multiple render callbacks for a single-layer snapshot")
            result["view_layer"] = dg.view_layer.name
            camera(dg.scene_eval.camera)
            shared = {"remaining": 128 << 20}
            path = out / "geometry.bin"
            compressed = os.environ.get("NB_COMPRESS_GEOMETRY") == "1"
            if compressed:
                result["geometry_gzip"] = True
            stream = gzip.open(path, "wb", compresslevel=1) if compressed else path.open("wb")
            with stream as f, (out / "overlay.bin").open("wb") as attributes:
                for i in dg.object_instances:
                    if not i.show_self:
                        continue
                    o, m = i.object, i.matrix_world
                    if o.type == "LIGHT":
                        lamp(o, m)
                    elif o.type == "CURVES":
                        curves(o, m)
                    elif o.type in ("MESH", "CURVE", "SURFACE", "FONT", "META"):
                        if o.type == "MESH":
                            geometry(
                                f,
                                o,
                                m,
                                o.data,
                                shared,
                                attributes,
                                (i.random_id & 0xFFFFFFFF) / 4294967295.0,
                                i,
                            )
                        else:
                            try:
                                mesh = o.to_mesh()
                                if mesh:
                                    geometry(f, o, m, mesh)
                            finally:
                                o.to_mesh_clear()
                    elif o.type in ("VOLUME", "POINTCLOUD"):
                        notes.append([o.name, "unsupported " + o.type])
                # Hidden emitters still contribute their evaluated hair.
                if sc.cycles_curves.shape == "RIBBONS":
                    for inst in dg.object_instances:
                        if inst.show_particles and not inst.is_instance and inst.object.particle_systems:
                            particle_ribbons(f, inst)
            print("MESH_EXPORT_SECONDS", time.perf_counter() - self_clock)
            self.end_result(self.begin_result(0, 0, 1, 1))
        except Exception:
            result["error"] = traceback.format_exc()


def sky_panels(info):
    """Exact rectangular sky emitters with transparent fronts and a dark world."""
    if not info:
        return
    panels, visibility = [], []
    for obj, _slots, whole in info["faces"]:
        if (
            not whole
            or obj.modifiers
            or not (obj.visible_diffuse and obj.visible_glossy and obj.visible_transmission)
        ):
            return
        for face in obj.data.polygons:
            mat = obj.material_slots[face.material_index].material
            mix = active(mat.node_tree, "OUTPUT_MATERIAL") if mat else None
            if (
                not mix
                or mix.type != "MIX_SHADER"
                or len(face.vertices) != 4
                or portal.emission_of(mat) != info["emission"]
                or source(mix.inputs[2]) != info["emission"]
                or not mix.inputs[0].is_linked
                or mix.inputs[0].links[0].from_socket.name != "Backfacing"
                or source(mix.inputs[0]).type != "NEW_GEOMETRY"
                or not source(mix.inputs[1])
                or source(mix.inputs[1]).type != "BSDF_TRANSPARENT"
                or source(mix.inputs[1]).inputs[0].is_linked
                or info["emission"].inputs["Strength"].is_linked
                or color(source(mix.inputs[1]).inputs[0]) != [1.0, 1.0, 1.0]
            ):
                return
            a, b, c, d = [obj.matrix_world @ obj.data.vertices[i].co for i in face.vertices]
            u, v = b - a, d - a
            normal = (obj.matrix_world.inverted().transposed().to_3x3() @ face.normal).normalized()
            if (
                (c - b - v).length > 1.0e-4
                or min(u.length, v.length) < 1.0e-5
                or abs(u.normalized().dot(v.normalized())) > 1.0e-5
                or abs(normal.dot(info["normal"])) < 0.99999
            ):
                return
            if u.cross(v).dot(normal) < 0:
                u = -u
            panels.append([list((a + c) * 0.5), list(u), list(v)])
            visibility.append(1 | int(obj.visible_camera) << 1 | int(obj.visible_shadow) << 2)
    if 0 < len(panels) <= 16:
        return panels, visibility


meshes = [o for o in sc.objects if o.type == "MESH"]
# With lazy file loading, matrix_world may still be identity. Resolve the
# sky-card plane before using it to mirror a world or capture its extents.
# Avoid evaluating a second, viewport-only graph for scenes without cards.
if any(portal.emission_of(m) is not None for m in bpy.data.materials):
    bpy.context.view_layer.update()
sky_cards = portal.find(meshes)
# Background operators may update the active viewport graph before
# executing. Keep it empty while rendering the actual scene by name.
if sc.render.use_simplify and sc.cycles.texture_limit_render != "OFF":
    bpy.context.window.scene = bpy.data.scenes.new("NB staging")
cards = sky_panels(sky_cards)
change = portal.apply(sc, sky_cards, meshes)
if change:
    notes.append(change)
result["environment"] = world(sc.world, notes)
if result["environment"].get("camera_panorama_omitted"):
    notes.append("two directional world maps, using the lighting map for the backdrop")
if change and cards:
    result["portals"], result["sky_visibility"] = cards
    notes[-1] = "backface sky emission on finite quads, reflected sky stored as directional radiance"
elif change:
    for obj, _slots, whole in sky_cards["faces"]:
        if not whole:
            continue
        if not obj.visible_camera:
            result["environment"]["camera_color"] = [0.0] * 3
        corners = np.array([tuple(obj.matrix_world @ Vector(v)) for v in obj.bound_box])
        edges = sorted((corners[k] - corners[0] for k in (1, 3, 4)), key=np.linalg.norm)
        if np.linalg.norm(edges[1]) > 1.0e-5:
            result["portals"].append([corners.mean(0).tolist(), edges[1].tolist(), edges[2].tolist()])
bpy.utils.register_class(Capture)
r.engine = Capture.bl_idname
before_geometry = time.perf_counter()
enabled = [layer.name for layer in sc.view_layers if layer.use]
if not enabled:
    raise RuntimeError("no enabled view layer")
if len(enabled) > 1:
    notes.append(["single view layer", enabled[0], "omitted", enabled[1:]])
# Blender may still invoke a custom engine for other enabled layers
# despite the operator's layer argument. Restore input state for replay.
try:
    for name in enabled[1:]:
        sc.view_layers[name].use = False
    bpy.ops.render.render(scene=sc.name, layer=enabled[0])
finally:
    for name in enabled[1:]:
        sc.view_layers[name].use = True
(out / "partial-audit.json").write_text(json.dumps(materials.audit, indent=2))
if "error" in result or not result["triangles"]:
    raise RuntimeError(result.get("error", "empty capture"))
before_tiles = time.perf_counter()
atlas_side = materials.bake(source_scene=sc)
after_tiles = time.perf_counter()
(out / "dependencies.json").write_text(json.dumps(dependencies))
result["tiles"] = len(materials.tiles)
result["node_images"] = len(materials.node_images)
result["node_attributes"] = materials.attr_count
# Instance variants can repeat large color lookup tables thousands of times.
# Keep the same JSON schema and numeric precision. In compressed captures
# the whitespace alone can otherwise exceed the geometry stream.
if result.get("geometry_gzip"):
    snapshot = json.dumps(result, separators=(",", ":"))
else:
    snapshot = json.dumps(result, indent=2)
(out / "scene.json").write_text(snapshot)
del snapshot
(out / "audit.json").write_text(json.dumps(materials.audit, indent=2))
print(
    "RESULT "
    + json.dumps(
        dict(
            atlas_side=atlas_side,
            startup_ms=load_ms,
            world_ms=1000 * (before_geometry - start),
            geometry_ms=1000 * (before_tiles - before_geometry),
            material_ms=1000 * (after_tiles - before_tiles),
            triangles=result["triangles"],
            curves=result["curves"],
            lights=len(lights),
            materials=len(materials.table),
            tiles=result["tiles"],
            seconds=time.perf_counter() - start,
            launch_ns=int(os.environ["NB_BENCH_LAUNCH_NS"]),
        )
    )
)
