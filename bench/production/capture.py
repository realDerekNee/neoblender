"""Extract the evaluated RENDER depsgraph in Blender, without executing embedded Python."""

import gzip
from contextlib import contextmanager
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
from node_graph import bind_instance, Unsupported
import displacement
from config import job, layer, out, r, sc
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
phases = {}
mesh_payload = buffers = None
if job.get("stream") and os.environ.get("NB_COMPRESS_GEOMETRY") == "1":
    from frame_stream import CaptureBuffers
    buffers = CaptureBuffers(out, direct=job.get("direct_mesh", False) and job.get("bulk_mesh", False))
phase_start = start


def stage(name):
    global phase_start
    now = time.perf_counter()
    phases[name] = now - phase_start
    phase_start = now


materials = Materials()
materials.pages = globals().get("frame_pages")
materials.layer_inputs = layer is not None
height_queue = []
surface_queue = []
emission_queue = []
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


layer_capture = None
siblings = {}
if layer is not None:
    from layer_capture import LayerCapture, motion

    transforms = motion(sc, layer) if job.get("motion", layer.use_pass_vector) else None
    layer_capture = LayerCapture(sc, layer, result, transforms)
    if job.get("siblings"):
        import layer_batch
        siblings = layer_batch.variants(sc, layer, job, lights)
        layer_capture.siblings = tuple(siblings.values())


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
    smooth = False
    if em:
        tint = None
        if layer_capture:
            from emissive_fields import static_color

            tint = static_color(em.inputs[0])
            if tint is None and source(em.inputs[0]).type != "BLACKBODY":
                notes.append([o.name, "dynamic emitter tint unsupported"])
        rgb = [a * b for a, b in zip(rgb, tint if tint is not None else color(em.inputs[0]), strict=True)]
        v = source(em.inputs[1])
        if not v:
            power *= em.inputs[1].default_value
        elif v.type in ("LIGHT_FALLOFF", "TEX_IES"):
            power *= v.inputs["Strength"].default_value
            if (
                v.type == "LIGHT_FALLOFF"
                and em.inputs[1].links[0].from_socket.name == "Quadratic"
                and not v.inputs["Smooth"].is_linked
                and not v.inputs["Strength"].is_linked
            ):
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
        if not layer_capture and l.shape in ("DISK", "ELLIPSE"):
            sx *= math.sqrt(math.pi / 4)
            sy *= math.sqrt(math.pi / 4)
            notes.append([o.name, "disk as equal-area rectangle"])
        k.update(position=list(p), target=list(p + d), size=[sx, sy])
    if layer_capture:
        layer_capture.light(o)
    profile = dict(axis=list(m.col[0].xyz.normalized()), reach=reach, smooth=smooth, falloff_smooth=falloff_smooth)
    if layer_capture and l.type == "AREA":
        profile.update(ellipse=l.shape in ("DISK", "ELLIPSE"), spread=l.spread)
    profiles.append(profile)
    lights.append(dict(id=str(len(lights)) + o.name, kind=k, energy=power, color=rgb))


def emit(f, mat, arr, matrix, pane=False, overlay_key=None, node_key=None, *, deferred=0):
    n = deferred
    if not deferred:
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
    if pane:
        variant = key + " [camera + glossy]"
        if variant not in materials.table:
            materials.table[variant] = dict(materials.table[key], camera_glossy=True)
            materials.audit[variant] = dict(materials.audit[key])
        key = variant
    blocks.append([key, n, True] if overlay_key else [key, n])
    if deferred:
        return
    # Compressed resident batches write into a bounded memory stream.
    # There is no pending raw triangle array write to reserve on disk.
    if not buffers and (len(blocks) % 16 == 1 or arr.nbytes > 2**20) and shutil.disk_usage(
        out
    ).free < 512 * 1024 * 1024 + arr.nbytes:
        raise RuntimeError("insufficient space for geometry")
    encoded = np.ascontiguousarray(arr, dtype="<f4")
    if buffers or result.get("geometry_gzip"):
        f.write(memoryview(encoded).cast("B"))
    else:
        encoded.tofile(f)


@contextmanager
def layer_mesh_stream(encoded, shared):
    # Keep first-frame's batch alive only within the RENDER graph. Its
    # output ranges can be interleaved with explicit displaced triangles.
    if not (buffers and job.get("bulk_mesh")):
        yield encoded
        return
    import mmap
    sys.path.insert(0, str(here.parent / "first_frame"))
    from bulk_mesh import Batch

    profile = result["bulk_profile"] = dict(triangulate_ms=0., write_ms=0.)
    borrow = bpy.app.version[:2] == (5, 3) and sys.byteorder == "little"
    if buffers.direct:
        packed = buffers.direct.data
        with Batch(packed, profile, borrow) as batch:
            shared["batch"] = batch
            yield packed
        shared.pop("batch")
        buffers.direct.seal()
        return
    with mmap.mmap(-1, 6_000_000 * 96) as packed:
        with Batch(packed, profile, borrow) as batch:
            shared["batch"] = batch
            yield packed
        shared.pop("batch")
        with memoryview(packed)[:packed.tell()] as data:
            encoded.write(data)


def corner_color(attributes, mat, mesh, corners, selected, rand, cache=None):
    variant = None
    if attributes is not None and mat and mesh.color_attributes:
        overlay = materials.corner_overlay(mat)
        if overlay:
            name, amount, socket, cuts, *tail = overlay
            gamma = tail[0] if tail else 1.
            color_layer = mesh.color_attributes.get(name)
            if color_layer and color_layer.domain in ("POINT", "CORNER"):
                key = mesh.as_pointer(), name
                if cache is not None and key in cache:
                    gray = cache[key]
                else:
                    rgb = data(color_layer.data, "color", 4)[:, :3]
                    if color_layer.domain == "POINT":
                        rgb = rgb[corners]
                    gray = rgb[:, 0].copy() if np.max(np.ptp(rgb, axis=1)) < 1.0e-5 else None
                    if cache is not None:
                        cache[key] = gray
                if gray is not None:
                    variant = materials.overlay_variant(mat, socket, cuts, rand)
                    # Overlay(x,g)-x = (2g-1) * min(x,1-x), linear in g.
                    g = gray[selected]
                    if gamma != 1.0:
                        # Interpolate gamma-corrected corner values. Exact
                        # for constant colors, approximate on gradients.
                        g = np.power(np.maximum(g, 0), gamma)
                        materials.audit[variant]["corner_gamma"] = gamma
                    shift = (2 * g - 1) * amount
                    shift.astype("<f4", copy=False).tofile(attributes)
                    result["corner_overlay"] = True
    return variant


def geometry(f, o, m, mesh, shared=None, attributes=None, rand=0.0):
    tri = mesh.loop_triangles
    if not len(tri):
        return
    matrix = np.array(m, np.float32)
    rot = matrix[:3, :3]
    if abs(np.linalg.det(rot)) < 1.0e-18:
        notes.append([o.name, "singular transform"])
        return
    batch = shared.get("batch") if shared is not None else None
    if batch:
        indexed = batch.get(mesh)
        if indexed is None:
            return
        local, corners, normals, tex, parts = indexed
    else:
        # Copy Blender-owned arrays only once for repeated mesh instances.
        # Restrict pointer keys to stable, evaluated MESH data within this graph.
        key = mesh.as_pointer() if shared is not None else None
        record = shared.get(key) if shared is not None else None
        if record is None:
            local = data(mesh.vertices, "co", 3)
            corners = data(mesh.loops, "vertex_index", 1, np.int32).ravel()
            normals = data(mesh.corner_normals, "vector", 3)
            uv = next((a for a in mesh.uv_layers if a.active_render), mesh.uv_layers.active)
            tex = data(uv.data, "uv", 2) if uv else None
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
        parts = [(int(slot), ix if len(slots) == 1 else ix[ids == slot]) for slot in slots]
    inv = np.linalg.inv(rot)
    reverse = np.linalg.det(rot) < 0
    v = None
    for slot, loops in parts:
        mat = o.material_slots[int(slot)].material if slot < len(o.material_slots) else None
        if layer_capture:
            mat = layer_capture.layer.material_override or mat
            layer_capture.block(o, mat, matrix)
        selected = loops[:, ::-1] if reverse else loops
        if layer_capture and layer_capture.transforms:
            layer_capture.deformation(o, local, corners, selected, out)
        deferred = batch is not None and getattr(mat, "displacement_method", "BUMP") == "BUMP"
        custom_uv = None
        if not deferred:
            if v is None:
                pos = local @ rot.T + matrix[:3, 3]
                v = np.empty((len(corners), 8), np.float32)
                v[:, :3] = np.take(pos, corners, axis=0)
                v[:, 3:6] = unit(normals @ inv)
                v[:, 6:] = tex if tex is not None else 0.0
            corners3 = np.take(v, selected, axis=0)
        plane = gradient_coords(mat, local) if len(tri) <= 16 else None
        if plane is not None:
            materials.planes[mat.name_full] = plane
        key = materials.lookup(mat)
        if (
            layer_capture
            and mat
            and materials.audit[key].get("path") == "fallback"
            and materials.table[key].get("alpha") == 0
            and not materials.audit[key].get("side_checked")
        ):
            import layer_cutouts

            materials.audit[key]["side_checked"] = True
            layer_cutouts.recover(materials, key, mat, active(mat.node_tree, "OUTPUT_MATERIAL"), out)
        if not deferred and os.environ.get("NB_MATERIAL_NODES", "1") != "0":
            try:
                change = displacement.apply(
                    mat, local, selected, corners, normals, matrix, corners3, mesh, data
                )
                if change:
                    materials.audit[key].setdefault("displacement", []).append(change)
            except Unsupported as exc:
                if layer_capture:
                    # Geometry fields run on detached render corners after the
                    # engine callback releases Blender's dependency graph.
                    import height_fields

                    sample = height_fields.snapshot(
                        o, mat, mesh, local, normals, corners, selected, matrix, data
                    )
                    record = {"source": "geometry field", "trigger": str(exc)}
                    materials.audit[key].setdefault("displacement", []).append(record)
                    height_queue.append((f.tell(), mat.original, sample, record))
                else:
                    reason = "geometry displacement unsupported: " + str(exc)
                    materials.audit[key]["approximations"].append(reason)
                    raise RuntimeError(f"{key} requires actual geometry: {reason}") from exc
        if (layer_capture and mat and mat.node_tree and materials.audit[key].get("path") == "fallback"
                and materials.table[key].get("alpha", 1.0) == 1.0
                and ("GROUP" in materials.audit[key].get("nodes", ())
                     or {"UVMAP", "BSDF_PRINCIPLED"} <= set(materials.audit[key].get("nodes", ())))):
            import layer_fields

            key = layer_fields.queue(
                surface_queue, materials, key, o, mat, mesh, local, normals, corners, selected, matrix, data
            )
        if "node_graph" in materials.table[key]:
            name = materials.table[key]["node_graph"].get("uv_name")
            if name:
                layer = mesh.uv_layers.get(name)
                if layer:
                    custom_uv = data(layer.data, "uv", 2)
                else:
                    custom_uv = np.zeros((len(corners), 2), np.float32)
                    materials.audit[key]["approximations"].append("missing named UV " + name)
            key = bind_instance(
                materials, key, o, mat, matrix, local, mesh, selected, corners, rand, out, data
            )
        if plane is not None and "node_graph" not in materials.table[key]:
            lo, hi = plane
            custom_uv = (local[corners, :2] - lo[:2]) / (hi - lo)[:2]
        if custom_uv is not None:
            custom_uv = np.ascontiguousarray(custom_uv, np.float32)
            if not deferred:
                corners3[:, :, 6:] = custom_uv[selected]
        pane = (
            not o.visible_shadow
            and not o.visible_diffuse
            and not o.visible_transmission
            and o.visible_camera
            and (o.visible_glossy or layer_capture is not None)
        )
        variant = None
        if "node_graph" not in materials.table[key]:
            variant = corner_color(attributes, mat, mesh, corners, selected, rand, batch.gray if batch else None)
        if deferred:
            emit(f, mat, None, matrix, pane, variant, key, deferred=len(loops))
            batch.submit(indexed, loops, matrix, inv, reverse, custom_uv)
        else:
            emit(f, mat, corners3, matrix, pane, variant, key)


def curves(o, m):
    # One opaque curve set with uniform strand topology. Keep every evaluated
    # control point, radius and root coordinate, independent of the camera.
    a = o.data.attributes
    offsets = data(o.data.curve_offset_data, "value", 1, np.int32).ravel()
    count = len(offsets) - 1
    if count == 0:
        return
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


class Capture(bpy.types.RenderEngine):
    bl_idname = "NB_PRODUCTION"
    bl_label = "NeoBlender production"

    def render(self, dg):
        try:
            stage("depsgraph")
            self_clock = time.perf_counter()
            assert dg.mode == "RENDER"
            if layer_capture and dg.view_layer.name != layer_capture.layer.name:
                raise RuntimeError(f"unexpected evaluated layer {dg.view_layer.name}")
            camera(dg.scene_eval.camera)
            shared = {"remaining": 128 << 20}
            path = out / "geometry.bin"
            compressed = os.environ.get("NB_COMPRESS_GEOMETRY") == "1"
            from contextlib import nullcontext
            if buffers and buffers.direct:
                stream = nullcontext()
            elif compressed and job.get("stream"):
                result["geometry_gzip"] = True
                from frame_stream import GeometryWriter
                stream = GeometryWriter(buffers.mesh)
            else:
                if compressed:
                    result["geometry_gzip"] = True
                stream = gzip.open(path, "wb", compresslevel=1) if compressed else path.open("wb")

            use_instances = layer_capture and job.get("instances", True)
            if layer_capture:
                from layer_strands import Strands

                strands = Strands()
            with (
                stream as encoded,
                layer_mesh_stream(encoded, shared) as f,
                (out / "overlay.bin").open("wb") as attributes,
                (nullcontext(buffers.placements) if buffers and use_instances else
                 (out / "instances.bin").open("wb") if use_instances else nullcontext()) as placements,
            ):
                if use_instances:
                    from layer_capture import Instances

                    pooled = Instances(result, placements, job.get("exact_instance_info", False))
                for i in dg.object_instances:
                    # An emitter can hide its own mesh but still render PATH hair.
                    if layer_capture and i.show_particles and not i.is_instance and i.object.particle_systems:
                        strands.capture(i.object, out, result, materials, sc.cycles_curves.shape)
                    if not i.show_self:
                        continue
                    o, m = i.object, i.matrix_world
                    if layer_capture:
                        layer_capture.instancer(i.parent if i.is_instance else None)
                    if o.type == "LIGHT":
                        lamp(o, m)
                    elif o.type == "CURVES":
                        curves(o, m)
                    elif o.type in ("MESH", "CURVE", "SURFACE", "FONT", "META"):
                        if layer_capture and not i.is_instance and o.type == "MESH" and len(o.data.vertices) == 8:
                            import emissive_fields

                            if emissive_fields.capture(o, m, layer_capture.layer, emission_queue):
                                continue
                        if not o.visible_shadow and (not o.visible_camera or not o.visible_diffuse):
                            if (
                                not o.visible_diffuse
                                and not o.visible_transmission
                                and o.visible_camera
                                and (o.visible_glossy or layer_capture is not None)
                            ):
                                if layer_capture and not o.visible_glossy and all(
                                    o.original.indirect_only_get(view_layer=cap.layer)
                                    for cap in (layer_capture, *siblings.values())
                                ):
                                    continue
                                notes.append([o.name, "camera + glossy pane" if o.visible_glossy else "camera only"])
                            else:
                                notes.append([o.name, "ray-selective pane omitted"])
                                continue
                        reusable = use_instances and i.is_instance and o.type in ("MESH", "CURVE")
                        if reusable and pooled.repeated(o, m, layer_capture.instance_key, i):
                            continue
                        if o.type == "MESH":
                            geometry(
                                f, o, m, o.data, shared, attributes, (i.random_id & 0xFFFFFFFF) / 4294967295.0
                            )
                        else:
                            try:
                                mesh = o.to_mesh()
                                if mesh:
                                    geometry(f, o, m, mesh)
                            finally:
                                o.to_mesh_clear()
                        if reusable:
                            pooled.finish_base(o, layer_capture.instance_key)
                    elif o.type in ("VOLUME", "POINTCLOUD"):
                        notes.append([o.name, "unsupported " + o.type])
                if use_instances:
                    pooled.finish()
                if layer_capture:
                    strands.finish(out)
            stage("mesh_and_instances")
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
if (buffers and buffers.direct) or (sc.render.use_simplify and sc.cycles.texture_limit_render != "OFF"):
    # Surface and displacement fields switch the active scene repeatedly.
    # Never reactivate the full viewport graph between these helper scenes.
    bpy.context.window.scene = bpy.data.scenes.new("NB staging")
cards = sky_panels(sky_cards)
change = portal.apply(sc, sky_cards, meshes)
charts = globals().get("frame_charts")
if charts is not None:
    charts.start(bpy, sc, sky_cards, out, job["height"])
if change:
    notes.append(change)
world_cache = globals().get("frame_world")
if world_cache and sc.world and sc.world.as_pointer() in world_cache:
    import layer_batch
    result["environment"] = layer_batch.link_world(world_cache[sc.world.as_pointer()], out)
else:
    result["environment"] = world(sc.world)
    if world_cache is not None and sc.world:
        world_cache[sc.world.as_pointer()] = (out, result["environment"])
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
stage("world_and_setup")
bpy.ops.render.render(scene=sc.name)
stage("render_cleanup")
(out / "partial-audit.json").write_text(json.dumps(materials.audit, indent=2))
if "error" in result or not result["triangles"]:
    raise RuntimeError(result.get("error", "empty capture"))
if layer_capture:
    layer_capture.finish()
    # first-frame 7a7eb7b: flush final UV pages as soon as the material
    # order is fixed. Shader-field evaluation cannot allocate UV tiles.
    if charts is not None:
        try:
            charts.submit(materials)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            charts.close()
            notes.append(["UV pages", "serial retry: " + str(exc)])
            charts = None
    stage("layer_and_uv_submit")
    if surface_queue:
        import layer_fields

        result["surface_profile"] = layer_fields.finish(out, materials, surface_queue)
        surface_queue.clear()
    stage("surface_fields")
    if emission_queue:
        import emissive_fields

        emissive_fields.finish(emission_queue, result, out)
    stage("emission_fields")
    if height_queue:
        import height_fields

        if buffers and buffers.direct:
            height_fields.patch(out, False, height_queue, inplace=buffers.direct)
        else:
            patched = buffers.displaced() if buffers else None
            height_fields.patch(out, result.get("geometry_gzip"), height_queue,
                                buffers.source() if buffers else None, patched)
            if buffers:
                buffers.mesh.close()
                buffers.mesh = patched
        result["displacement_fields"] = len(height_queue)
        height_queue.clear()
stage("displacement")
before_tiles = time.perf_counter()
ready = False
if charts is not None:
    try:
        ready = charts.finish(materials, result)
    except (OSError, RuntimeError, ValueError) as exc:
        charts.close()
        notes.append(["UV pages", "serial retry: " + str(exc)])
atlas_side = 4 if ready else materials.bake(source_scene=sc)
after_tiles = time.perf_counter()
stage("texture_atlas")
(out / "dependencies.json").write_text(json.dumps(dependencies))
result["tiles"] = len(materials.tiles)
result["node_images"] = len(materials.node_images)
result["node_attributes"] = materials.attr_count
if siblings:
    layer_batch.finish_variants(siblings, layer_capture, result, emission_queue)
    stage("view_edits")
if buffers:
    # Catcher baselines read a scene more than once. Keep a regular file there.
    specs = [result] + [s.result for s in siblings.values()]
    once = job.get("pipe_geometry") and not any(
        b["flags"] & 4 for spec in specs for b in spec.get("layer_blocks", [])
    )
    mesh_payload = buffers.publish(False, layer_capture and job.get("instances", True), once)
    stage("publish_geometry")
(out / "scene.json").write_text(json.dumps(result, indent=2))
(out / "audit.json").write_text(json.dumps(materials.audit, indent=2))
print(
    "RESULT "
    + json.dumps(
        dict(
            atlas_side=atlas_side,
            startup_ms=load_ms,
            phase_seconds=phases,
            texture_pages=(dict(hits=materials.pages.hits, misses=materials.pages.misses,
                                bytes_saved=materials.pages.saved) if materials.pages else None),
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
