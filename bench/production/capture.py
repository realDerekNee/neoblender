"""Extract the evaluated RENDER depsgraph in Blender, without executing embedded Python."""

import contextlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import bpy

script_ns = time.time_ns()

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parents[1] / "interop/web")]
from config import job, out, r, sc

# Issue the specialization hint before importing NumPy and the exporter.
# This never picks the shader used at dispatch.
if job.get("stream_charts"):
    sys.path.insert(0, str(here.parent / "first_frame"))
    from chart_stream import Pages, evaluated_objects, has_glass, source_objects
    if job.get("source_colors"):
        from source_colors import publish_colors
        job["source_images"] = publish_colors(bpy.data.materials, out)
    glass = has_glass(bpy.data.materials)
    secondary = any(o.type == "MESH" and not o.visible_shadow and o.visible_camera
                    for o in bpy.data.objects)
    print("PREWARM " + ("alpha-" if secondary else "") + ("glass" if glass else "solid"), flush=True)

import numpy as np
from mathutils import Vector
import portal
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
if job.get("loaded_scene"):
    # Appended brushes can retain a reference to the input itself.
    dependencies = [p for p in dependencies if p not in job["factory_brushes"]
                    and str(Path(p).resolve()) != job["scene_source"]]
if (job.get("shared_input") or job.get("parallel_open")) and dependencies:
    raise ValueError("a relocated .blend must be self-contained")
load_ms = (time.time_ns() - int(os.environ["NB_BENCH_LAUNCH_NS"])) / 1.0e6
materials = Materials()
profile = dict(triangulate_ms=0., translate_ms=0., write_ms=0.)
if "NB_FILE_OPEN_NS" in os.environ:
    launched = int(os.environ["NB_BENCH_LAUNCH_NS"])
    opening = int(os.environ["NB_FILE_OPEN_NS"])
    profile.update(blender_start_ms=(opening-launched)/1e6, open_file_ms=(script_ns-opening)/1e6,
                   import_ms=load_ms-(script_ns-launched)/1e6)
owners = []
pages = None
if job.get("stream_charts"):
    if job.get("edits") or (sc.render.use_simplify and sc.cycles.texture_limit_render != "OFF"):
        raise ValueError("streaming requires unedited CPU chart inputs")
    pages = Pages(materials)
    profile["plan_ms"] = 0.


def measured(stage, call, *args):
    t = time.perf_counter()
    value = call(*args)
    profile[stage] += (time.perf_counter() - t) * 1000
    return value


blocks, lights, profiles, notes = [], [], [], []
result = dict(
    width=r.resolution_x,
    height=r.resolution_y,
    frame=sc.frame_current,
    exposure=sc.view_settings.exposure,
    film_exposure=sc.cycles.film_exposure,
    cycles={k: getattr(sc.cycles, k) for k in (
        "max_bounces", "diffuse_bounces", "glossy_bounces", "transmission_bounces",
        "transparent_max_bounces", "volume_bounces", "sample_clamp_direct",
        "sample_clamp_indirect", "blur_glossy", "caustics_reflective", "caustics_refractive", "use_light_tree",
    )},
    bounces=sc.cycles.max_bounces,
    limits=dict(
        bounces=[sc.cycles.diffuse_bounces, sc.cycles.glossy_bounces, sc.cycles.transmission_bounces],
        transparent_bounces=sc.cycles.transparent_max_bounces,
        volume_bounces=sc.cycles.volume_bounces,
        caustics=[sc.cycles.caustics_reflective, sc.cycles.caustics_refractive],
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
        rgb = [a * b for a, b in zip(rgb, color(em.inputs[0]), strict=True)]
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
            cast_shadow=l.use_shadow,
            mis=l.cycles.use_multiple_importance_sampling,
        )
    )
    lights.append(dict(id=str(len(lights)) + o.name, kind=k, energy=power, color=rgb))


def emit(f, mat, arr, matrix, pane=False, overlay_key=None, *, deferred=0, cast_shadow=True):
    n = deferred
    if not n:
        if not arr.size:
            return
        if not np.isfinite(arr).all():
            raise ValueError("non-finite geometry")
        n = arr.size // 24
    result["triangles"] += n
    if result["triangles"] > 6000000:
        raise RuntimeError("shared machine triangle budget exceeded")
    key = overlay_key or measured("translate_ms", materials.lookup, mat)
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
    if not cast_shadow and not pane:
        # The same linked material may also be used by shadow-casting objects.
        variant = key + " [shadow off]"
        if variant not in materials.table:
            materials.table[variant] = dict(materials.table[key], no_shadow=True, shadow_source=key)
            materials.audit[variant] = dict(materials.audit[key])
        key = variant
    blocks.append([key, n, True] if overlay_key else [key, n])
    if pages is not None:
        pages.flush()
    if not deferred:
        measured("write_ms", arr.astype("<f4", copy=False).tofile, f)


def corner_color(attributes, mat, mesh, corners, selected, rand, cache=None):
    variant = None
    if attributes is not None and mat and mesh.color_attributes:
        overlay = measured("translate_ms", materials.corner_overlay, mat)
        if overlay:
            name, amount, socket, cuts, gamma = overlay
            color_layer = mesh.color_attributes.get(name)
            if color_layer and color_layer.domain in ("POINT", "CORNER"):
                key = mesh.as_pointer(), name
                if cache is not None and key in cache:
                    gray = cache[key]
                else:
                    layer = color_layer.data
                    rgb = (layer if isinstance(layer, np.ndarray) else data(layer, "color", 4))[:, :3]
                    if color_layer.domain == "POINT":
                        rgb = rgb[corners]
                    hi = np.maximum(np.maximum(rgb[:, 0], rgb[:, 1]), rgb[:, 2])
                    lo = np.minimum(np.minimum(rgb[:, 0], rgb[:, 1]), rgb[:, 2])
                    gray = rgb[:, 0].copy() if np.max(hi-lo) < 1.0e-5 else None
                    if cache is not None:
                        cache[key] = gray
                if gray is not None:
                    variant = measured("translate_ms", materials.overlay_variant, mat, socket, cuts, rand)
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


def indexed_geometry(f, o, matrix, mesh, batch, attributes, rand):
    record = mesh.record if getattr(mesh, "record", None) is not None else batch.get(mesh)
    if record is None:
        return
    xyz, corners, _, _, parts = record
    timed = getattr(batch, "native", None)
    if timed:
        t = time.perf_counter()
    matrix = np.array(matrix, np.float32)
    if timed:
        det, inv = batch.transform(matrix)
        profile["transform_ms"] += 1000*(time.perf_counter()-t)
    else:
        rot = matrix[:3, :3]
        det = np.linalg.det(rot)
    if abs(det) < 1.e-18:
        notes.append([o.name, "singular transform"])
        return
    if not timed:
        inv = np.linalg.inv(rot)
    pane = (not o.visible_shadow and not o.visible_diffuse and not o.visible_transmission
            and o.visible_camera and o.visible_glossy)
    for slot, loops in parts:
        if timed:
            t = time.perf_counter()
        mat = o.material_slots[slot].material if slot < len(o.material_slots) else None
        plane = gradient_coords(mat, xyz) if len(mesh.loop_triangles) <= 16 else None
        tex = None
        if plane is not None:
            materials.planes[mat.name_full] = plane
            lo, hi = plane
            tex = (xyz[corners, :2] - lo[:2]) / (hi - lo)[:2]
        ordered = loops[:, ::-1] if det < 0 else loops
        variant = corner_color(attributes, mat, mesh, corners, ordered, rand, batch.gray)
        emit(f, mat, None, matrix, pane, variant, deferred=len(loops), cast_shadow=o.visible_shadow)
        if timed:
            profile["draw_material_ms"] += 1000*(time.perf_counter()-t)
            t = time.perf_counter()
        batch.submit(record, loops, matrix, inv, det < 0, tex)
        if timed:
            profile["submit_ms"] += 1000*(time.perf_counter()-t)


def geometry(f, o, m, mesh, shared=None, attributes=None, rand=0.0):
    if shared is not None and "batch" in shared:
        return indexed_geometry(f, o, m, mesh, shared["batch"], attributes, rand)
    t = time.perf_counter()
    mesh.calc_loop_triangles()
    profile["triangulate_ms"] += (time.perf_counter() - t) * 1000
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
        tex = data(uv.data, "uv", 2) if uv else None
        ix = measured("triangulate_ms", data, tri, "loops", 3, np.int32)
        ids = data(tri, "material_index", 1, np.int32).ravel()
        slots = np.unique(ids)
        record = local, corners, normals, tex, ix, ids, slots
        if shared is not None and len(tri) >= 1024:
            size = sum(a.nbytes for a in record if a is not None)
            if size <= shared["remaining"]:
                shared[key] = record
                shared["remaining"] -= size
    local, corners, normals, tex, ix, ids, slots = record
    writer = shared.get("writer") if shared is not None else None
    if writer and len(ix) >= 512 and len(slots) == 1 and not mesh.color_attributes:
        slot = int(slots[0])
        mat = o.material_slots[slot].material if slot < len(o.material_slots) else None
        pane = (not o.visible_shadow and not o.visible_diffuse and not o.visible_transmission
                and o.visible_camera and o.visible_glossy)
        emit(f, mat, None, matrix, pane, deferred=len(ix), cast_shadow=o.visible_shadow)
        writer.submit(record, matrix)
        return
    pos = local @ rot.T + matrix[:3, 3]
    v = np.empty((len(corners), 8), np.float32)
    v[:, :3] = np.take(pos, corners, axis=0)
    v[:, 3:6] = unit(normals @ np.linalg.inv(rot))
    v[:, 6:] = tex if tex is not None else 0.0
    if np.linalg.det(rot) < 0:
        ix = ix[:, ::-1]
    for slot in slots:
        mat = o.material_slots[int(slot)].material if slot < len(o.material_slots) else None
        selected = ix if len(slots) == 1 else ix[ids == slot]
        corners3 = np.take(v, selected, axis=0)
        plane = gradient_coords(mat, local) if len(tri) <= 16 else None
        if plane is not None:
            materials.planes[mat.name_full] = plane
            lo, hi = plane
            corners3[:, :, 6:] = (local[corners[selected], :2] - lo[:2]) / (hi - lo)[:2]
        pane = (
            not o.visible_shadow
            and not o.visible_diffuse
            and not o.visible_transmission
            and o.visible_camera
            and o.visible_glossy
        )
        variant = corner_color(attributes, mat, mesh, corners, selected, rand)
        emit(f, mat, corners3, matrix, pane, variant, cast_shadow=o.visible_shadow)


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
    material = measured("translate_ms", materials.lookup, mat)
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


# A graph with an independent chart pool can publish its immutable files
# while Blender still owns the evaluated meshes. The caller waits for a
# successful render and process exit before accepting the measurement.
early_handoff = job.get("bulk_mesh") and job.get("pipeline") and pages is not None
split_plan = None
static_objects = {}


def publish_capture():
    if not result["triangles"]:
        raise RuntimeError("empty capture")
    if job.get("pipeline"):
        # The chart bake appends specular map indices but never renumbers
        # material slots or moves triangles. Hand off immutable corner data.
        early = dict(blocks=blocks, materials=materials.table, camera=result["camera"])
        if split_plan:
            early["collection_range"] = result["collection_range"]
            if static_objects:
                early["static_blocks"] = result["static_blocks"]
        (out / "blocks.json").write_text(json.dumps(early))
        print("GEOMETRY_READY", flush=True)
    before_tiles = time.perf_counter()
    world_ms = 1000 * (before_geometry - start)
    if pages is not None:
        if not job.get("overlap_geometry"):
            pages.flush(final=True)
        atlas_side = 4
    else:
        atlas_side = materials.bake(source_scene=sc, threads=job.get("bake_threads", 3))
        profile["tile_render_ms"] = materials.render_ms
    after_tiles = time.perf_counter()
    (out / "dependencies.json").write_text(json.dumps(dependencies))
    result["tiles"] = len(materials.tiles)
    if job.get("first_frame"):
        result["owners"] = owners
        result["chart_domains"] = sorted(set(materials.planes) | materials.hair_grid)
        result["tile_sources"] = [[m.name_full, n, i, k] for m, n, i, k in materials.tiles]
    indent = None if early_handoff else 2
    (out / "scene.json").write_text(json.dumps(result, indent=indent))
    (out / "audit.json").write_text(json.dumps(materials.audit, indent=indent))
    print(
        "RESULT "
        + json.dumps(
            dict(
                stages=profile,
                atlas_side=atlas_side,
                startup_ms=load_ms,
                world_ms=world_ms,
                geometry_ms=1000 * (before_tiles - before_geometry),
                material_ms=None if pages is not None else 1000 * (after_tiles - before_tiles),
                triangles=result["triangles"],
                curves=result["curves"],
                lights=len(lights),
                materials=len(materials.table),
                tiles=result["tiles"],
                seconds=time.perf_counter() - start,
                launch_ns=int(os.environ["NB_BENCH_LAUNCH_NS"]),
            )
        ),
        flush=True,
    )



@contextlib.contextmanager
def handoff(stream, overlay, started):
    """Publish after the batch is unmapped, before the OS closes dirty files.

    A new reader sees the complete immutable byte stream after flush. Close
    failures still invalidate the request at the GRAPH_FINISHED barrier.
    """
    yield
    stream.flush()
    overlay.flush()
    if split_plan:
        items, at, _ = split_plan
        first = owners[at][1]
        count = collection_mesh.insert(out, int(os.environ["NB_BENCH_LAUNCH_NS"]), items,
                                       blocks[first:first+len(items)], profile)
        result["collection_range"] = [sum(b[1] for b in blocks[:first]), count]
        result["triangles"] += count
        if result["triangles"] > 6_000_000:
            raise RuntimeError("shared machine triangle budget exceeded")
    profile["mesh_ms"] = (time.perf_counter() - started) * 1000
    publish_capture()


class Capture(bpy.types.RenderEngine):
    bl_idname = "NB_PRODUCTION"
    bl_label = "NeoBlender production"

    def render(self, dg):
        try:
            self_clock = time.perf_counter()
            if early_handoff:
                profile["graph_eval_ms"] = 1000 * (self_clock - before_geometry)
            assert dg.mode == "RENDER"
            if job.get("subdivision_worker"):
                from subdivision import export
                export(dg, out, int(os.environ["NB_BENCH_LAUNCH_NS"]), profile, job["lane"], job["subdivision_host"], aux_order)
                self.end_result(self.begin_result(0, 0, 1, 1))
                return
            camera(dg.scene_eval.camera)
            if early_handoff:
                profile["camera_ready_ms"] = 1000 * (time.perf_counter()-self_clock)
            if pages is not None and pages.needs_instances and not job.get("render_graph_only"):
                measured("plan_ms", pages.hint, evaluated_objects(dg))
            shared = {"remaining": 128 << 20}
            with contextlib.ExitStack() as files:
                f = files.enter_context((out / "geometry.bin").open("w+b" if job.get("bulk_mesh") else "wb"))
                attributes = files.enter_context((out / "overlay.bin").open("wb"))
                if job.get("overlap_geometry"):
                    files.enter_context(handoff(f, attributes, self_clock))
                if job.get("bulk_mesh"):
                    sys.path.insert(0, str(here.parent / "first_frame"))
                    from bulk_mesh import Batch
                    # Only borrow from the validated Blender RNA layout. Other
                    # versions can still batch owned arrays from foreach_get.
                    borrow = bpy.app.version[:2] == (5, 3) and sys.byteorder == "little"
                    if job.get("stream_mesh"):
                        from mesh_stream import Stream
                        shared["batch"] = files.enter_context(Stream(f, profile, borrow))
                    else:
                        shared["batch"] = files.enter_context(Batch(f, profile, borrow))
                elif job.get("parallel_geometry"):
                    sys.path.insert(0, str(here.parent / "first_frame"))
                    from parallel_geometry import ParallelGeometry
                    shared["writer"] = files.enter_context(ParallelGeometry(f, profile))
                rows = {}
                if static_objects:
                    rows = static_mesh.import_rows(out, int(os.environ["NB_BENCH_LAUNCH_NS"]), static_objects, profile)
                    result["static_blocks"] = []

                if job.get("stream_mesh") and not split_plan:
                    shared["batch"].single_pass(out)
                    if job.get("native_stream"):
                        shared["batch"].native_lanes()
                elif job.get("stream_mesh"):
                    shared["batch"].front(out, dg, split_plan, rows, int(os.environ["NB_BENCH_LAUNCH_NS"]))

                other = None
                if job.get("subdivision_host"):
                    import subdivision
                    other = subdivision.Reader(out, int(os.environ["NB_BENCH_LAUNCH_NS"]), profile, job["subdivision_host"])
                    begin = time.perf_counter()
                    for inst in dg.object_instances:
                        obj = inst.object
                        if inst.show_self and obj.type == "MESH" and not subdivision.selected(inst, obj):
                            shared["batch"].get(obj.data)
                    profile["prefetched"] = profile["bulk_instances"]
                    profile["bulk_instances"] = 0
                    profile["prefetch_ms"] = 1000*(time.perf_counter()-begin)

                def splice():
                    order = split_plan[2]
                    while len(owners) < len(order):
                        name = order[len(owners)]
                        if len(owners) == split_plan[1]:
                            splice_group()
                        elif name in static_objects:
                            obj, matrix, offset, parts = rows.pop(name)
                            first = len(blocks)
                            # The auxiliary file is immutable. Forward its material
                            # ranges in logical draw order without a second copy.
                            for slot, _, count in parts:
                                result["static_blocks"].append([len(blocks), offset//96, count])
                                emit(f, obj.material_slots[slot].material, None, matrix, deferred=count)
                                offset += count*96
                            owners.append([name, first, len(blocks), False])
                        else:
                            break

                def splice_group():
                    # Single-slot, shadow-casting, non-overlay objects. Start
                    # their charts now and let the main graph keep walking.
                    for obj in split_plan[0]:
                        first = len(blocks)
                        key = measured("translate_ms", materials.lookup, obj.material_slots[0].material)
                        if "voronoi" in materials.table[key]:
                            raise ValueError("object coordinates require the main graph")
                        blocks.append([key, 0])
                        owners.append([obj.name_full, first, len(blocks), False])
                        pages.flush()

                if early_handoff:
                    profile["walk_start_ms"] = 1000 * (time.perf_counter()-self_clock)
                details = job.get("native_stream")
                if details:
                    walk_cost = {}
                    tick = time.perf_counter()

                    def section(label):
                        nonlocal tick
                        now = time.perf_counter()
                        walk_cost[label] = walk_cost.get(label, 0.) + (now-tick)*1000
                        tick = now

                for i in dg.object_instances:
                    if details:
                        section("iterator_ms")
                    if not i.show_self:
                        continue
                    o, m = i.object, i.matrix_world
                    if split_plan:
                        splice()
                    first = len(blocks)
                    if details:
                        section("access_ms")
                    if o.type == "LIGHT":
                        lamp(o, m)
                    elif o.type == "CURVES":
                        curves(o, m)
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
                            mesh = other.get(o) if other and subdivision.selected(i, o) else o.data
                            geometry(f, o, m, mesh, shared, attributes, (i.random_id & 0xFFFFFFFF) / 4294967295.0)
                        elif job.get("stream_mesh"):
                            mesh = shared["batch"].mesh(o)
                            if mesh:
                                geometry(f, o, m, mesh, shared)
                        else:
                            try:
                                mesh = o.to_mesh()
                                if mesh:
                                    geometry(f, o, m, mesh)
                            finally:
                                o.to_mesh_clear()
                    elif o.type in ("VOLUME", "POINTCLOUD"):
                        notes.append([o.name, "unsupported " + o.type])
                    if details:
                        section(o.type.lower()+"_draw_ms")
                    if job.get("first_frame") and len(blocks) > first:
                        owners.append([o.name_full, first, len(blocks), bool(i.is_instance)])
                    if details:
                        section("owners_ms")
                if details:
                    section("iterator_ms")
                    profile.update(walk_cost)
                if split_plan:
                    splice()
                    if [o[0] for o in owners] != split_plan[2] or any(o[3] for o in owners):
                        raise ValueError("render graph did not preserve collection order")
                if early_handoff:
                    if job.get("overlap_geometry"):
                        # The order and domain of every material are known.
                        # Start the last page before the native batch writes.
                        pages.flush(final=True)
                    profile["graph_walk_ms"] = 1000 * (time.perf_counter()-self_clock)
            if not job.get("overlap_geometry"):
                profile["mesh_ms"] = (time.perf_counter() - self_clock) * 1000
                if early_handoff:
                    publish_capture()
            print("MESH_EXPORT_SECONDS", time.perf_counter() - self_clock)
            self.end_result(self.begin_result(0, 0, 1, 1))
        except Exception:
            result["error"] = traceback.format_exc()


def sky_panels(info, static_basis=False):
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
            matrix = obj.matrix_basis if static_basis else obj.matrix_world
            a, b, c, d = [matrix @ obj.data.vertices[i].co for i in face.vertices]
            u, v = b - a, d - a
            normal = (matrix.inverted().transposed().to_3x3() @ face.normal).normalized()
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


if job.get("live"):
    import types
    sys.path.insert(0, str(here.parent / "first_frame"))
    import live
    live.run(types.SimpleNamespace(**globals()), job)
elif job.get("edits"):
    sys.path.insert(0, str(here.parent / "first_frame"))
    import edit
    edit.stage_cameras(sc, job["edits"])
    for change in job["edits"]:
        edit.apply(sc, change)

if not job.get("live"):
    meshes = [o for o in sc.objects if o.type == "MESH"]
    # With lazy file loading, matrix_world may still be identity. Resolve the
    # sky-card plane before using it to mirror a world or capture its extents.
    # Avoid evaluating a second, viewport-only graph for scenes without cards.
    static_basis = False
    if job.get("render_graph_only"):
        from chart_stream import portals_without_viewport, stage_empty
        sky_cards, static_basis = portals_without_viewport(meshes)
        profile["static_basis"] = static_basis
    else:
        if any(portal.emission_of(m) is not None for m in bpy.data.materials):
            bpy.context.view_layer.update()
        sky_cards = portal.find(meshes)
    # Background operators may update the active viewport graph before
    # executing. Keep it empty while rendering the actual scene by name.
    cards = sky_panels(sky_cards, static_basis)
    if static_basis and sky_cards and not cards:
        bpy.context.view_layer.update()
        sky_cards = portal.find(meshes)
        cards = sky_panels(sky_cards)
        profile["static_basis"] = False
    if job.get("render_graph_only"):
        stage_empty()
    elif sc.render.use_simplify and sc.cycles.texture_limit_render != "OFF":
        bpy.context.window.scene = bpy.data.scenes.new("NB staging")
    change = portal.apply(sc, sky_cards, meshes)
    if change:
        notes.append(change)
    # Independent unlit charts can start during geometry evaluation.
    if job.get("material_workers"):
        # Reading local material IDs cannot reproduce library-qualified names,
        # scene-driven parameters or per-scene texture limits.
        if ((bpy.data.libraries and not job.get("loaded_scene")) or sc.frame_current != 1 or sky_cards
                or (sc.render.use_simplify and sc.cycles.texture_limit_render != "OFF")
                or any(m.animation_data or (m.node_tree and m.node_tree.animation_data)
                       for m in bpy.data.materials)
                or any(g.animation_data for g in bpy.data.node_groups)):
            raise ValueError("use full chart hosts for linked, animated or scene-dependent inputs")
        result["environment"] = world(sc.world)
        if job.get("stream_mesh"):
            (out / "world.ready").write_text(json.dumps(result["environment"], allow_nan=False))
    else:
        result["environment"] = {} if pages is not None else world(sc.world)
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
    if pages is not None and job.get("early_materials") and not job.get("worker_plan"):
        measured("plan_ms", pages.hint, source_objects(sc), job.get("overlap_geometry", False))
    if job.get("split_collection"):
        import collection_mesh
        if not (early_handoff and job.get("material_workers") and job.get("first_frame") and job.get("overlap_geometry")):
            raise ValueError("unsupported mesh split")
        split_plan = collection_mesh.plan(sc, job["split_collection"])
        if job.get("static_mesh"):
            import static_mesh
            static_objects = static_mesh.detach(sc, split_plan[0])
    aux_order = None
    if job.get("subdivision_worker") and job.get("isolate_subdivision"):
        from subdivision import isolated_scene
        sc, aux_order = isolated_scene(sc, job["lane"], job["subdivision_host"])
        r = sc.render
        r.threads_mode = "FIXED"
        r.threads = 1
        r.resolution_x = r.resolution_y = 16
    bpy.utils.register_class(Capture)
    r.engine = Capture.bl_idname
    before_geometry = time.perf_counter()
    if early_handoff:
        profile["graph_begin_ms"] = (time.time_ns()-int(os.environ["NB_BENCH_LAUNCH_NS"]))/1e6
    bpy.ops.render.render(scene=sc.name)
    if "error" in result or not (result["triangles"] or job.get("subdivision_worker")):
        if job.get("subdivision_worker"):
            (out / "subdiv.failed").touch()
        raise RuntimeError(result.get("error", "empty capture"))
    if job.get("subdivision_worker"):
        print("RESULT " + json.dumps(profile), flush=True)
    elif not early_handoff:
        publish_capture()
    else:
        launch = int(os.environ["NB_BENCH_LAUNCH_NS"])
        print("GRAPH_FINISHED", (time.time_ns()-launch)/1.e6, flush=True)
