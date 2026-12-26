"""Blender RENDER dependencies to native two-level Metal buffers. No chart bake."""

import json
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "bridge"))
req = json.loads(sys.argv[-1])
workers = req.get("workers", 0)
if workers:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from material_pool import WorkerAtlas, wait

    if req.get("base") or not 1 <= workers <= 3:
        raise ValueError("workers only support fresh captures")
    wait([Path(req["out"]) / f"worker-{n}" / "ready" for n in range(workers)])
start = time.perf_counter()
if req.get("parallel_post"):
    # The parent starts the compositor only after the following begin fence.
    # perf_counter uses a shared monotonic timebase across macOS processes.
    with (Path(req["out"]) / "first-clock").open("x") as clock:
        clock.write(repr(start))
if workers or req.get("staged"):
    (Path(req["out"]) / "begin").touch(exist_ok=False)
if (
    bpy.ops.wm.open_mainfile(filepath=req["blend"], load_ui=False, use_scripts=False)
    != {"FINISHED"}
    or bpy.app.autoexec_fail
):
    raise RuntimeError("project load failed")
layer_name = req.get("view_layer", "")
if layer_name:
    layer = bpy.context.scene.view_layers[layer_name]
    if not layer.use:
        raise ValueError("inactive view layer")
    bpy.context.window.view_layer = layer
    if getattr(layer, "world_override", None):
        bpy.context.scene.world = layer.world_override
else:
    layer = bpy.context.view_layer
material_override = layer.material_override
opened = time.perf_counter()
alpha = bpy.context.scene.render.film_transparent
# The export-only configuration sets its own view. Preserve the actual
# project transform for a same-session first-frame composition.
view = bpy.context.scene.view_settings
project_view = (view.view_transform, view.look, view.gamma, view.use_curve_mapping)
project_post = bpy.context.scene.render.use_compositing
from config import out, sc
from materials import active, color, source
from node_graph import Compiler, pointiness

sys.path.insert(0, str(Path(__file__).resolve().parent))
if req.get("pillow"):
    sys.path.append(req["pillow"])
from atlas_surface import Surface
from light_range import emission_profile, lamp_flags, light_strength
from mesh_displacement import displace_mesh, needs_displacement
from generated_coords import bind_generated, from_rest, request_rest_positions, texture_bounds
from export_cache import (
    AtlasWriter,
    link_snapshot,
    patch_scene,
    placement_edits,
    vector_block,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "first_frame"))
from bulk_mesh import Batch
from render_tangent import mikk_on_render_triangles, spherical_tangents, submit
from strand_cache import StrandWriter, checked_paths, checked_roots, copy_paths

base = Path(req["base"]) if req.get("base") else None
version = bpy.app.build_hash.decode()
atlas = (
    WorkerAtlas(out, version, workers) if workers else AtlasWriter(out, version, base)
)
parts = {"triangulate_ms": 0.0, "write_ms": 0.0, "tangents_ms": 0.0}
batch = None


def timed(fn):
    def measured(*args):
        t = time.perf_counter()
        result = fn(*args)
        parts[fn.__name__] = parts.get(fn.__name__, 0) + time.perf_counter() - t
        return result

    return measured


def data(items, field, n=1, dtype=np.float32):
    a = np.empty(len(items) * n, dtype=dtype)
    items.foreach_get(field, a)
    return a.reshape(-1, n)


def material_output(mat):
    return next(
        n
        for n in mat.node_tree.nodes
        if n.type == "OUTPUT_MATERIAL"
        and n.is_active_output
        and n.target in ("CYCLES", "ALL")
    )


def output_view(mat, output, part):
    # Both evaluators reference the original node links and values. This
    # read-only view presents one output domain to the single-domain compiler.
    class Inputs:
        def __getitem__(self, key):
            if isinstance(key, slice):
                return [self[0], self[1]][key]
            if key == 1 - part or (part == 1 and key == "Displacement"):
                return SimpleNamespace(is_linked=False)
            return output.inputs[key]

    class Material:
        node_tree = SimpleNamespace(nodes=[SimpleNamespace(
            type=output.type, target=output.target, is_active_output=True, inputs=Inputs(),
        )])

        def __getattr__(self, key):
            return getattr(mat, key)

    return Material()


def target(mat):
    out = material_output(mat)
    return source(out.inputs[0]) or source(out.inputs[1])


images = {}
programs = {}
materials = []
assets = []
lamps = []
lamp_ranges = []
warnings = []
channel_bindings = []
stats = {
    "degenerate": 0,
    "points": 0,
    "corners": 0,
    "extra": 0,
    "strands": 0,
    "triangles": 0,
    "expanded": 0,
    "placements": 0,
}
seen = {}


edits = req.get("edits") or {}
incremental = req.get("incremental", False)
controls = {
    "images": {},
    "lights": [],
    "materials": {},
    "lens": sc.camera.data.lens,
    "version": bpy.app.build_hash.decode(),
}
if incremental:
    previous = json.loads((base / "controls.json").read_text())
    snapshot = json.loads((base / "native.json").read_text())
    if (
        previous["version"] != controls["version"]
        or snapshot["frame"] != sc.frame_current
    ):
        raise ValueError("renderer or frame changed, capture again")
    if any(
        bpy.data.images.get(key) and bpy.data.images[key].is_dirty
        for key in previous["images"]
    ):
        raise ValueError("dirty pixels")


def set_controls():
    if not isinstance(edits, dict) or set(edits) - {
        "lens",
        "lights",
        "materials",
        "locations",
    }:
        raise ValueError("unsupported incremental edit")
    for name, xyz in edits.get("locations", {}).items():
        o = bpy.data.objects[name]
        if (
            o.type != "MESH"
            or o.parent
            or o.children
            or o.constraints
            or o.particle_systems
            or o.modifiers
            or o.animation_data
            or o.data.shape_keys
            or o.library
            or o.is_instancer
            or any(
                not isinstance(u, (bpy.types.Collection, bpy.types.Scene))
                for u in bpy.data.user_map(subset=[o])[o]
            )
        ):
            raise ValueError("dependent geometry requires full capture")
        o.location = xyz
    if "lens" in edits:
        sc.camera.data.lens = float(edits["lens"])
    for name, energy in edits.get("lights", {}).items():
        bpy.data.lights[name].energy = float(energy)
    for change in edits.get("materials", []):
        m = bpy.data.materials[change["name"]]
        socket = m.node_tree.nodes[change["node"]].inputs[change["socket"]]
        if socket.is_linked or socket.type != "VALUE":
            raise ValueError("expected an unlinked numeric socket")
        socket.default_value = float(change["value"])


def update_snapshot(dg, cam):
    moved = edits.get("locations", {})
    locations = {}
    if edits.get("lights") or moved:
        for item in dg.object_instances:
            if not item.show_self:
                continue
            if edits.get("lights") and item.object.type == "LIGHT":
                lamp(item.object, item.matrix_world)
            name = item.object.name_full
            if name in moved:
                if item.is_instance or name in locations:
                    raise ValueError("instanced geometry requires full capture")
                locations[name] = list(item.matrix_world.translation)
    if locations.keys() != moved.keys():
        raise ValueError("missing moved object")
    if edits.get("lights"):
        if [a[0] for a in controls["lights"]] != [a[0] for a in previous["lights"]]:
            raise ValueError("lamp order changed")
        if active_ranges() != snapshot.get("lamp_ranges", []):
            raise ValueError("changed distance profile requires full capture")
    else:
        lamps.extend(snapshot["lamps"])
    for change in edits.get("materials", []):
        mat = bpy.data.materials[change["name"]].evaluated_get(dg)
        if needs_displacement(mat):
            raise ValueError("displacement edit requires full capture")
        program(mat)
    if atlas.written or atlas.hits:
        raise ValueError("changed texture set, capture again")
    delta = patch_scene(snapshot, cam, lamps, programs)
    if locations:
        columns = placement_edits(base, snapshot["assets"], locations)
        if columns:
            delta["locations"] = columns
    if not delta:
        raise ValueError("edit had no effect")
    parts["change"] = link_snapshot(base, out, delta)
    stats.clear()
    stats.update(snapshot["stats"])
    warnings.extend(snapshot["notes"])
    channel_bindings.extend(snapshot.get("channel_bindings", []))


def visibility(o):
    return sum(
        int(getattr(o, "visible_" + key)) << i
        for i, key in enumerate(
            ("camera", "diffuse", "glossy", "transmission", "shadow", "volume_scatter")
        )
    )


@timed
def program(mat):
    key = mat.name_full
    if key not in programs:
        c = Surface(
            out,
            images,
            atlas,
            controls["images"],
            previous["images"] if incremental else None,
        )
        output = material_output(mat)
        volume = source(output.inputs[1])
        if volume and output.inputs[0].is_linked and not volume.type.startswith("BSDF_"):
            s = c.compile(target(mat), output_view(mat, output, 0))
            v = Surface(out, images, atlas, controls["images"], previous["images"] if incremental else None)
            medium = v.compile(volume, output_view(mat, output, 1))
            if v.channels or medium["node_graph"].get("attribute"):
                raise ValueError("volume interior cannot interpolate surface attributes")
            medium.update(channels=[], name=key + " (volume)")
            s["boundary"] = medium
        else:
            s = c.compile(target(mat), mat)
        controls["materials"][key] = [
            [n.name, j, v.name, v.default_value]
            for n in mat.node_tree.nodes
            for j, v in enumerate(n.inputs)
            if v.type == "VALUE"
            and not v.is_linked
            and v.enabled
            and hasattr(v, "default_value")
        ][:20]
        s.update(channels=c.channels, name=key)
        programs[key] = s
        print(
            "MATERIAL",
            key,
            len(c.ops),
            [a[0] for a in c.leaves],
            c.channels,
            flush=True,
        )
    return programs[key]


def bind(mat, lo, hi, o):
    m = program(mat).copy()
    m["emission_sampling"] = getattr(getattr(mat, "cycles", None), "emission_sampling", "AUTO")
    scale = np.divide(1.0, hi - lo, out=np.zeros(3), where=hi != lo)
    axes = np.eye(4)[:3].tolist()
    m["node_instance"] = [
        *axes,
        [*lo.tolist(), 0],
        [*scale.tolist(), 0],
        list(o.color),
        [0.0, 0.0, 0.0, o.pass_index],
        [mat.pass_index, 0.0, 0.0, 0.0],
        *axes,
    ]
    if "boundary" in m:
        volume = m.pop("boundary")
        m["medium_index"] = len(materials)
        materials.append(dict(volume, node_instance=m["node_instance"]))
    materials.append(m)
    return m


def channel(mesh, kind, name, corners, ix):
    if kind == "uv":
        layer = mesh.uv_layers.get(name)
        if layer:
            return data(layer.data, "uv", 2)[ix]
    # Cycles looks up the named geometry attribute even for UV Map. A
    # same-name corner color takes priority over an unrelated active UV.
    layer = mesh.attributes.get(name)
    formats = {
        "FLOAT": ("value", 1),
        "FLOAT2": ("vector", 2),
        "FLOAT_VECTOR": ("vector", 3),
        "FLOAT_COLOR": ("color", 4),
        "BYTE_COLOR": ("color", 4),
    }
    if layer and layer.domain in ("POINT", "CORNER") and layer.data_type in formats:
        field, n = formats[layer.data_type]
        a = data(layer.data, field, n)[corners[ix] if layer.domain == "POINT" else ix]
        if kind == "uv":
            channel_bindings.append(
                [mesh.name, kind, name, layer.domain, layer.data_type]
            )
        return np.repeat(a, 3, axis=1) if n == 1 else a
    if layer is not None:
        warnings.append(
            [mesh.name, "unsupported " + kind, name, layer.domain, layer.data_type]
        )
    else:
        channel_bindings.append([mesh.name, kind, name, "absent", "black"])
    result = np.zeros((len(ix), 4), np.float32)
    result[:, 3] = 1
    return result


deferred_tangents = []
ngons = {}


def has_ngons(mesh):
    addr = mesh.as_pointer()
    if addr not in ngons:
        sizes = data(mesh.polygons, "loop_total", 1, np.int32)
        ngons[addr] = bool(np.any(sizes > 4))
    return ngons[addr]


def write_tangents(mesh, name, idx, index, fallback=None):
    then = time.perf_counter()
    try:
        mesh.calc_tangents(uvmap=name)
        values = np.column_stack(
            (
                data(mesh.loops, "tangent", 3)[idx],
                data(mesh.loops, "bitangent_sign")[idx],
            )
        )
    except RuntimeError as error:
        if fallback is None:
            raise
        print("TANGENT", mesh.name, str(error), flush=True)
        p, cn, normals, tex = fallback
        args = p, cn[idx], normals[idx], tex[idx] if batch else tex
        jobs = parts.get("tangent_fallbacks", 0)
        if workers:
            submit(out / f"worker-{jobs % workers}", index, *args)
            values = None
        else:
            values = mikk_on_render_triangles(*args)
        parts["tangent_fallbacks"] = jobs + 1
    if values is not None:
        with (out / f"attr{index}.rgba").open("xb") as file:
            values.astype("<f4", copy=False).tofile(file)
    parts["tangents_ms"] += 1000 * (time.perf_counter() - then)


@timed
def mesh_object(o, mesh):
    if batch:
        record = batch.get(mesh)
        if record is None:
            return []
        p, cn, normals, active_uv, slots = record
    else:
        tris = mesh.loop_triangles
        if not tris:
            return []
        p = data(mesh.vertices, "co", 3)
        cn = data(mesh.loops, "vertex_index", 1, np.int32).ravel()
        normals = data(mesh.corner_normals, "vector", 3)
        tid = data(tris, "loops", 3, np.int32)
        mids = data(tris, "material_index", 1, np.int32).ravel()
        slots = [(int(slot), tid[mids == slot]) for slot in np.unique(mids)]
    # Axis reductions on a strided view avoid the general 3-way ufunc loop.
    lo = np.array([row.min() for row in p.T])
    hi = np.array([row.max() for row in p.T])
    lo, hi = texture_bounds(mesh, lo, hi)
    groups = [(material_override or o.material_slots[slot].material, loops) for slot, loops in slots]
    original_points = p
    p, moved = displace_mesh(p, cn, groups, lambda: data(mesh.vertices, "normal", 3))
    if moved:
        stats["displaced_vertices"] = stats.get("displaced_vertices", 0) + moved
        if batch:
            # The original record may also be used with a different material override.
            record = (p, *record[1:])
    ids = []
    sphere_tangents = None
    for group_index, (mat, loops) in enumerate(groups):
        m = bind(mat, lo, hi, o)
        graph = m["node_graph"]
        rest = from_rest(getattr(o, "original", None), mesh, graph)
        if moved and rest is None and "Generated" in graph["needs"]:
            rest = np.divide(original_points - lo, hi - lo,
                             out=np.full_like(original_points, 0.5), where=hi != lo)
        if rest is not None:
            bind_generated(m)
            stats["generated_rest"] = stats.get("generated_rest", 0) + 1
        idx = loops.ravel()
        n = len(idx)
        uv = (
            mesh.uv_layers.get(graph["uv_name"])
            if graph["uv_name"]
            else next(
                (l for l in mesh.uv_layers if l.active_render), mesh.uv_layers.active
            )
        )
        if batch:
            tex = active_uv
            if graph["uv_name"]:
                tex = batch.array(uv.data, "uv", 2) if uv else None
        else:
            tex = data(uv.data, "uv", 2)[idx] if uv else np.zeros((n, 2), np.float32)
        attr = graph["attribute"]
        if attr == "__POINTINESS__":
            v = pointiness(
                p,
                data(mesh.vertices, "normal", 3),
                data(mesh.edges, "vertices", 2, np.int32),
            )
            values = np.ones((n, 4), np.float32)
            values[:, :3] = v[cn[idx], None]
        elif attr:
            values = channel(mesh, "attr", attr, cn, idx)
        elif "MikkTSpace" in graph["needs"] and not graph["uv_name"] and not uv:
            # The default tangent still exists on a mesh without a UV map.
            # Cycles uses spherical coordinates solely for MikkTSpace. Keep
            # texture coordinates unchanged and share the frame across slots.
            if sphere_tangents is None:
                sphere_tangents = spherical_tangents(p, cn, normals, groups)
            values = sphere_tangents[group_index]
            m["node_instance"][10][3] = 1.0
        elif "MikkTSpace" in graph["needs"] and uv:
            index = len(materials) - 1
            m["node_attr"] = index
            m["node_instance"][10][3] = 1.0
            if req.get("staged") and not has_ngons(mesh):
                # Keep Blender API work on this thread and inside this
                # render callback. Retain no object-instance iterator data.
                deferred_tangents.append((mesh, uv.name, idx.copy(), index))
            else:
                # Send n-gons first so worker-side Mikk overlaps the quads.
                write_tangents(mesh, uv.name, idx, index, (p, cn, normals, tex))
            values = None
        else:
            values = None
        if values is not None:
            m["node_attr"] = len(materials) - 1
            values.astype("<f4", copy=False).tofile(
                out / f"attr{len(materials) - 1}.rgba"
            )
        for kind, name in m["channels"]:
            v = rest[cn[idx]] if kind == "generated" else channel(mesh, kind, name, cn, idx)
            rgba = np.zeros((n, 4), np.float32)
            rgba[:, 3] = 1
            rgba[:, : v.shape[1]] = v
            rgba.tofile(extra)
        if batch:
            batch.submit(record, loops, None, None, False, tex, local=True)
        else:
            np.column_stack([p[cn[idx]], normals[idx], tex]).astype(
                "<f4", copy=False
            ).tofile(geom)
        ids.append(len(assets))
        assets.append(
            {
                "name": o.name,
                "mat": len(materials) - 1,
                "base": stats["corners"],
                "count": n // 3,
                "stride": 0,
                "channel": stats["extra"],
            }
        )
        stats["extra"] += n * len(m["channels"])
        stats["corners"] += n
        stats["triangles"] += n // 3
    return ids


def path_source(o, ps):
    s = ps.settings
    md = next(
        (
            m
            for m in o.modifiers
            if m.type == "PARTICLE_SYSTEM" and m.particle_system == ps
        ),
        None,
    )
    if not md or not md.show_render or s.type != "HAIR" or s.render_type != "PATH":
        return
    n = len(ps.child_particles)
    parents = len(ps.particles)
    first = parents if n else 0
    n = n or parents
    if not n:
        return
    return md, parents, first, n, material_override or o.material_slots[s.material - 1].material


@timed
def paths(o, ps, emitter_start):
    source = path_source(o, ps)
    if not source:
        return
    md, parents, first, n, mat = source
    s = ps.settings
    m = bind(mat, np.zeros(3), np.ones(3), o)
    step = (1 << s.render_step) + 1
    stride = step + 2  # Endpoint padding for cubic Catmull-Rom segments.
    if n * stride + stats["points"] > 44000000:
        raise ValueError("curve allocation budget")
    print("HAIR", o.name, s.name, parents, n, step, flush=True)
    total = 0
    mesh = o.data
    uv = next((j for j, l in enumerate(mesh.uv_layers) if l.active_render), 0)
    mode = m["channels"]
    parent = ps.particles[0]
    # The render depsgraph provides child paths in world coordinates. Keep
    # original endpoints, taper and source emitter coordinates for each strand.
    co = ps.co_hair
    pages = checked_paths(ps, o, first, n, step, bpy.app.build_hash)
    cached = None
    if pages is not None:
        cached = checked_roots(ps, md, mesh, first, n, uv, mode, bpy.app.build_hash)
        if cached is not None:
            parts["bulk_roots"] = parts.get("bulk_roots", 0) + n
        parts["bulk_keys"] = parts.get("bulk_keys", 0) + n * step
    print("BULK", s.name, pages is not None, flush=True)
    steps = range(step)
    profile = (
        s.radius_scale,
        s.tip_radius,
        s.root_radius,
        s.shape,
        sum(abs(v) for v in o.matrix_world.to_scale()) / 3.0,
        s.use_close_tip,
    )

    def emitter_uv(ids, layer):
        return vector_block(
            (
                ps.uv_on_emitter(md, particle=parent, particle_no=i, uv_no=layer)
                for i in ids
            ),
            len(ids),
            2,
        )

    for begin in range(first, first + n, max(64, 262144 // step)):
        ni = min(first + n - begin, max(64, 262144 // step))
        ids = range(begin, begin + ni)
        coords = (
            copy_paths(pages, begin - first, ni, step)
            if pages is not None
            else vector_block(
                (co(object=o, particle_no=i, step=j) for i in ids for j in steps),
                ni,
                step,
                3,
            )
        )
        root = np.zeros((ni, 8), np.float32)

        # Cycles numbers curves across the visible systems of one object.
        # Negative one-based IDs distinguish the new ordering from legacy
        # snapshots, which stored the RNA particle number (including parents).
        ordinal = stats["strands"] - emitter_start + begin - first
        root[:, 3] = -np.arange(ordinal + 1, ordinal + ni + 1, dtype=np.float32)
        if cached is not None:
            sel = slice(begin - first, begin - first + ni)
            root[:, :2] = cached[0][sel]
            if cached[1] is not None:
                root[:, 4:7] = cached[1][sel]
                root[:, 7] = 1
        loaded_uv = None
        if cached is None and mesh.uv_layers:
            root[:, :2] = emitter_uv(ids, uv)
            loaded_uv = uv
        if cached is None and mode:
            for kind, name in mode:
                if kind == "uv":
                    layer = mesh.uv_layers.find(name)
                    if layer >= 0 and layer != loaded_uv:
                        root[:, :2] = emitter_uv(ids, layer)
                        loaded_uv = layer
                else:
                    layer = mesh.vertex_colors.find(name)
                    if layer >= 0:
                        root[:, 4:7] = vector_block(
                            (
                                ps.mcol_on_emitter(
                                    md, particle=parent, particle_no=i, vcol_no=layer
                                )
                                for i in ids
                            ),
                            ni,
                            3,
                        )
                        root[:, 7] = 1
                    elif begin == first:
                        warnings.append([o.name, "missing strand color", name])
        if root[0, 7]:
            rgb = root[:, 4:7]
            rgb[:] = np.where(
                rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4
            )
        strands.append(coords, root, profile)
        total += ni
    if total:
        index = len(assets)
        assets.append(
            {
                "name": s.name,
                "mat": len(materials) - 1,
                "base": stats["points"],
                "count": total,
                "stride": stride,
                "channel": stats["strands"],
            }
        )
        place([index], np.eye(4), o, 0)
        stats["strands"] += total
        stats["points"] += total * stride


@timed
def place(ids, matrix, o, rnd):
    if not ids:
        return
    # Own the matrix before the depsgraph iterator advances. Pack a whole
    # block of transforms in column-major order in flush().
    cols = np.array(matrix, dtype=np.float32, copy=True)[:3]
    mask = visibility(o)
    # Material partitions of one evaluated object share the local-query
    # identity. A repeated placement of the same geometry gets a new one.
    placement = stats["placements"] + len(records) + 1
    for i in ids:
        records.append((cols, (i, mask, rnd, placement)))
        if not assets[i]["stride"]:
            stats["expanded"] += assets[i]["count"]
    if len(records) > 16384:
        flush()


def flush():
    if records:
        matrices, metadata = zip(*records)
        block = np.empty((len(records), 16), dtype="<f4")
        block[:, :12].reshape(-1, 4, 3)[:] = np.asarray(matrices).transpose(0, 2, 1)
        block[:, 12:] = metadata
        block.tofile(transforms)
        stats["placements"] += len(records)
        records.clear()


def active_ranges():
    return lamp_ranges if any(row[1] for row in lamp_ranges) else []


def lamp(o, m):
    light = o.data
    try:
        em, profile = emission_profile(active(light.node_tree, "OUTPUT_LIGHT"))
    except ValueError as error:
        raise ValueError(f"linked light {o.name} ({error})") from error
    if profile[1] and light.type not in ("AREA", "POINT"):
        raise ValueError("unsupported distance light shape")
    rgb = np.array(light.color) * light.energy * 2**light.exposure
    if em:
        strength, profile = light_strength(em.inputs[1], profile, light.type == "SUN")
        rgb *= np.array(color(em.inputs[0])) * strength
    k = ["AREA", "POINT", "SUN", "SPOT"].index(light.type)
    axis = m.col[0].xyz
    other = m.col[1].xyz
    x = axis.length * light.size if k == 0 else getattr(light, "shadow_soft_size", 0)
    y = (
        other.length
        * (light.size_y if light.shape in ("RECTANGLE", "ELLIPSE") else light.size)
        if k == 0
        else getattr(light, "angle", 0)
    )
    if k == 0 and light.shape in ("DISK", "ELLIPSE"):
        k = 4
    if max(rgb) > 0:
        controls["lights"].append([light.name_full, light.energy])
        lamp_ranges.append(profile)
        lamps.append(
            [
                [*m.translation, k],
                [*axis.normalized(), x],
                [*other.normalized(), y],
                [*-m.col[2].xyz.normalized(), float(light.use_shadow)],
                [*rgb.tolist(), lamp_flags(visibility(o), light.cycles)],
                [
                    light.diffuse_factor,
                    light.specular_factor,
                    light.transmission_factor,
                    light.volume_factor,
                ],
            ]
        )


environment = None
camera_passes = None
depth_pass = False


def camera(o):
    m = o.matrix_world.normalized()
    c = o.data
    d = -m.col[2].xyz
    dof = c.dof
    focus = (
        abs((dof.focus_object.matrix_world.translation - m.translation).dot(d))
        if dof.focus_object
        else dof.focus_distance
    )
    frame = c.view_frame(scene=sc)
    x = [v.x / -v.z for v in frame]
    y = [v.y / -v.z for v in frame]
    aperture = (
        0.0005 * c.lens / max(0.00001, dof.aperture_fstop) if dof.use_dof else 0.0
    )
    bg = active(sc.world.node_tree, "OUTPUT_WORLD") if sc.world and sc.world.node_tree else None
    if environment:
        sky = [0., 0., 0.]
    elif not bg:
        sky = list(sc.world.color) if sc.world else [0., 0., 0.]
    elif bg.type == "BACKGROUND" and not bg.inputs[1].is_linked:
        sky = np.asarray(color(bg.inputs[0])) * bg.inputs[1].default_value
    else:
        raise ValueError("linked environment requires directional capture")
    cy = sc.cycles
    return [
        [*m.translation, c.clip_start],
        [*d, focus],
        [*m.col[0].xyz, aperture],
        [*m.col[1].xyz, c.clip_end],
        [min(x), min(y), max(x), max(y)],
        [*sky, float(sc.render.film_transparent)],
        [
            cy.max_bounces,
            cy.diffuse_bounces,
            cy.glossy_bounces,
            cy.transmission_bounces,
        ],
        [
            cy.transparent_max_bounces,
            cy.volume_bounces,
            cy.blur_glossy,
            cy.filter_width,
        ],
        [
            cy.sample_clamp_direct,
            cy.sample_clamp_indirect,
            float(cy.caustics_reflective),
            float(cy.caustics_refractive),
        ],
        [
            getattr(getattr(sc.world, "light_settings", None), "distance", 10.0),
            dof.aperture_blades,
            dof.aperture_ratio,
            dof.aperture_rotation,
        ],
    ]


def publish_programs(dg, cam):
    # Discover mesh and strand programs in the same order as bind(). Keep
    # no instance handles across iterations. program() memoizes image IDs
    # and nodes, while actual bindings still come from the geometry pass.
    seen_meshes = set()
    round_curves = False
    separate_channels = False
    for instance in dg.object_instances:
        o = instance.object
        if instance.show_self and o.type == "LIGHT":
            separate_channels |= bool(o.visible_diffuse) != bool(o.visible_glossy)
        if instance.show_particles:
            for ps in o.particle_systems:
                src = path_source(o, ps)
                if src:
                    round_curves = True
                    program(src[-1])
        if not instance.show_self or o.type != "MESH":
            continue
        mesh = o.data
        key = (o.original.as_pointer(), mesh.as_pointer())
        if key in seen_meshes or not mesh.polygons:
            continue
        seen_meshes.add(key)
        face = mesh.attributes.get("material_index")
        slots = np.unique(data(face.data, "value", 1, np.int32)) if face else [0]
        for slot in slots:
            program(material_override or o.material_slots[int(slot)].material)
    hint = {
        "inputs": {
            "depth": cam[6][0],
            "radius": cam[7][3],
            "w": sc.render.resolution_x,
            "h": sc.render.resolution_y,
            "round": round_curves,
            "separate_channels": separate_channels and not sc.cycles.use_light_tree,
        },
        "programs": list(programs.values()),
    }
    (out / "programs.json").write_text(json.dumps(hint, allow_nan=False))
    return time.perf_counter()


class Export(bpy.types.RenderEngine):
    bl_idname = "NB_INSTANCE_CAPTURE"
    bl_label = "Native instance capture"

    def render(self, dg):
        global complete
        try:
            assert dg.mode == "RENDER"
            if layer_name and dg.view_layer.name != layer_name:
                raise ValueError(f"requested {layer_name}, got {dg.view_layer.name}")
            parts["depsgraph"] = time.perf_counter() - opened
            cam = camera(dg.scene_eval.camera)
            if incremental:
                update_snapshot(dg, cam)
                self.end_result(self.begin_result(0, 0, 1, 1))
                complete = True
                return
            global \
                batch, \
                published_at, \
                published_atlas, \
                layout_at, \
                geometry_at, \
                manifest_at
            if req.get("precompile") and layout_at is None:
                layout_at = publish_programs(dg, cam)
                (out / "graph").touch(exist_ok=False)
            packer = Batch(geom, parts) if req.get("bulk_mesh") else nullcontext()
            # Batch drains all native jobs and drops the borrowed RNA views
            # before the graph callback returns, including on failure.
            with packer as batch:
                for i in dg.object_instances:
                    o = i.object
                    if i.show_particles:
                        emitter_start = stats["strands"]
                        for ps in o.particle_systems:
                            paths(o, ps, emitter_start)
                    if not i.show_self:
                        continue
                    if o.type == "LIGHT":
                        lamp(o, i.matrix_world)
                    elif o.type in ("CURVE", "FONT", "SURFACE"):
                        # Blender 5.3 enumerates evaluated mesh components separately
                        # from legacy curve containers. Converting those containers a
                        # second time also emits phantom particle copies. Cycles
                        # synchronizes mesh components, not each container.to_mesh().
                        stats["legacy_containers"] = (
                            stats.get("legacy_containers", 0) + 1
                        )
                        continue
                    elif o.type == "MESH":
                        stats["mesh_records"] = stats.get("mesh_records", 0) + 1
                        key = (o.original.as_pointer(), o.data.as_pointer())
                        if key not in seen:
                            seen[key] = mesh_object(o, o.data)
                        place(
                            seen[key],
                            i.matrix_world,
                            o,
                            (i.random_id & 0xFFFFFFFF) / 4294967296.0,
                        )
                    elif o.type in ("VOLUME", "POINTCLOUD", "CURVES", "META"):
                        raise ValueError(o.type)
                flush()
                strands.finish()
                scene = {
                    "basis": "catmull_rom",
                    "assets": assets,
                    "materials": materials,
                    "lamps": lamps,
                    "lamp_ranges": active_ranges(),
                    "light_tree": bool(sc.cycles.use_light_tree),
                    "stats": stats,
                    "camera": cam,
                    "pixel_filter": sc.cycles.pixel_filter_type,
                    "environment": environment,
                    "camera_passes": camera_passes,
                    "depth_alpha_threshold": dg.view_layer.pass_alpha_threshold if depth_pass else None,
                    "view_layer": dg.view_layer.name,
                    "notes": warnings,
                    "channel_bindings": channel_bindings,
                    "frame": sc.frame_current,
                    "width": sc.render.resolution_x,
                    "height": sc.render.resolution_y,
                    "atlas_bytes": sum(size * 16 for _, size in images.values()),
                }
                if environment and sc.world.cycles.sampling_method == "NONE":
                    scene["environment_bsdf_only"] = True
                (out / "controls.json").write_text(
                    json.dumps(controls, allow_nan=False)
                )
                (out / "native.json").write_text(json.dumps(scene, allow_nan=False))
                # Only graph layout and stream counts are stable here. Batch
                # still owns borrowed mesh buffers until its context exits.
                if req.get("early") and req.get("staged"):
                    manifest_at = time.perf_counter()
                    if req.get("precompile"):
                        (out / "manifest").touch(exist_ok=False)
                    else:
                        layout_at = manifest_at
                        (out / "graph").touch(exist_ok=False)
            batch = None
            if req.get("early"):
                # The second fence permits reading the finished geometry.
                for stream in (geom, extra, points, roots, intercept, transforms):
                    stream.flush()
                if req.get("staged"):
                    geometry_at = time.perf_counter()
                    (out / "layout").touch(exist_ok=False)
                    try:
                        for task in deferred_tangents:
                            write_tangents(*task)
                    finally:
                        deferred_tangents.clear()
                published_atlas = atlas.finish()
                published_at = time.perf_counter()
                (out / "ready").touch(exist_ok=False)
            self.end_result(self.begin_result(0, 0, 1, 1))
            complete = True
        except Exception:  # noqa: BLE001 - bpy swallows callback errors. Check completion below.
            traceback.print_exc()
            print("failed", stats, flush=True)


complete = False
published_atlas = published_at = layout_at = geometry_at = manifest_at = None
records = []
sc.render.use_compositing = False
sc.render.film_transparent = alpha
request_rest_positions(bpy.data.objects)
bpy.utils.register_class(Export)
sc.render.engine = Export.bl_idname
set_controls()
before_evaluation = False
restored = None
if req.get("reuse_from"):
    from restart import restore

    restored = restore(
        req,
        out,
        bpy.app.binary_path,
        bpy.utils.blend_paths(absolute=True, packed=False),
        sc.frame_current,
        (sc.render.resolution_x, sc.render.resolution_y),
    )
if restored:
    # The first clock and begin fence precede opening the project. Only
    # publish after all dependencies and all streams have been checked.
    warnings = restored["notes"]
    channel_bindings = restored.get("channel_bindings", [])
    stats = restored["stats"]
    published_atlas = {"hits": restored["textures"], "written": 0}
    layout_at = manifest_at = geometry_at = published_at = time.perf_counter()
    for fence in ("graph", "manifest", "layout", "ready"):
        (out / fence).touch(exist_ok=False)
    complete = True
elif req.get("precompile") and req.get("staged") and not incremental:
    from program_hint import publish

    try:
        layout_at = publish(sc, Compiler, target, out)
    except (
        AttributeError,
        IndexError,
        KeyError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        # Modifiers, generated images and linked datablocks may need the
        # evaluated scene. In that case keep the original discovery pass.
        print("PREVIEW deferred to render graph", exc, flush=True)
    else:
        before_evaluation = True
        (out / "graph").touch(exist_ok=False)
if not restored and incremental:
    bpy.ops.render.render(layer=layer_name)
elif not restored:
    with (
        (out / "corners.bin").open("x+b") as geom,
        (out / "channels.bin").open("xb") as extra,
        (out / "points.bin").open("xb") as points,
        (out / "roots.bin").open("xb") as roots,
        (out / "arcs.bin").open("xb") as intercept,
        (out / "instances.bin").open("xb") as transforms,
        StrandWriter(roots, points, intercept, stats) as strands,
    ):
        bpy.ops.render.render(layer=layer_name)
if (
    not complete
    or not (out / ("delta.json" if incremental else "native.json")).is_file()
):
    raise RuntimeError("incomplete export")
print(
    "RESULT",
    json.dumps(
        {
            "stats": stats,
            "atlas": published_atlas if published_atlas is not None else atlas.finish(),
            "before_evaluation": before_evaluation,
            "restored": restored,
            "started_at": start,
            "manifest_ms": 1000 * (manifest_at - start)
            if manifest_at is not None
            else None,
            "geometry_ms": 1000 * (geometry_at - start)
            if geometry_at is not None
            else None,
            "layout_ms": 1000 * (layout_at - start) if layout_at is not None else None,
            "published_ms": 1000 * (published_at - start)
            if published_at is not None
            else None,
            "parts": parts,
            "seconds": time.perf_counter() - start,
            "open_ms": 1000 * (opened - start),
            "notes": warnings,
            "channel_bindings": channel_bindings,
            "external": sorted(set(bpy.utils.blend_paths(absolute=True, packed=False)))
            if req.get("seal")
            else None,
        }
    ),
    flush=True,
)
