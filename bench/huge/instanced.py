"""Blender RENDER dependencies to native two-level Metal buffers. No chart bake."""

import json
import sys
import time
import traceback
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
start = time.perf_counter()
req = json.loads(sys.argv[-1])
if (
    bpy.ops.wm.open_mainfile(filepath=req["blend"], load_ui=False, use_scripts=False)
    != {"FINISHED"}
    or bpy.app.autoexec_fail
):
    raise RuntimeError("project load failed")
opened = time.perf_counter()
alpha = bpy.context.scene.render.film_transparent
from node_graph import Compiler, pointiness
from materials import active, source, color
from config import out, sc


class Surface(Compiler):
    instanced = True


def data(items, field, n=1, dtype=np.float32):
    a = np.empty(len(items) * n, dtype=dtype)
    items.foreach_get(field, a)
    return a.reshape(-1, n)


def target(mat):
    out = next(
        n
        for n in mat.node_tree.nodes
        if n.type == "OUTPUT_MATERIAL"
        and n.is_active_output
        and n.target in ("CYCLES", "ALL")
    )
    return source(out.inputs[0]) or source(out.inputs[1])


images = {}
programs = {}
materials = []
assets = []
lamps = []
warnings = []
stats = dict(
    degenerate=0,
    points=0,
    corners=0,
    extra=0,
    strands=0,
    triangles=0,
    expanded=0,
    placements=0,
)
seen = {}


def visibility(o):
    return sum(
        int(getattr(o, "visible_" + key)) << i
        for i, key in enumerate(
            ("camera", "diffuse", "glossy", "transmission", "shadow", "volume_scatter")
        )
    )


def program(mat):
    key = mat.name_full
    if key not in programs:
        c = Surface(out, images)
        s = c.compile(target(mat), mat)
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
    materials.append(m)
    return m


def channel(mesh, kind, name, corners, ix):
    if kind == "uv":
        layer = mesh.uv_layers.get(name)
        if layer:
            return data(layer.data, "uv", 2)[ix]
    else:
        layer = mesh.attributes.get(name)
        if layer and layer.domain in ("POINT", "CORNER"):
            field, n = {
                "FLOAT": ("value", 1),
                "FLOAT_VECTOR": ("vector", 3),
                "FLOAT_COLOR": ("color", 4),
                "BYTE_COLOR": ("color", 4),
            }[layer.data_type]
            a = data(layer.data, field, n)[
                corners[ix] if layer.domain == "POINT" else ix
            ]
            return np.repeat(a, 3, axis=1) if n == 1 else a
    warnings.append([mesh.name, "missing " + kind, name])
    return np.zeros((len(ix), 4), np.float32)


def mesh_object(o, mesh):
    tris = mesh.loop_triangles
    if not tris:
        return []
    p = data(mesh.vertices, "co", 3)
    cn = data(mesh.loops, "vertex_index", 1, np.int32).ravel()
    normals = data(mesh.corner_normals, "vector", 3)
    tid = data(tris, "loops", 3, np.int32)
    mids = data(tris, "material_index", 1, np.int32).ravel()
    ids = []
    for slot in np.unique(mids):
        mat = o.material_slots[int(slot)].material
        m = bind(mat, p.min(0), p.max(0), o)
        graph = m["node_graph"]
        if (
            graph.get("original_coordinates")
            or mat.displacement_method != "BUMP"
            and any(
                n.type == "OUTPUT_MATERIAL" and n.inputs["Displacement"].is_linked
                for n in mat.node_tree.nodes
            )
        ):
            raise ValueError("unevaluated true displacement " + mat.name)
        idx = tid[mids == slot].ravel()
        n = len(idx)
        uv = (
            mesh.uv_layers.get(graph["uv_name"])
            if graph["uv_name"]
            else next(
                (l for l in mesh.uv_layers if l.active_render), mesh.uv_layers.active
            )
        )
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
        elif "MikkTSpace" in graph["needs"] and uv:
            try:
                mesh.calc_tangents(uvmap=uv.name)
                values = np.column_stack(
                    (
                        data(mesh.loops, "tangent", 3)[idx],
                        data(mesh.loops, "bitangent_sign")[idx],
                    )
                )
                m["node_instance"][10][3] = 1.0
            except RuntimeError:
                warnings.append([mesh.name, "UV derivative tangent"])
                values = None
        else:
            values = None
        if values is not None:
            m["node_attr"] = len(materials) - 1
            values.astype("<f4", copy=False).tofile(
                out / f"attr{len(materials) - 1}.rgba"
            )
        for kind, name in m["channels"]:
            v = channel(mesh, kind, name, cn, idx)
            rgba = np.zeros((n, 4), np.float32)
            rgba[:, 3] = 1
            rgba[:, : v.shape[1]] = v
            rgba.tofile(extra)
        np.column_stack([p[cn[idx]], normals[idx], tex]).astype(
            "<f4", copy=False
        ).tofile(geom)
        ids.append(len(assets))
        assets.append(
            dict(
                name=o.name,
                mat=len(materials) - 1,
                base=stats["corners"],
                count=n // 3,
                stride=0,
                channel=stats["extra"],
            )
        )
        stats["extra"] += n * len(m["channels"])
        stats["corners"] += n
        stats["triangles"] += n // 3
    return ids


def paths(o, ps):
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
    mat = o.material_slots[s.material - 1].material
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
    for begin in range(first, first + n, max(64, 262144 // step)):
        ni = min(first + n - begin, max(64, 262144 // step))
        ids = range(begin, begin + ni)
        coords = np.asarray(
            [
                tuple(co(object=o, particle_no=i, step=j))
                for i in ids
                for j in range(step)
            ],
            np.float32,
        ).reshape(ni, step, 3)
        length = np.zeros((ni, step), np.float32)
        length[:, 1:] = np.linalg.norm(np.diff(coords, axis=1), axis=2).cumsum(axis=1)
        # RNA returns (0,0,0) past child path ends. Retain the cached
        # knots, extend the last position, and never draw a line to world zero.
        real = np.any(coords != 0.0, axis=2)
        ends = np.max(np.where(real, np.arange(step), 0), axis=1)
        if np.any(ends < step - 1):
            coords = np.take_along_axis(
                coords, np.minimum(np.arange(step), ends[:, None])[:, :, None], 1
            )
            length[:, 1:] = np.linalg.norm(np.diff(coords, axis=1), axis=2).cumsum(
                axis=1
            )
        good = length[:, -1] > 1.0e-8
        stats["degenerate"] += int((~good).sum())
        norm = length / np.maximum(length[:, -1:], 1.0e-12)
        exponent = 1.0 + s.shape if s.shape < 0 else 1.0 / max(1.0 - s.shape, 1.0e-6)
        radius = (
            0.5
            * s.radius_scale
            * (
                s.tip_radius
                + (s.root_radius - s.tip_radius) * np.maximum(1.0 - norm, 0) ** exponent
            )
        )
        radius *= sum(abs(v) for v in o.matrix_world.to_scale()) / 3.0
        if s.use_close_tip:
            radius[norm >= 1.0] = 0
        if first == begin:
            print("SCALE", s.name, list(o.matrix_world.to_scale()), flush=True)
        root = np.zeros((ni, 8), np.float32)
        if mesh.uv_layers:
            root[:, :2] = [
                tuple(ps.uv_on_emitter(md, particle=parent, particle_no=i, uv_no=uv))
                for i in ids
            ]
        root[:, 2] = length[:, -1]
        root[:, 3] = np.arange(begin, begin + ni)
        if mode:
            for kind, name in mode:
                if kind == "uv":
                    layer = mesh.uv_layers.find(name)
                    if layer >= 0:
                        root[:, :2] = [
                            tuple(
                                ps.uv_on_emitter(
                                    md, particle=parent, particle_no=i, uv_no=layer
                                )
                            )
                            for i in ids
                        ]
                else:
                    layer = mesh.vertex_colors.find(name)
                    if layer >= 0:
                        root[:, 4:7] = [
                            tuple(
                                ps.mcol_on_emitter(
                                    md, particle=parent, particle_no=i, vcol_no=layer
                                )
                            )
                            for i in ids
                        ]
                    elif begin == first:
                        warnings.append([o.name, "missing strand color", name])
        # Preserve the original strand indices, including empty cache paths.
        # Give zero-length paths zero projected width.
        radius[~good] = 0.0
        root.tofile(roots)
        knots = np.concatenate([coords, radius[:, :, None]], axis=-1).astype(
            "<f4", copy=False
        )
        np.pad(knots, ((0, 0), (1, 1), (0, 0)), mode="edge").tofile(points)
        np.pad(norm, ((0, 0), (1, 1)), mode="edge").astype("<f4", copy=False).tofile(
            intercept
        )
        total += ni
    if total:
        index = len(assets)
        assets.append(
            dict(
                name=s.name,
                mat=len(materials) - 1,
                base=stats["points"],
                count=total,
                stride=stride,
                channel=stats["strands"],
            )
        )
        place([index], np.eye(4), o, 0)
        stats["strands"] += total
        stats["points"] += total * stride


def place(ids, matrix, o, rnd):
    if not ids:
        return
    cols = np.asarray(matrix, dtype=np.float32)[:3, :].T.flatten()
    mask = visibility(o)
    for i in ids:
        records.append((*cols, i, mask, rnd, 0))
        if not assets[i]["stride"]:
            stats["expanded"] += assets[i]["count"]
    if len(records) > 16384:
        flush()


def flush():
    if records:
        np.asarray(records, dtype="<f4").tofile(transforms)
        stats["placements"] += len(records)
        records.clear()


def lamp(o, m):
    light = o.data
    em = active(light.node_tree, "OUTPUT_LIGHT")
    rgb = np.array(light.color) * light.energy * 2**light.exposure
    if em:
        if em.type != "EMISSION" or em.inputs[1].is_linked:
            raise ValueError("linked light " + o.name)
        rgb *= np.array(color(em.inputs[0])) * em.inputs[1].default_value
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
        lamps.append(
            [
                [*m.translation, k],
                [*axis.normalized(), x],
                [*other.normalized(), y],
                [*-m.col[2].xyz.normalized(), float(light.use_shadow)],
                [*rgb.tolist(), visibility(o)],
                [
                    light.diffuse_factor,
                    light.specular_factor,
                    light.transmission_factor,
                    light.volume_factor,
                ],
            ]
        )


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
    bg = active(sc.world.node_tree, "OUTPUT_WORLD")
    if bg.type != "BACKGROUND" or bg.inputs[1].is_linked:
        raise ValueError("linked environment")
    sky = np.asarray(color(bg.inputs[0])) * bg.inputs[1].default_value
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


class Export(bpy.types.RenderEngine):
    bl_idname = "NB_INSTANCE_CAPTURE"
    bl_label = "Native instance capture"

    def render(self, dg):
        try:
            assert dg.mode == "RENDER"
            cam = camera(dg.scene_eval.camera)
            for i in dg.object_instances:
                o = i.object
                if i.show_particles:
                    for ps in o.particle_systems:
                        paths(o, ps)
                if not i.show_self:
                    continue
                if o.type == "LIGHT":
                    lamp(o, i.matrix_world)
                elif o.type in ("CURVE", "FONT", "SURFACE"):
                    # Blender 5.3 enumerates evaluated mesh components separately
                    # from legacy curve containers. Converting those containers a
                    # second time also emits phantom particle copies. Cycles
                    # synchronizes mesh components, not each container.to_mesh().
                    stats["legacy_containers"] = stats.get("legacy_containers", 0) + 1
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
            scene = dict(
                basis="catmull_rom",
                assets=assets,
                materials=materials,
                lamps=lamps,
                stats=stats,
                camera=cam,
                notes=warnings,
                frame=sc.frame_current,
                width=sc.render.resolution_x,
                height=sc.render.resolution_y,
                atlas_bytes=sum(size * 16 for _, size in images.values()),
            )
            (out / "native.json").write_text(json.dumps(scene, allow_nan=False))
            self.end_result(self.begin_result(0, 0, 1, 1))
        except Exception:
            traceback.print_exc()
            print("failed", stats, flush=True)


records = []
sc.render.use_compositing = False
sc.render.film_transparent = alpha
bpy.utils.register_class(Export)
sc.render.engine = Export.bl_idname
with (
    (out / "corners.bin").open("wb") as geom,
    (out / "channels.bin").open("wb") as extra,
    (out / "points.bin").open("wb") as points,
    (out / "roots.bin").open("wb") as roots,
    (out / "arcs.bin").open("wb") as intercept,
    (out / "instances.bin").open("wb") as transforms,
):
    bpy.ops.render.render()
if not (out / "native.json").is_file():
    raise RuntimeError("incomplete export")
print(
    "RESULT",
    json.dumps(
        dict(
            stats=stats,
            seconds=time.perf_counter() - start,
            open_ms=1000 * (opened - start),
            notes=warnings,
        )
    ),
    flush=True,
)
