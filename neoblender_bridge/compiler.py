"""NeoBlender IR (neoblender_ir::Scene) -> Native Blender 5.3 compiler.

Compiles NeoBlender's JSON Scene IR into native Blender datablocks:
- Shared Mesh datablocks (preserving instancing + per-object material overrides)
- Full PBR Principled BSDF & procedural Shader Node trees
- Collections, parent-child hierarchies, and Euler XYZ transforms
- Area / Sun / Point / Spot lights with exact look-at orientation
- World Environment shader graphs (StudioSoftbox, Overcast, Sunset, NightNeon, DarkStudio, Solid, HDRI)
- Cameras with lens, sensor, look-at, DoF, auto-framing, and animated target tracking
- Armatures (EditBones + PoseBones), rigid bone parenting, and smooth distance/explicit skinning
- Layered Actions / Channelbags / F-Curves (Blender 5.3+) with easing and real IK constraints
- Automatic Cycles GPU (Metal / OptiX / CUDA / HIP / OneAPI) + OpenImageDenoise setup
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple


import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

Sequence3 = Tuple[float, float, float] | List[float] | Vector

try:
    from bpy_extras import anim_utils as _anim_utils
except Exception:
    _anim_utils = None


# ---------------------------------------------------------------------------
# Units & Device Configuration
# ---------------------------------------------------------------------------

_UNIT_MAP: Dict[str, Tuple[str, float]] = {
    "meters": ("METRIC", 1.0),
    "centimeters": ("METRIC", 0.01),
    "millimeters": ("METRIC", 0.001),
    "inches": ("IMPERIAL", 0.0254),
    "feet": ("IMPERIAL", 0.3048),
}


def detect_gpu_info() -> Dict[str, Any]:
    """Probe Cycles GPU backend availability without crashing on CPU-only machines."""
    info: Dict[str, Any] = {
        "gpu_available": False,
        "gpu_backend": "CPU",
        "gpu_devices": [],
    }
    try:
        addon = bpy.context.preferences.addons.get("cycles")
        if addon is None:
            return info
        prefs = addon.preferences
        for backend in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
            except Exception:
                continue
            gpu_devs = [d for d in prefs.devices if d.type == backend]
            if gpu_devs:
                info["gpu_available"] = True
                info["gpu_backend"] = backend
                info["gpu_devices"] = [d.name for d in gpu_devs]
                return info
    except Exception:
        pass
    return info


def configure_cycles_device(scene: bpy.types.Scene, prefer_gpu: bool = True) -> str:
    """Configure Cycles for best available hardware (Metal/OptiX/CUDA/HIP/OneAPI -> CPU) + OIDN."""
    device_label = "CPU"
    try:
        scene.cycles.use_denoising = True
        if hasattr(scene.cycles, "denoiser"):
            try:
                scene.cycles.denoiser = "OPENIMAGEDENOISE"
            except Exception:
                pass
        if hasattr(scene.cycles, "use_adaptive_sampling"):
            scene.cycles.use_adaptive_sampling = True
    except Exception:
        pass

    if not prefer_gpu:
        try:
            scene.cycles.device = "CPU"
        except Exception:
            pass
        return "CPU"

    try:
        addon = bpy.context.preferences.addons.get("cycles")
        if addon is not None:
            prefs = addon.preferences
            for backend in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
                try:
                    prefs.compute_device_type = backend
                    prefs.get_devices()
                except Exception:
                    continue
                gpu_devs = [d for d in prefs.devices if d.type == backend]
                if gpu_devs:
                    for d in prefs.devices:
                        d.use = d.type == backend
                    scene.cycles.device = "GPU"
                    device_label = f"{backend}:{gpu_devs[0].name}"
                    return device_label
    except Exception:
        pass

    try:
        scene.cycles.device = "CPU"
    except Exception:
        pass
    return device_label


def volume_transport(scene_dict: dict, external: bool) -> dict:
    """An explicit Cycles zero wins. Never reset evaluated RNA on an external base."""
    settings = dict(scene_dict.get("cycles") or {})
    if not external and "volume_bounces" not in settings:
        env = scene_dict.get("environment") or {}
        settings["volume_bounces"] = int(env.get("volume_bounces", 0))
    return settings


def configure_render_look(scene: bpy.types.Scene, cycles=None, preserve=False) -> None:
    """Pin the settings NeoBlender's path tracer mirrors (Blender 5.x defaults, set explicitly so a
    .blend renders the same regardless of the user's startup file)."""
    settings = {
        "max_bounces": 12,
        "diffuse_bounces": 4,
        "glossy_bounces": 4,
        "transmission_bounces": 12,
        "volume_bounces": 0,
        "transparent_max_bounces": 8,
        "sample_clamp_direct": 0.0,
        "sample_clamp_indirect": 10.0,
        "blur_glossy": 1.0,
        "caustics_reflective": True,
        "caustics_refractive": True,
        "use_light_tree": True,
        "pixel_filter_type": "BLACKMAN_HARRIS",
        "filter_width": 1.5,
    }
    # Preserve evaluated RNA (including animated values) on external bases.
    # Only an explicit property in the incoming IR overrides an authored one.
    if preserve:
        settings = {k: cycles[k] for k in settings if cycles and k in cycles}
    elif cycles:
        settings.update({k: cycles[k] for k in settings if k in cycles})
    cyc = getattr(scene, "cycles", None)
    if cyc is not None:
        for k, v in settings.items():
            if hasattr(cyc, k):
                try:
                    setattr(cyc, k, v)
                except Exception:
                    pass
    try:
        scene.display_settings.display_device = "sRGB"
    except Exception:
        pass
    vs = scene.view_settings
    for attr, val in (("view_transform", "AgX"), ("look", "None"), ("exposure", 0.0), ("gamma", 1.0)):
        try:
            setattr(vs, attr, val)
        except Exception:
            pass
    try:
        vs.use_curve_mapping = False
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Math / Orientation Helpers
# ---------------------------------------------------------------------------


def _ensure_node_tree(id_block: Any) -> bpy.types.ShaderNodeTree:
    """Get ShaderNodeTree cleanly without triggering Blender 5.3 use_nodes deprecation warnings."""
    nt = getattr(id_block, "node_tree", None)
    if nt is None:
        id_block.use_nodes = True
        nt = id_block.node_tree
    return nt


def _socket(sockets: Any, *names: str) -> Any:
    """Look up a shader node socket by prioritized candidate names/identifiers."""
    for name in names:
        s = sockets.get(name)
        if s is not None:
            return s
    for s in sockets:
        if getattr(s, "identifier", None) in names:
            return s
    raise KeyError(f"None of sockets {names} found in {[s.name for s in sockets]}")


def _mix_rgba_sockets(mix_node: bpy.types.Node) -> Tuple[Any, Any, Any, Any]:
    """Return (Factor, A_Color, B_Color, Result_Color) sockets on ShaderNodeMix(RGBA)."""
    mix_node.data_type = "RGBA"
    fac = next(
        (s for s in mix_node.inputs if s.identifier == "Factor_Float"),
        mix_node.inputs[0],
    )
    col_a = next(
        (s for s in mix_node.inputs if s.identifier == "A_Color"),
        mix_node.inputs[6],
    )
    col_b = next(
        (s for s in mix_node.inputs if s.identifier == "B_Color"),
        mix_node.inputs[7],
    )
    res = next(
        (s for s in mix_node.outputs if s.identifier == "Result_Color"),
        mix_node.outputs[2],
    )
    return fac, col_a, col_b, res


def _look_at_euler(
    eye: Sequence3,
    target: Sequence3,
    up: Sequence3 = (0.0, 0.0, 1.0),
) -> Euler:
    """Build exact Blender camera/light Euler XYZ orientation (-Z forward, +Y up, +X right)."""
    eye_v = Vector(eye)
    tgt_v = Vector(target)
    fwd = tgt_v - eye_v
    if fwd.length < 1e-8:
        fwd = Vector((0.0, 1.0, 0.0))
    else:
        fwd.normalize()

    up_v = Vector(up)
    if up_v.length < 1e-8:
        up_v = Vector((0.0, 0.0, 1.0))
    else:
        up_v.normalize()

    if abs(fwd.dot(up_v)) > 0.999:
        up_v = Vector((0.0, 1.0, 0.0)) if abs(fwd.y) < 0.9 else Vector((1.0, 0.0, 0.0))

    z_axis = -fwd
    x_axis = fwd.cross(up_v).normalized()
    y_axis = z_axis.cross(x_axis).normalized()

    rot_mat = Matrix(
        (
            (x_axis.x, y_axis.x, z_axis.x),
            (x_axis.y, y_axis.y, z_axis.y),
            (x_axis.z, y_axis.z, z_axis.z),
        )
    )
    return rot_mat.to_euler("XYZ")


def _direction_to_euler(direction: Sequence3) -> Euler:
    """Align local -Z axis with `direction` (used by Sun/Area/Spot lights)."""
    d = Vector(direction)
    if d.length < 1e-8:
        d = Vector((0.0, 0.0, -1.0))
    else:
        d.normalize()
    return _look_at_euler((0.0, 0.0, 0.0), d, (0.0, 0.0, 1.0))


def _apply_transform(obj: bpy.types.Object, tr: Dict[str, Any]) -> None:
    translation = tr.get("translation", [0.0, 0.0, 0.0])
    rotation_deg = tr.get("rotation_deg", [0.0, 0.0, 0.0])
    scale = tr.get("scale", [1.0, 1.0, 1.0])
    obj.location = (float(translation[0]), float(translation[1]), float(translation[2]))
    obj.rotation_mode = "XYZ"
    obj.rotation_euler = Euler(
        (
            math.radians(float(rotation_deg[0])),
            math.radians(float(rotation_deg[1])),
            math.radians(float(rotation_deg[2])),
        ),
        "XYZ",
    )
    obj.scale = (float(scale[0]), float(scale[1]), float(scale[2]))


def _point_to_segment_distance(p: Vector, a: Vector, b: Vector) -> float:
    ab = b - a
    len_sq = ab.length_squared
    if len_sq < 1e-12:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / len_sq))
    proj = a + ab * t
    return (p - proj).length


# ---------------------------------------------------------------------------
# Collections
# ---------------------------------------------------------------------------


def _get_or_create_collection(
    scene: bpy.types.Scene, name: str
) -> bpy.types.Collection:
    if not name:
        return scene.collection
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        scene.collection.children.link(col)
    elif col.name not in scene.collection.children:
        # Ensure it's reachable from the active scene root
        if not _collection_in_tree(scene.collection, col):
            scene.collection.children.link(col)
    return col


def _collection_in_tree(
    root: bpy.types.Collection, target: bpy.types.Collection
) -> bool:
    if root == target:
        return True
    for child in root.children:
        if _collection_in_tree(child, target):
            return True
    return False


# ---------------------------------------------------------------------------
# Meshes
# ---------------------------------------------------------------------------


def _flat_array(values: Any, dtype: Any, width: int) -> "np.ndarray":
    """[[x, y, z], ...] -> contiguous (n, width) array without per-element Python work."""
    if not values:
        return np.zeros((0, width), dtype=dtype)
    return np.asarray(values, dtype=dtype).reshape(-1, width)


def _build_mesh(mesh_id: str, spec: Dict[str, Any]) -> bpy.types.Mesh:
    """Triangle mesh from the IR via bulk foreach_set (same result as from_pydata + a bmesh pass,
    without per-vertex / per-edge Python loops, which made large CSG meshes take seconds)."""
    mesh = bpy.data.meshes.new(name=mesh_id)
    pos = _flat_array(spec.get("positions"), np.float32, 3)
    tri = _flat_array(spec.get("indices"), np.int32, 3)
    n_verts, n_tris = len(pos), len(tri)
    if n_verts:
        mesh.vertices.add(n_verts)
        mesh.vertices.foreach_set("co", pos.ravel())
    if n_tris:
        mesh.loops.add(n_tris * 3)
        mesh.loops.foreach_set("vertex_index", tri.ravel())
        mesh.polygons.add(n_tris)
        mesh.polygons.foreach_set("loop_start", np.arange(0, n_tris * 3, 3, dtype=np.int32))
    mesh.update(calc_edges=True)

    # Smooth shading + angle-based sharp edges (Blender 4.1+/5.x sharp_edge attribute): manifold edges
    # whose face angle exceeds the threshold are sharp, everything else smooth.
    smooth_angle = float(spec.get("smooth_angle_deg", 35.0))
    # Authored per-vertex normals (imported glTF / OBJ): smooth, no angle rule; set as custom normals below.
    source_normals = bool(spec.get("source_normals"))
    if n_tris:
        if smooth_angle <= 0.0 and not source_normals:
            mesh.shade_flat()
        else:
            mesh.shade_smooth()
            if smooth_angle < 179.9 and not source_normals:
                mesh.set_sharp_from_angle(angle=math.radians(smooth_angle))

    # UV layer (per-vertex UVs from the IR -> per-loop)
    uv = _flat_array(spec.get("uvs"), np.float32, 2)
    n_loops = n_tris * 3
    if len(uv) == n_verts and n_loops > 0:
        uv_layer = mesh.uv_layers.new(name="UVMap")
        uv_layer.data.foreach_set("uv", uv[tri.ravel()].ravel())

    uv2 = _flat_array(spec.get("extra_uvs"), np.float32, 2)
    if len(uv2)==n_verts and n_loops>0:
        uv_layer=mesh.uv_layers.new(name="UVMap1");uv_layer.data.foreach_set("uv",uv2[tri.ravel()].ravel())
    # Retain evaluated source normals (e.g. glTF hard/smooth seams).
    normal = _flat_array(spec.get("normals"), np.float32, 3)
    if len(normal) == n_verts and n_tris and (smooth_angle >= 179.9 or source_normals):
        mesh.normals_split_custom_set_from_vertices(normal.tolist())
    mesh.update()
    return mesh


def _verify_boolean_mesh(reference: bpy.types.Mesh, result: bpy.types.Mesh) -> None:
    """Compare local-space surfaces, independently of Blender's triangulation."""
    import bmesh
    from mathutils.bvhtree import BVHTree

    def surface(mesh):
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            if not bm.faces or any(not e.is_contiguous for e in bm.edges):
                raise ValueError("open or inconsistently oriented mesh")
            euler = len(bm.verts) - len(bm.edges) + len(bm.faces)
            area = sum(f.calc_area() for f in bm.faces)
            volume = bm.calc_volume(signed=True)
            tree = BVHTree.FromBMesh(bm)
            return euler, area, volume, tree
        finally:
            bm.free()

    euler, area, volume, native = surface(reference)
    other_euler, other_area, other_volume, blender = surface(result)
    if (other_euler != euler or not math.isclose(volume, other_volume, rel_tol=1e-4)
            or not math.isclose(area, other_area, rel_tol=1e-4)):
        raise ValueError("evaluated topology, volume or area differs from native mesh")

    # A moved hole can preserve every global statistic. Compare vertices and face
    # samples in BOTH directions, including faces absent from the other mesh.
    tolerance = math.sqrt(area) * 1e-5
    for mesh, tree in ((reference, blender), (result, native)):
        mesh.calc_loop_triangles()
        if any(tree.find_nearest(v.co, tolerance)[0] is None for v in mesh.vertices):
            raise ValueError("evaluated surface differs from native mesh at a vertex")
        for tri in mesh.loop_triangles:
            p = tri.center
            if tree.find_nearest(p, tolerance)[0] is not None:
                continue
            # Blender's single-precision closest-point calculation loses accuracy
            # on long, thin cap triangles. Confirm a miss against the actual surface
            # with a short normal ray, still bounded to the same tolerance.
            n = tri.normal
            hit = tree.ray_cast(p + n * tolerance, -n, 2 * tolerance)[0]
            if hit is None or (hit - p).length > tolerance:
                raise ValueError("evaluated surface differs from native mesh at a face")


def _install_boolean_stack(obj: bpy.types.Object, recipe: Dict[str, Any]) -> int:
    """Replace one baked mesh only if the complete live stack reproduces it."""
    baked = obj.data
    if obj.hide_viewport or obj.modifiers or baked.users != 1 or len(baked.polygons) > 32768:
        raise ValueError("requires a visible, unshared mesh without other modifiers (up to 32768 faces)")
    if not 0 < sum(len(s["offsets"]) for s in recipe["steps"]) <= 64:
        raise ValueError("expected 1 to 64 operations")
    base = _build_mesh(baked.name + ".Base", recipe["base"])
    tools = []
    try:
        if obj.active_material:
            base.materials.append(obj.active_material)
        obj.data = base
        for step in recipe["steps"]:
            shape = step["tool"]
            points = _flat_array(shape["positions"], np.float64, 3)
            center = (points.min(axis=0) + points.max(axis=0)) * 0.5
            # Center each tool at its own pivot so scaling X/Y changes a hole's
            # radius without changing its location. Parenting keeps animation local.
            local = dict(shape, positions=(points - center).tolist())
            for offset in step["offsets"]:
                name = f"{obj.name}.Tool.{len(tools) + 1:02d}"
                tool = bpy.data.objects.new(name, _build_mesh(name, local))
                tools.append(tool)
                obj.users_collection[0].objects.link(tool)
                tool["neoblender_boolean_tool"] = True
                tool.parent = obj
                tool.location = (center + offset).tolist()
                tool.display_type = 'WIRE'
                tool.hide_render = True
                mod = obj.modifiers.new(f"{step['operation'].title()} {len(tools):02d}", "BOOLEAN")
                mod.operation = step["operation"]
                mod.solver = "MANIFOLD"
                mod.object = tool

        bpy.context.view_layer.update()
        for tool in tools:
            tool.hide_set(True)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = obj.evaluated_get(depsgraph)
        _verify_boolean_mesh(baked, evaluated.data)
    except Exception:
        obj.modifiers.clear()
        obj.data = baked
        for tool in tools:
            data = tool.data
            bpy.data.objects.remove(tool, do_unlink=True)
            bpy.data.meshes.remove(data)
        bpy.data.meshes.remove(base)
        raise
    old_name = baked.name
    bpy.data.meshes.remove(baked)
    base.name = old_name
    return len(tools)


# ---------------------------------------------------------------------------
# Materials & Procedural Shader Graphs
# ---------------------------------------------------------------------------


def _rgba(rgb: List[float], alpha: float = 1.0) -> Tuple[float, float, float, float]:
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]), float(alpha))


def _set_input_default(node: bpy.types.Node, value: Any, *names: str) -> None:
    for name in names:
        sock = node.inputs.get(name)
        if sock is not None:
            sock.default_value = value
            return


def _build_material(mat_id: str, spec: Dict[str, Any]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=mat_id)
    mat.use_fake_user = True
    nt = _ensure_node_tree(mat)
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out_node = nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (520, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (200, 0)
    links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    base_color = spec.get("base_color", [0.72, 0.74, 0.78])
    metallic = float(spec.get("metallic", 0.0))
    roughness = float(spec.get("roughness", 0.45))
    ior = float(spec.get("ior", 1.45))
    transmission = float(spec.get("transmission", 0.0))
    clearcoat = float(spec.get("clearcoat", 0.0))
    clearcoat_roughness = float(spec.get("clearcoat_roughness", 0.1))
    emission = spec.get("emission", [0.0, 0.0, 0.0])
    emission_strength = float(spec.get("emission_strength", 0.0))
    alpha = float(spec.get("alpha", 1.0))

    _set_input_default(bsdf, _rgba(base_color, 1.0), "Base Color")
    _set_input_default(bsdf, metallic, "Metallic")
    _set_input_default(bsdf, roughness, "Roughness")
    _set_input_default(bsdf, ior, "IOR")
    _set_input_default(bsdf, transmission, "Transmission Weight", "Transmission")
    _set_input_default(bsdf, clearcoat, "Coat Weight", "Clearcoat")
    _set_input_default(bsdf, clearcoat_roughness, "Coat Roughness", "Clearcoat Roughness")
    _set_input_default(bsdf, _rgba(emission, 1.0), "Emission Color", "Emission")
    _set_input_default(bsdf, emission_strength, "Emission Strength")
    _set_input_default(bsdf, alpha, "Alpha")
    anisotropic = float(spec.get("anisotropic", 0.0))
    if anisotropic > 0.0:
        _set_input_default(bsdf, anisotropic, "Anisotropic")

    if spec.get("maps"):
        _attach_image_maps(nt, bsdf, out_node, spec)

    # A positive Three.js thickness is a nominal screen-space slab, not
    # necessarily the modeled solid depth. For pure transmission apply its
    # Beer–Lambert attenuation to the front face only (Cycles uses sqrt(base)
    # for each transmitting interface). Preserve the image-map link, if any.
    thickness=spec.get("thickness") or 0
    distance=spec.get("attenuation_distance")
    attenuation=spec.get("attenuation_color")
    if thickness>0 and distance and distance>0 and attenuation and transmission>=.999 and metallic<=.001:
        factor=[max(0.,min(1.,float(c)))**(2*thickness/distance) for c in attenuation]
        base=bsdf.inputs["Base Color"]
        original=base.links[0].from_socket if base.is_linked else None
        multiply=nodes.new("ShaderNodeMixRGB");multiply.blend_type="MULTIPLY"
        geo=nodes.new("ShaderNodeNewGeometry");front=nodes.new("ShaderNodeMath");front.operation="SUBTRACT";front.inputs[0].default_value=1
        links.new(geo.outputs["Backfacing"],front.inputs[1]);links.new(front.outputs[0],multiply.inputs[0]);multiply.inputs[2].default_value=_rgba(factor)
        if original:links.new(original,multiply.inputs[1])
        else:multiply.inputs[1].default_value=base.default_value
        links.new(multiply.outputs[0],base)

    if spec.get("thickness") == 0 and transmission >= .999 and metallic <= .001 and roughness <= .001 and clearcoat <= .001:
        # Zero-thickness smooth dielectric sheet: reflection + non-refracting transmission.
        def scalar(op,a,b=None):
            node=nodes.new("ShaderNodeMath");node.operation=op
            for j,v in enumerate((a,b)):
                if v is None: continue
                if isinstance(v,(int,float)):node.inputs[j].default_value=v
                else:links.new(v,node.inputs[j])
            return node.outputs[0]
        geom=nodes.new("ShaderNodeNewGeometry");dot=nodes.new("ShaderNodeVectorMath");dot.operation="DOT_PRODUCT"
        links.new(geom.outputs["Incoming"],dot.inputs[0]);links.new(geom.outputs["Normal"],dot.inputs[1])
        ci=scalar("ABSOLUTE",dot.outputs["Value"])
        ct=scalar("SQRT",scalar("MAXIMUM",0,scalar("SUBTRACT",1,scalar("DIVIDE",scalar("SUBTRACT",1,scalar("MULTIPLY",ci,ci)),ior*ior))))
        a=scalar("MULTIPLY",ior,ct);b=scalar("MULTIPLY",ior,ci)
        rs=scalar("DIVIDE",scalar("SUBTRACT",ci,a),scalar("ADD",ci,a));rp=scalar("DIVIDE",scalar("SUBTRACT",b,ct),scalar("ADD",b,ct))
        fresnel=scalar("MULTIPLY",.5,scalar("ADD",scalar("MULTIPLY",rs,rs),scalar("MULTIPLY",rp,rp)))
        mirror=nodes.new("ShaderNodeBsdfGlossy");mirror.inputs["Roughness"].default_value=0
        transparent=nodes.new("ShaderNodeBsdfTransparent");transparent.inputs["Color"].default_value=_rgba(base_color)
        interface=nodes.new("ShaderNodeMixShader");links.new(fresnel,interface.inputs[0]);links.new(transparent.outputs[0],interface.inputs[1]);links.new(mirror.outputs[0],interface.inputs[2])
        if spec.get("maps",{}).get("transparent"):
            passthrough=nodes.new("ShaderNodeBsdfTransparent");mix=nodes.new("ShaderNodeMixShader")
            sock=bsdf.inputs["Alpha"]
            if sock.is_linked: links.new(sock.links[0].from_socket,mix.inputs[0])
            else: mix.inputs[0].default_value=sock.default_value
            links.new(passthrough.outputs[0],mix.inputs[1]);links.new(interface.outputs[0],mix.inputs[2]);links.new(mix.outputs[0],out_node.inputs["Surface"])
        else: links.new(interface.outputs[0],out_node.inputs["Surface"])

    # Procedural texture graph
    proc = spec.get("procedural") or {"type": "none"}
    proc_type = proc.get("type", "none")
    if proc_type != "none":
        _attach_procedural_nodes(
            nt=nt,
            bsdf=bsdf,
            proc=proc,
            base_color=base_color,
            roughness=roughness,
            bump_strength=spec.get("bump_strength"),
        )

    return mat


def _attach_image_maps(nt, bsdf, out_node, spec):
    """Translate captured PBR texture factors and UV transforms; no palette."""
    nodes, links = nt.nodes, nt.links
    maps = spec["maps"]
    def math_node(op, a, b=None):
        n = nodes.new("ShaderNodeMath"); n.operation = op
        for j, x in enumerate((a, b)):
            if x is None: continue
            if isinstance(x, (int, float)): n.inputs[j].default_value = x
            else: links.new(x, n.inputs[j])
        return n.outputs[0]
    def mul_color(a, b):
        n = nodes.new("ShaderNodeMixRGB"); n.blend_type = "MULTIPLY"; n.inputs[0].default_value = 1
        for j, x in enumerate((a, b), 1):
            if isinstance(x, (list, tuple)): n.inputs[j].default_value = _rgba(x)
            else: links.new(x, n.inputs[j])
        return n.outputs[0]
    tex_nodes={}
    def tex(key):
        m=maps.get(key)
        if not m or not os.path.isfile(m["path"]): return None
        k=str(m)
        if k in tex_nodes: return tex_nodes[k]
        n=nodes.new("ShaderNodeTexImage")
        # Different interpretations of the same file must not mutate a shared image.
        name=m["path"]+("#srgb" if m["srgb"] else "#linear")
        img=bpy.data.images.get(name)
        if img is None:
            img=bpy.data.images.load(m["path"],check_existing=False); img.name=name
            img.colorspace_settings.name="sRGB" if m["srgb"] else "Non-Color"
            # Pack, like the world map: the .blend stays complete when the (cache / temp) source file is gone.
            try:
                if img.packed_file is None: img.pack()
            except Exception:
                pass
        n.image=img; n.interpolation="Closest" if m.get("nearest") else "Linear"
        n.extension="EXTEND"
        uv=nodes.new("ShaderNodeUVMap"); uv.uv_map="UVMap1" if m.get("uv_set")==1 else "UVMap"
        sep=nodes.new("ShaderNodeSeparateXYZ"); links.new(uv.outputs[0],sep.inputs[0])
        x,y=sep.outputs[0],sep.outputs[1]; t=m["transform"]
        if t==[1,0,0,0,1,0,0,0,1] and m["flip_y"] and m["wrap_s"]==m["wrap_t"]:
            n.extension={1000:"REPEAT",1001:"EXTEND",1002:"MIRROR"}.get(m["wrap_s"],"EXTEND")
            links.new(uv.outputs[0],n.inputs["Vector"]);tex_nodes[k]=n
            return n
        u=math_node("ADD",math_node("ADD",math_node("MULTIPLY",x,t[0]),math_node("MULTIPLY",y,t[3])),t[6])
        v=math_node("ADD",math_node("ADD",math_node("MULTIPLY",x,t[1]),math_node("MULTIPLY",y,t[4])),t[7])
        def wrap(v, mode):
            if mode==1000: return math_node("FRACT",v)
            if mode==1002: return math_node("PINGPONG",v,1.)
            return v
        u=wrap(u,m["wrap_s"]); v=wrap(v,m["wrap_t"])
        if not m["flip_y"]: v=math_node("SUBTRACT",1.,v)
        xy=nodes.new("ShaderNodeCombineXYZ"); links.new(u,xy.inputs[0]); links.new(v,xy.inputs[1])
        links.new(xy.outputs[0],n.inputs["Vector"]);tex_nodes[k]=n
        return n
    def channel(n,i):
        sep=nodes.new("ShaderNodeSeparateColor"); links.new(n.outputs["Color"],sep.inputs[0]); return sep.outputs[i]
    base=tex("base_color")
    factor=spec.get("emission" if maps.get("unlit") else "base_color",[1,1,1])
    if spec.get("_object_color"):factor=nodes.new("ShaderNodeObjectInfo").outputs["Color"]
    color=mul_color(base.outputs["Color"],factor) if base else None
    # glTF occlusion (ao_indirect_only) is not wired into the shader, as in Blender's own glTF importer.
    ao=None if maps.get("ao_indirect_only") else tex("ao")
    if ao and not maps.get("unlit"):
        fac=float(maps.get("ao_strength",1))
        a=math_node("ADD",1-fac,math_node("MULTIPLY",channel(ao,0),fac))
        if color is None:
            color=mul_color(a,spec.get("base_color",[1,1,1]))
        else: color=mul_color(a,color)
    if color is not None:
        links.new(color,bsdf.inputs["Emission Color" if maps.get("unlit") else "Base Color"])
    for key,ch,socket in (("roughness",1,"Roughness"),("metallic",2,"Metallic")):
        n=tex(key)
        if n: links.new(math_node("MULTIPLY",channel(n,ch),float(spec.get(key,1))),bsdf.inputs[socket])
    e=tex("emissive")
    if e and not maps.get("unlit"):
        links.new(mul_color(e.outputs["Color"],spec.get("emission",[0,0,0])),bsdf.inputs["Emission Color"])
    n=tex("normal")
    if n:
        normal=nodes.new("ShaderNodeNormalMap");normal.uv_map="UVMap1" if maps.get("normal",{}).get("uv_set")==1 else "UVMap"
        ns=maps.get("normal_scale",[1,1])
        if ns[0]!=ns[1] or ns[0]<0:
            sep=nodes.new("ShaderNodeSeparateColor");links.new(n.outputs["Color"],sep.inputs[0])
            combine=nodes.new("ShaderNodeCombineColor")
            for j in (0,1):links.new(math_node("ADD",.5,math_node("MULTIPLY",math_node("SUBTRACT",sep.outputs[j],.5),float(ns[j]))),combine.inputs[j])
            links.new(sep.outputs[2],combine.inputs[2]);links.new(combine.outputs[0],normal.inputs["Color"])
            normal.inputs["Strength"].default_value=1
        else:
            normal.inputs["Strength"].default_value=float(ns[0]);links.new(n.outputs["Color"],normal.inputs["Color"])
        links.new(normal.outputs[0],bsdf.inputs["Normal"])
    if maps.get("transparent") or maps.get("alpha_test",0)>0:
        alpha=float(spec.get("alpha",1))
        if base: alpha=math_node("MULTIPLY",alpha,base.outputs["Alpha"])
        am=tex("alpha")
        if am: alpha=math_node("MULTIPLY",alpha,channel(am,1))
        if maps.get("alpha_test",0)>0: alpha=math_node("GREATER_THAN",alpha,float(maps["alpha_test"]))
        if not isinstance(alpha,(int,float)): links.new(alpha,bsdf.inputs["Alpha"])
    if maps.get("unlit"):
        # Pure emission: no specular lobe on MeshBasicMaterial.
        emit=nodes.new("ShaderNodeEmission")
        if color is not None: links.new(color,emit.inputs["Color"])
        else: emit.inputs["Color"].default_value=_rgba(spec.get("emission",[1,1,1]))
        if maps.get("transparent") or maps.get("alpha_test",0)>0:
            tr=nodes.new("ShaderNodeBsdfTransparent");mix=nodes.new("ShaderNodeMixShader")
            if isinstance(alpha,(int,float)): mix.inputs[0].default_value=alpha
            else: links.new(alpha,mix.inputs[0])
            links.new(tr.outputs[0],mix.inputs[1]);links.new(emit.outputs[0],mix.inputs[2]);links.new(mix.outputs[0],out_node.inputs["Surface"])
        else: links.new(emit.outputs[0],out_node.inputs["Surface"])


def _attach_procedural_nodes(
    nt: bpy.types.ShaderNodeTree,
    bsdf: bpy.types.Node,
    proc: Dict[str, Any],
    base_color: List[float],
    roughness: float,
    bump_strength: Optional[float] = None,
) -> None:
    nodes = nt.nodes
    links = nt.links
    proc_type = proc.get("type", "none")

    tex_coord = nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-900, 0)

    mapping = nodes.new("ShaderNodeMapping")
    mapping.location = (-700, 0)
    links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

    if proc_type == "noise":
        scale = float(proc.get("scale", 8.0))
        detail = float(proc.get("detail", 4.0))
        color2 = proc.get("color2", base_color)

        noise = nodes.new("ShaderNodeTexNoise")
        noise.location = (-450, 80)
        noise.inputs["Scale"].default_value = scale
        noise.inputs["Detail"].default_value = detail
        noise.inputs["Roughness"].default_value = 0.55
        links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

        mix = nodes.new("ShaderNodeMix")
        mix.location = (-160, 140)
        fac_in, col_a, col_b, res_out = _mix_rgba_sockets(mix)
        col_a.default_value = _rgba(base_color)
        col_b.default_value = _rgba(color2)
        noise_fac = _socket(noise.outputs, "Factor", "Fac")
        links.new(noise_fac, fac_in)
        links.new(res_out, bsdf.inputs["Base Color"])

        # The material's bump_strength overrides the texture's own (0: the grain stays in the colour only).
        strength = 0.14 if bump_strength is None else min(float(bump_strength), 1.0)
        if strength > 0.0:
            bump = nodes.new("ShaderNodeBump")
            bump.location = (-160, -140)
            bump.inputs["Strength"].default_value = strength
            bump.inputs["Distance"].default_value = 0.01
            links.new(noise_fac, bump.inputs["Height"])
            links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    elif proc_type == "grain":
        # Cells of 1/scale with a random value each (Cycles White Noise on the snapped coordinate): the base colour
        # times 1 + amount * (2 r - 1). Same statistics as NeoBlender's grain; the per-cell values differ.
        scale = float(proc.get("scale", 4000.0))
        amount = float(proc.get("amount", 0.05))
        coord = nodes.new("ShaderNodeTexCoord")
        mul = nodes.new("ShaderNodeVectorMath")
        mul.operation = "SCALE"
        mul.inputs["Scale"].default_value = scale
        links.new(coord.outputs["Object"], mul.inputs[0])
        snap = nodes.new("ShaderNodeVectorMath")
        snap.operation = "FLOOR"
        links.new(mul.outputs["Vector"], snap.inputs[0])
        white = nodes.new("ShaderNodeTexWhiteNoise")
        white.noise_dimensions = "3D"
        links.new(snap.outputs["Vector"], white.inputs["Vector"])
        fac = nodes.new("ShaderNodeMapRange")
        fac.inputs["To Min"].default_value = 1.0 - amount
        fac.inputs["To Max"].default_value = 1.0 + amount
        links.new(_socket(white.outputs, "Value"), fac.inputs["Value"])
        tint = nodes.new("ShaderNodeVectorMath")
        tint.operation = "SCALE"
        tint.inputs[0].default_value = tuple(base_color[:3])
        links.new(fac.outputs["Result"], tint.inputs["Scale"])
        links.new(tint.outputs["Vector"], bsdf.inputs["Base Color"])

    elif proc_type == "checker":
        scale = float(proc.get("scale", 2.0))
        color2 = proc.get("color2", [0.25, 0.25, 0.25])

        checker = nodes.new("ShaderNodeTexChecker")
        checker.location = (-420, 80)
        checker.inputs["Scale"].default_value = scale
        checker.inputs["Color1"].default_value = _rgba(base_color)
        checker.inputs["Color2"].default_value = _rgba(color2)
        links.new(mapping.outputs["Vector"], checker.inputs["Vector"])
        links.new(checker.outputs["Color"], bsdf.inputs["Base Color"])

        checker_fac = _socket(checker.outputs, "Factor", "Fac")
        bump = nodes.new("ShaderNodeBump")
        bump.location = (-160, -140)
        bump.inputs["Strength"].default_value = 0.04
        bump.inputs["Distance"].default_value = 0.004
        links.new(checker_fac, bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    elif proc_type == "wood_grain":
        scale = float(proc.get("scale", 5.0))
        ring_scale = float(proc.get("ring_scale", 12.0))
        color2 = proc.get("color2", [0.35, 0.20, 0.10])

        # Elongate along Z to simulate natural timber grain
        mapping.inputs["Scale"].default_value = (1.0, 1.0, 0.22)

        wave = nodes.new("ShaderNodeTexWave")
        wave.location = (-460, 100)
        wave.wave_type = "RINGS"
        wave.rings_direction = "Z"
        wave.wave_profile = "SIN"
        wave.inputs["Scale"].default_value = max(0.1, scale)
        wave.inputs["Distortion"].default_value = max(1.0, ring_scale * 0.45)
        wave.inputs["Detail"].default_value = 4.5
        wave.inputs["Detail Scale"].default_value = 2.0
        wave.inputs["Detail Roughness"].default_value = 0.55
        links.new(mapping.outputs["Vector"], wave.inputs["Vector"])

        wave_fac = _socket(wave.outputs, "Factor", "Fac")

        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.location = (-200, 180)
        ramp.color_ramp.elements[0].position = 0.2
        ramp.color_ramp.elements[0].color = _rgba(color2)
        ramp.color_ramp.elements[1].position = 0.8
        ramp.color_ramp.elements[1].color = _rgba(base_color)
        links.new(wave_fac, _socket(ramp.inputs, "Factor", "Fac"))
        links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

        # Subtle roughness variation along wood rings
        mr = nodes.new("ShaderNodeMapRange")
        mr.location = (-180, -40)
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = 1.0
        mr.inputs["To Min"].default_value = max(0.05, roughness - 0.10)
        mr.inputs["To Max"].default_value = min(0.98, roughness + 0.10)
        links.new(wave_fac, mr.inputs["Value"])
        links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

        bump = nodes.new("ShaderNodeBump")
        bump.location = (-160, -240)
        bump.inputs["Strength"].default_value = 0.10
        bump.inputs["Distance"].default_value = 0.005
        links.new(wave_fac, bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    elif proc_type == "marble":
        scale = float(proc.get("scale", 4.0))
        color2 = proc.get("color2", [0.55, 0.56, 0.60])

        wave = nodes.new("ShaderNodeTexWave")
        wave.location = (-460, 100)
        wave.wave_type = "BANDS"
        wave.bands_direction = "DIAGONAL"
        wave.wave_profile = "SIN"
        wave.inputs["Scale"].default_value = max(0.1, scale)
        wave.inputs["Distortion"].default_value = 8.5
        wave.inputs["Detail"].default_value = 6.0
        wave.inputs["Detail Scale"].default_value = 2.0
        wave.inputs["Detail Roughness"].default_value = 0.6
        links.new(mapping.outputs["Vector"], wave.inputs["Vector"])

        wave_fac = _socket(wave.outputs, "Factor", "Fac")

        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.location = (-200, 140)
        ramp.color_ramp.elements[0].position = 0.25
        ramp.color_ramp.elements[0].color = _rgba(base_color)
        ramp.color_ramp.elements[1].position = 0.85
        ramp.color_ramp.elements[1].color = _rgba(color2)
        links.new(wave_fac, _socket(ramp.inputs, "Factor", "Fac"))
        links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

        bump = nodes.new("ShaderNodeBump")
        bump.location = (-160, -140)
        bump.inputs["Strength"].default_value = 0.05
        bump.inputs["Distance"].default_value = 0.003
        links.new(wave_fac, bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    elif proc_type == "brushed_metal":
        scale = float(proc.get("scale", 40.0))
        strength = float(proc.get("strength", 0.12))

        # Anisotropic stretch along Y to create brushed metal micro-scratches
        mapping.inputs["Scale"].default_value = (scale, max(1.0, scale * 0.08), scale)

        noise = nodes.new("ShaderNodeTexNoise")
        noise.location = (-460, 40)
        noise.inputs["Scale"].default_value = 1.0
        noise.inputs["Detail"].default_value = 8.0
        noise.inputs["Roughness"].default_value = 0.65
        links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

        noise_fac = _socket(noise.outputs, "Factor", "Fac")

        # Modulate roughness subtly around base roughness
        mr = nodes.new("ShaderNodeMapRange")
        mr.location = (-180, 60)
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = 1.0
        delta = min(0.35, max(0.02, strength * 0.6))
        mr.inputs["To Min"].default_value = max(0.02, roughness - delta)
        mr.inputs["To Max"].default_value = min(0.95, roughness + delta)
        links.new(noise_fac, mr.inputs["Value"])
        links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

        # Subtle micro-groove normal bump
        bump = nodes.new("ShaderNodeBump")
        bump.location = (-160, -160)
        bump.inputs["Strength"].default_value = min(0.25, max(0.01, strength))
        bump.inputs["Distance"].default_value = 0.002
        links.new(noise_fac, bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


# ---------------------------------------------------------------------------
# World Environment
# ---------------------------------------------------------------------------


def _build_capture_compositor(scene, env):
    """Source depth fog and bloom replay in the Cycles compositor."""
    fog=env.get("raster_fog");bloom=env.get("bloom")
    if not fog and not bloom: return
    group=bpy.data.node_groups.new("NeoBlender Capture Compositor","CompositorNodeTree")
    scene.compositing_node_group=group
    group.interface.new_socket(name="Image",in_out="OUTPUT",socket_type="NodeSocketColor")
    nodes,links=group.nodes,group.links
    if fog: scene.view_layers[0].use_pass_z=True
    render=nodes.new("CompositorNodeRLayers"); image=render.outputs["Image"]
    def math(op,a,b=None):
        n=nodes.new("ShaderNodeMath");n.operation=op
        for i,v in enumerate((a,b)):
            if v is None: continue
            if isinstance(v,(int,float)):n.inputs[i].default_value=v
            else:links.new(v,n.inputs[i])
        return n.outputs[0]
    if fog:
        z=render.outputs["Depth"]
        if fog.get("density",0)>0:
            f=math("MULTIPLY",z,float(fog["density"]))
            fac=math("SUBTRACT",1.,math("EXPONENT",math("MULTIPLY",-1.,math("MULTIPLY",f,f))))
        else:
            t=math("MINIMUM",1.,math("MAXIMUM",0.,math("DIVIDE",math("SUBTRACT",z,float(fog["near"])),max(1.e-6,float(fog["far"])-float(fog["near"])))))
            fac=math("MULTIPLY",math("MULTIPLY",t,t),math("SUBTRACT",3.,math("MULTIPLY",2.,t)))
        fac=math("MULTIPLY",fac,math("LESS_THAN",z,1.e9))
        mix=nodes.new("ShaderNodeMix");mix.data_type="RGBA";links.new(fac,mix.inputs[0]);links.new(image,mix.inputs[6]);mix.inputs[7].default_value=_rgba(fog["color"]);image=mix.outputs[2]
    if bloom:
        glare=nodes.new("CompositorNodeGlare")
        glare.inputs["Type"].default_value="Fog Glow"
        glare.inputs["Threshold"].default_value=float(bloom["threshold"])
        glare.inputs["Strength"].default_value=float(bloom["strength"])
        glare.inputs["Size"].default_value=float(bloom["radius"])
        links.new(image,glare.inputs["Image"]);image=glare.outputs["Image"]
    out=nodes.new("NodeGroupOutput");links.new(image,out.inputs["Image"])


def _plume_volume(scene, env, box):
    """Use the exact cell-centered density samples of the native marcher."""
    import hashlib
    import openvdb
    from pathlib import Path

    grid_shape = (160, 104, 96)
    density = np.asarray(box["voxels"], dtype=np.uint8)
    data = density.reshape(grid_shape[::-1]).transpose(2, 1, 0)
    folder = Path(os.environ.get("NB_VOLUME_CACHE", ".neoblender-volumes")).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(density.tobytes())
    key.update(json.dumps([grid_shape, box["size"], box["center"]]).encode())
    path = folder / (key.hexdigest() + ".vdb")
    if not path.is_file():
        grid = openvdb.FloatGrid()
        grid.name = "density"
        grid.gridClass = openvdb.GridClass.FOG_VOLUME
        grid.copyFromArray(np.ascontiguousarray(data, dtype=np.float32) / 255.0)
        step = np.asarray(box["size"]) / grid_shape
        matrix = np.diag([*step, 1.0])
        matrix[3, :3] = box["center"] - step * (np.asarray(grid_shape) - 1) * 0.5
        grid.transform = openvdb.createLinearTransform(matrix=matrix.tolist())
        staging = path.with_suffix(f".{os.getpid()}.vdb")
        openvdb.write(str(staging), grids=[grid])
        staging.replace(path)
    volume = bpy.data.volumes.new("Advected smoke")
    volume.filepath = str(path)
    obj = bpy.data.objects.new("Advected smoke", volume)
    scene.collection.objects.link(obj)
    volume.grids.load()
    if "density" not in volume.grids:
        raise RuntimeError(f"Missing density in {path}")
    mat = bpy.data.materials.new("Smoke")
    volume.materials.append(mat)
    tree = _ensure_node_tree(mat)
    tree.nodes.clear()
    vol = tree.nodes.new("ShaderNodeVolumeScatter")
    vol.inputs["Color"].default_value = _rgba(env["fog_color"])
    vol.inputs["Anisotropy"].default_value = env.get("fog_anisotropy", 0)
    mul = tree.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = env["fog_density"]
    info = tree.nodes.new("ShaderNodeVolumeInfo")
    tree.links.new(info.outputs["Density"], mul.inputs[0])
    tree.links.new(mul.outputs[0], vol.inputs["Density"])
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(vol.outputs["Volume"], out.inputs["Volume"])


def _local_volume(scene, env, box):
    """Compile the bounded density field as a Cycles volume, without a surface."""
    if box.get("voxels"):
        return _plume_volume(scene, env, box)
    mesh = bpy.data.meshes.new("Fog domain")
    verts = [(x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4),
             (2, 6, 7, 3), (1, 3, 7, 5), (0, 4, 6, 2)]
    def geometry(boundary):
        positions = np.asarray(boundary["positions"])
        local = 2 * (positions - box["center"]) / box["size"]
        return local.tolist(), boundary["indices"]

    if box.get("boundary"):
        verts, faces = geometry(box["boundary"])
    liquid = box.get("liquid")
    if liquid:
        # Inward winding for the cavity displaces the outer fog.
        interfaces = liquid.get("interfaces") or {}
        if interfaces:
            wall, triangles = geometry(interfaces["shell"])
        else:
            offset = 2 * (np.asarray(liquid["shell_center"]) - box["center"]) / box["size"]
            scale = np.asarray(liquid["shell_size"]) / box["size"]
            wall = [tuple(offset + scale * pt) for pt in verts]
            triangles = faces
        count = len(verts)
        verts += wall
        faces += [tuple(i + count for i in reversed(face)) for face in triangles]
        sigma = max(liquid["scatter"])
        color = [c / sigma if sigma else 0 for c in liquid["scatter"]]
        _local_volume(scene, dict(fog_density=sigma, fog_color=color,
                                  fog_anisotropy=liquid["g"]),
                      dict(size=liquid["size"], center=liquid["center"],
                           smoke_scale=0, absorb=liquid["absorb"], boundary=interfaces.get("liquid")))
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new("Fog domain", mesh)
    scene.collection.objects.link(obj)
    obj.location = box["center"]
    obj.scale = [x * 0.5 for x in box["size"]]
    obj.display_type = 'WIRE'
    mat = bpy.data.materials.new("Fog medium")
    mesh.materials.append(mat)
    tree = _ensure_node_tree(mat)
    nodes = tree.nodes
    nodes.clear()
    vol = nodes.new("ShaderNodeVolumeScatter")
    vol.inputs["Color"].default_value = _rgba(env.get("fog_color", [0.85, 0.90, 0.96]))
    vol.inputs["Anisotropy"].default_value = env.get("fog_anisotropy", 0)
    density = env["fog_density"]
    vol.inputs["Density"].default_value = density
    out = nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    if box.get("absorb") and max(box["absorb"]) > 0:
        absorb = nodes.new("ShaderNodeVolumeAbsorption")
        strength = max(box["absorb"])
        absorb.inputs["Density"].default_value = strength
        absorb.inputs["Color"].default_value = _rgba([1 - v/strength for v in box["absorb"]])
        add = nodes.new("ShaderNodeAddShader")
        tree.links.new(vol.outputs["Volume"], add.inputs[0])
        tree.links.new(absorb.outputs["Volume"], add.inputs[1])
        tree.links.new(add.outputs[0], out.inputs["Volume"])
    freq = box["smoke_scale"]
    if freq <= 0:
        return

    def op(kind, a, b=None, *, vector=False, clamp=False):
        node = nodes.new("ShaderNodeVectorMath" if vector else "ShaderNodeMath")
        node.operation = kind
        if clamp:
            node.use_clamp = True
        for i, value in enumerate((a, b)):
            if isinstance(value, bpy.types.NodeSocket):
                tree.links.new(value, node.inputs[i])
            elif value is not None:
                node.inputs[i].default_value = value
        return node.outputs["Value"] if kind == "DOT_PRODUCT" else node.outputs[0]

    offset = op("SUBTRACT", nodes.new("ShaderNodeNewGeometry").outputs["Position"], box["center"], vector=True)
    q = op("MULTIPLY", offset, (freq,)*3, vector=True)
    phase = box["phase"]
    wave = None
    for axis, speed, warp in [((-5.1, 8.3, 6.4), 1, 0), ((4.7, 2.8, -4.3), -1, 0.48),
                              ((2.2, -1.7, 3.6), 0.7, 0.68), ((-0.85, 1.4, 0.8), -0.6, 0.92),
                              ((0.35, 0.32, 1.9), 1, 1.45)]:
        arg = op("ADD", op("DOT_PRODUCT", q, axis, vector=True), speed * phase)
        if wave is not None:
            arg = op("ADD", arg, op("MULTIPLY", warp, wave))
        wave = op("SINE", arg)
    wave = op("MULTIPLY", 0.5, op("ADD", wave, 1))
    size = op("MULTIPLY", offset, [2/x for x in box["size"]], vector=True)
    split = nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(op("ABSOLUTE", size, vector=True), split.inputs[0])
    x, y, z = split.outputs
    dist = op("MAXIMUM", op("MAXIMUM", x, y), z)
    edge = op("MULTIPLY", 3, op("SUBTRACT", 1, dist), clamp=True)
    rho = op("MULTIPLY", op("MULTIPLY", wave, wave), op("MULTIPLY", density, edge))
    tree.links.new(rho, vol.inputs["Density"])


def _build_environment(scene: bpy.types.Scene, env: Dict[str, Any]) -> None:
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("NeoBlenderWorld")
        scene.world = world

    nt = _ensure_node_tree(world)
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputWorld")
    out.location = (520, 0)

    bg = nodes.new("ShaderNodeBackground")
    bg.location = (260, 0)
    strength = float(env.get("strength", 1.0))
    bg_color = env.get("bg_color", [0.09, 0.10, 0.12])
    bg.inputs["Strength"].default_value = strength
    bg.inputs["Color"].default_value = _rgba(bg_color)
    links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Camera visibility is independent of the lighting environment.
    if env.get("camera_background") is not None or env.get("camera_background_map"):
        camera_bg = nodes.new("ShaderNodeBackground")
        camera_bg.inputs["Strength"].default_value = 1
        camera_bg.inputs["Color"].default_value = _rgba(env.get("camera_background",[0,0,0]))
        spec=env.get("camera_background_map")
        if spec and os.path.isfile(spec["path"]):
            tex=nodes.new("ShaderNodeTexImage");tex.image=bpy.data.images.load(spec["path"],check_existing=True)
            tex.extension="EXTEND"
            coords=nodes.new("ShaderNodeTexCoord")
            links.new(coords.outputs["Window"],tex.inputs["Vector"])
            links.new(tex.outputs["Color"],camera_bg.inputs["Color"])
        lightpath = nodes.new("ShaderNodeLightPath")
        mix=nodes.new("ShaderNodeMixShader")
        links.new(lightpath.outputs["Is Camera Ray"],mix.inputs[0])
        links.new(bg.outputs[0],mix.inputs[1]);links.new(camera_bg.outputs[0],mix.inputs[2])
        links.new(mix.outputs[0],out.inputs["Surface"])

    # Homogeneous world volume scattering (matches NeoBlender's volumetric path tracer)
    fog_density = float(env.get("fog_density", 0.0))
    if env.get("fog_box") and (fog_density > 0.0 or env["fog_box"].get("liquid")):
        _local_volume(scene, env, env["fog_box"])
    elif fog_density > 0.0:
        vol = nodes.new("ShaderNodeVolumeScatter")
        vol.location = (260, -180)
        fog_color = env.get("fog_color", [0.85, 0.90, 0.96])
        fog_g = max(-0.95, min(0.95, float(env.get("fog_anisotropy", 0.0))))
        vol.inputs["Color"].default_value = _rgba(fog_color)
        vol.inputs["Density"].default_value = fog_density
        vol.inputs["Anisotropy"].default_value = fog_g
        links.new(vol.outputs["Volume"], out.inputs["Volume"])

    hdri_path = env.get("hdri_path")
    if hdri_path and os.path.isfile(hdri_path):
        # Equirectangular world map. NeoBlender bakes its analytic presets into exactly this image, so the
        # .blend and NeoBlender's path tracer light the scene identically. The default vector input is the
        # world ray direction (Cycles equirect convention); the image is packed so the .blend is portable.
        env_tex = nodes.new("ShaderNodeTexEnvironment")
        env_tex.location = (-80, 0)
        img = bpy.data.images.load(hdri_path, check_existing=True)
        try:
            img.colorspace_settings.name = "Linear Rec.709"
        except Exception:
            pass
        try:
            if img.packed_file is None:
                img.pack()
        except Exception:
            pass
        env_tex.image = img
        env_tex.interpolation = "Linear"
        env_tex.projection = "EQUIRECTANGULAR"
        rot_z = float(env.get("hdri_rotation_deg", 0.0))
        if rot_z:
            # NeoBlender's env(rotation=) is exactly this Mapping node on the world vector.
            coord = nodes.new("ShaderNodeTexCoord")
            coord.location = (-480, 0)
            mapping = nodes.new("ShaderNodeMapping")
            mapping.location = (-280, 0)
            mapping.vector_type = "POINT"
            mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(rot_z))
            links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
            links.new(mapping.outputs["Vector"], env_tex.inputs["Vector"])
        links.new(env_tex.outputs["Color"], bg.inputs["Color"])
        return

    preset = env.get("preset", "studio_softbox")
    if preset == "solid":
        return

    tex_coord = nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-840, 0)
    sep = nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-640, 0)
    links.new(tex_coord.outputs["Generated"], sep.inputs["Vector"])

    # World Generated coordinates are ray directions in [-1, 1]; remap Z to [0, 1]
    remap = nodes.new("ShaderNodeMapRange")
    remap.location = (-420, 0)
    remap.inputs["From Min"].default_value = -1.0
    remap.inputs["From Max"].default_value = 1.0
    remap.inputs["To Min"].default_value = 0.0
    remap.inputs["To Max"].default_value = 1.0
    links.new(sep.outputs["Z"], remap.inputs["Value"])

    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.location = (-160, 0)
    cr = ramp.color_ramp
    links.new(remap.outputs["Result"], _socket(ramp.inputs, "Factor", "Fac"))
    links.new(ramp.outputs["Color"], bg.inputs["Color"])

    if preset == "studio_softbox":
        # Ground bounce -> neutral studio horizon -> bright overhead softbox
        cr.elements[0].position = 0.0
        cr.elements[0].color = (0.06, 0.065, 0.075, 1.0)
        cr.elements[1].position = 0.48
        cr.elements[1].color = (0.20, 0.22, 0.26, 1.0)
        e2 = cr.elements.new(0.68)
        e2.color = (0.58, 0.62, 0.68, 1.0)
        e3 = cr.elements.new(0.88)
        e3.color = (1.15, 1.13, 1.10, 1.0)
    elif preset == "overcast":
        cr.elements[0].position = 0.0
        cr.elements[0].color = (0.22, 0.24, 0.27, 1.0)
        cr.elements[1].position = 0.50
        cr.elements[1].color = (0.64, 0.68, 0.74, 1.0)
        e2 = cr.elements.new(0.90)
        e2.color = (0.85, 0.89, 0.94, 1.0)
    elif preset == "sunset":
        cr.elements[0].position = 0.0
        cr.elements[0].color = (0.06, 0.04, 0.06, 1.0)
        cr.elements[1].position = 0.46
        cr.elements[1].color = (0.98, 0.36, 0.12, 1.0)
        e2 = cr.elements.new(0.62)
        e2.color = (0.92, 0.58, 0.36, 1.0)
        e3 = cr.elements.new(0.86)
        e3.color = (0.10, 0.15, 0.36, 1.0)
    elif preset == "night_neon":
        cr.elements[0].position = 0.0
        cr.elements[0].color = (0.01, 0.012, 0.025, 1.0)
        cr.elements[1].position = 0.47
        cr.elements[1].color = (0.04, 0.42, 0.64, 1.0)
        e2 = cr.elements.new(0.55)
        e2.color = (0.52, 0.08, 0.40, 1.0)
        e3 = cr.elements.new(0.75)
        e3.color = (0.018, 0.016, 0.045, 1.0)
    elif preset == "dark_studio":
        cr.elements[0].position = 0.0
        cr.elements[0].color = (0.02, 0.022, 0.028, 1.0)
        cr.elements[1].position = 0.55
        cr.elements[1].color = _rgba(bg_color)
        e2 = cr.elements.new(0.92)
        e2.color = (0.18, 0.20, 0.25, 1.0)


# ---------------------------------------------------------------------------
# Lights & Cameras
# ---------------------------------------------------------------------------


def _build_light(scene: bpy.types.Scene, spec: Dict[str, Any]) -> bpy.types.Object:
    light_id = spec.get("id", "Light")
    kind = spec.get("kind") or {}
    ltype = kind.get("type", "area")
    color = spec.get("color", [1.0, 1.0, 1.0])
    energy = float(spec.get("energy", 100.0))

    col = _get_or_create_collection(scene, "Lights")

    if ltype == "sun":
        ldata = bpy.data.lights.new(name=light_id, type="SUN")
        ldata.angle = math.radians(float(kind.get("angle_deg", 0.53)))
        lobj = bpy.data.objects.new(name=light_id, object_data=ldata)
        lobj.rotation_mode = "XYZ"
        lobj.rotation_euler = _direction_to_euler(kind.get("direction", [0.3, 0.3, -1.0]))
    elif ltype == "area":
        ldata = bpy.data.lights.new(name=light_id, type="AREA")
        ldata.shape = "RECTANGLE"
        size = kind.get("size", [2.0, 2.0])
        ldata.size = float(size[0])
        ldata.size_y = float(size[1])
        lobj = bpy.data.objects.new(name=light_id, object_data=ldata)
        pos = kind.get("position", [4.0, -4.0, 5.0])
        tgt = kind.get("target", [0.0, 0.0, 0.0])
        lobj.location = (float(pos[0]), float(pos[1]), float(pos[2]))
        lobj.rotation_mode = "XYZ"
        lobj.rotation_euler = _look_at_euler(pos, tgt)
    elif ltype == "point":
        ldata = bpy.data.lights.new(name=light_id, type="POINT")
        ldata.shadow_soft_size = float(kind.get("radius", 0.1))
        lobj = bpy.data.objects.new(name=light_id, object_data=ldata)
        pos = kind.get("position", [0.0, 0.0, 3.0])
        lobj.location = (float(pos[0]), float(pos[1]), float(pos[2]))
    elif ltype == "spot":
        ldata = bpy.data.lights.new(name=light_id, type="SPOT")
        ldata.spot_size = math.radians(float(kind.get("spot_deg", 45.0)))
        ldata.spot_blend = float(kind.get("blend", 0.15))
        lobj = bpy.data.objects.new(name=light_id, object_data=ldata)
        pos = kind.get("position", [3.0, -3.0, 4.0])
        tgt = kind.get("target", [0.0, 0.0, 0.0])
        lobj.location = (float(pos[0]), float(pos[1]), float(pos[2]))
        lobj.rotation_mode = "XYZ"
        lobj.rotation_euler = _look_at_euler(pos, tgt)
    else:
        ldata = bpy.data.lights.new(name=light_id, type="POINT")
        lobj = bpy.data.objects.new(name=light_id, object_data=ldata)

    ldata.color = (float(color[0]), float(color[1]), float(color[2]))
    ldata.energy = energy
    col.objects.link(lobj)
    return lobj


def _compute_world_bounds(objs: List[bpy.types.Object]) -> Optional[Tuple[Vector, Vector]]:
    bmin = Vector((float("inf"), float("inf"), float("inf")))
    bmax = Vector((float("-inf"), float("-inf"), float("-inf")))
    found = False
    for obj in objs:
        if obj.type != "MESH" or obj.hide_render:
            continue
        mw = obj.matrix_world
        for corner in obj.bound_box:
            wp = mw @ Vector(corner)
            bmin.x = min(bmin.x, wp.x)
            bmin.y = min(bmin.y, wp.y)
            bmin.z = min(bmin.z, wp.z)
            bmax.x = max(bmax.x, wp.x)
            bmax.y = max(bmax.y, wp.y)
            bmax.z = max(bmax.z, wp.z)
            found = True
    return (bmin, bmax) if found else None


def _set_aperture(scene: bpy.types.Scene, data: bpy.types.Camera, fstop: float) -> None:
    """Match the physical lens radius when one Blender unit is not a metre."""
    # Cycles derives the aperture in Blender units from lens_mm / 1000.
    # Changing the scene's display units does not rescale that radius.
    # Keep the authored focal length and sensor untouched (same framing).
    scale = scene.unit_settings.scale_length
    data.dof.aperture_fstop = max(0.1, fstop) * scale
    if scale != 1.0:
        data["neoblender_aperture_scale"] = scale


def _build_camera(
    scene: bpy.types.Scene,
    spec: Dict[str, Any],
    mesh_objects: Dict[str, bpy.types.Object],
    world_bounds: Optional[Tuple[Vector, Vector]] = None,
    animate_dof: bool = False,
) -> bpy.types.Object:
    cam_id = spec.get("id", "main")
    cdata = bpy.data.cameras.new(name=cam_id)
    cdata.lens = float(spec.get("lens_mm", 50.0))
    cdata.sensor_width = float(spec.get("sensor_width_mm", 36.0))
    # NeoBlender defines the field of view along the image width for every aspect ratio.
    cdata.sensor_fit = "HORIZONTAL"
    cdata.clip_start = 0.01
    cdata.clip_end = 1000.0

    pos = list(spec.get("position", [4.0, -4.0, 3.0]))
    tgt = list(spec.get("target", [0.0, 0.0, 0.5]))
    up = list(spec.get("up", [0.0, 0.0, 1.0]))

    auto_frame = spec.get("auto_frame")
    if auto_frame:
        target_ids = auto_frame.get("target_ids") or []
        objs = (
            [mesh_objects[i] for i in target_ids if i in mesh_objects]
            if target_ids
            else list(mesh_objects.values())
        )
        bounds = _compute_world_bounds(objs)
        if bounds is not None:
            bmin, bmax = bounds
            center = (bmin + bmax) * 0.5
            radius = max(0.05, (bmax - bmin).length * 0.5)
            fov = 2.0 * math.atan(cdata.sensor_width / (2.0 * max(1.0, cdata.lens)))
            fill = max(0.1, min(0.95, float(auto_frame.get("fill", 0.7))))
            dist = radius / (math.sin(fov * 0.5) * fill)
            az = math.radians(float(auto_frame.get("azimuth_deg", 35.0)))
            el = math.radians(float(auto_frame.get("elevation_deg", 25.0)))
            offset = Vector(
                (
                    dist * math.cos(el) * math.sin(az),
                    -dist * math.cos(el) * math.cos(az),
                    dist * math.sin(el),
                )
            )
            tgt = [center.x, center.y, center.z]
            eye = center + offset
            pos = [eye.x, eye.y, eye.z]

    # Keep the original near/far defaults for ordinary-size scenes. Large
    # scenes (e.g. imported point clouds viewed thousands of units away) must
    # not disappear in Cycles merely because Blender's camera clips at 1000.
    # A caller supplying explicit clipping metadata takes precedence.
    near = float(spec.get("clip_start", 0.01))
    cdata.clip_start = near if math.isfinite(near) and near > 0.0 else 0.01
    far = spec.get("clip_end")
    if far is not None and math.isfinite(float(far)) and float(far) > cdata.clip_start:
        cdata.clip_end = float(far)
    elif world_bounds is not None:
        lo, hi = world_bounds
        eye = Vector(pos)
        delta = Vector(tuple(max(abs(eye[i] - lo[i]), abs(eye[i] - hi[i])) for i in range(3)))
        cdata.clip_end = max(1000.0, 1.05 * delta.length)

    cobj = bpy.data.objects.new(name=cam_id, object_data=cdata)
    cobj.location = (float(pos[0]), float(pos[1]), float(pos[2]))
    cobj.rotation_mode = "XYZ"
    cobj.rotation_euler = _look_at_euler(pos, tgt, up)

    dof_fstop = spec.get("dof_fstop")
    if dof_fstop is not None or animate_dof:
        cdata.dof.use_dof = True
        if dof_fstop is not None:
            _set_aperture(scene, cdata, float(dof_fstop))
        focus_dist = spec.get("dof_focus_dist")
        if focus_dist is None:
            focus_dist = (Vector(tgt) - Vector(pos)).length
        # Keep positive macro focus distances in the scene's own units.
        cdata.dof.focus_distance = max(1e-6 / scene.unit_settings.scale_length, float(focus_dist))

    col = _get_or_create_collection(scene, "Cameras")
    col.objects.link(cobj)
    return cobj


# ---------------------------------------------------------------------------
# Rigs & Skinning
# ---------------------------------------------------------------------------


def _build_rig(scene: bpy.types.Scene, rig_id: str, spec: Dict[str, Any], baked: bool = False) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new(name=rig_id)
    arm_obj = bpy.data.objects.new(name=rig_id, object_data=arm_data)
    col = _get_or_create_collection(scene, "Rigs")
    col.objects.link(arm_obj)

    origin = spec.get("origin")
    if origin:
        _apply_transform(arm_obj, origin)
    # Native bone deltas are rigid in world space. Conjugating a rotation by a
    # non-uniformly scaled armature would introduce shear, which Blender pose
    # TRS keys cannot represent. Bake that scale into the rest skeleton instead.
    rest_to_arm = Matrix.Identity(4)
    scales = [abs(float(v)) for v in (origin or {}).get("scale", (1, 1, 1))]
    if baked and (min(scales) <= 1e-8 or max(scales) - min(scales) > 1e-6 * max(scales)):
        bpy.context.view_layer.update()
        rest_to_arm = arm_obj.matrix_world.copy()
        arm_obj.matrix_world = Matrix.Identity(4)

    bones_spec = spec.get("bones") or []
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        edit_bones = arm_data.edit_bones
        created: Dict[str, bpy.types.EditBone] = {}
        for b in bones_spec:
            bname = b["name"]
            eb = edit_bones.new(bname)
            head = rest_to_arm @ Vector(b["head"])
            tail = rest_to_arm @ Vector(b["tail"])
            if (tail - head).length < 1e-6:
                tail = head + Vector((0.0, 0.0, 0.05))
            eb.head = head
            eb.tail = tail
            eb.roll = math.radians(float(b.get("roll_deg", 0.0)))
            created[bname] = eb

        for b in bones_spec:
            parent_name = b.get("parent")
            if parent_name and parent_name in created:
                eb = created[b["name"]]
                peb = created[parent_name]
                eb.parent = peb
                if not baked and (eb.head - peb.tail).length < 1e-4:
                    eb.use_connect = True
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    # Configure Euler XYZ on PoseBones for deterministic Euler keyframing
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "XYZ"

    return arm_obj


def _attach_object_to_rig(
    obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    rig_spec: Dict[str, Any],
    mesh_spec: Dict[str, Any],
    bone_name: Optional[str],
) -> None:
    if bone_name is not None:
        # Rigid bone attachment preserving exact rest-pose world transform
        pb = arm_obj.pose.bones.get(bone_name)
        if pb is None:
            return
        obj.parent = arm_obj
        obj.parent_type = "BONE"
        obj.parent_bone = bone_name
        bone_tail_local = pb.matrix @ Matrix.Translation((0.0, pb.length, 0.0))
        parent_world = arm_obj.matrix_world @ bone_tail_local
        obj.matrix_parent_inverse = parent_world.inverted()
        return

    # Smooth skinning: Armature modifier + vertex groups
    obj.parent = arm_obj
    obj.matrix_parent_inverse = arm_obj.matrix_world.inverted()

    mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj

    bones_spec = rig_spec.get("bones") or []
    vgroups = [obj.vertex_groups.new(name=b["name"]) for b in bones_spec]
    if not vgroups or obj.type != "MESH":
        return

    mesh = obj.data
    n_verts = len(mesh.vertices)
    skin_joints = mesh_spec.get("skin_joints") or []
    skin_weights = mesh_spec.get("skin_weights") or []

    if len(skin_joints) == n_verts and len(skin_weights) == n_verts and n_verts > 0:
        for v_idx in range(n_verts):
            joints = skin_joints[v_idx]
            weights = skin_weights[v_idx]
            for j, w in zip(joints, weights):
                wf = float(w)
                ji = int(j)
                if wf > 1e-6 and 0 <= ji < len(vgroups):
                    vgroups[ji].add([v_idx], wf, "REPLACE")
    else:
        # Smooth inverse-distance falloff weights to bone segments in rig space
        arm_inv = arm_obj.matrix_world.inverted()
        obj_to_arm = arm_inv @ obj.matrix_world
        segs = [(arm_obj.data.bones[b["name"]].head_local, arm_obj.data.bones[b["name"]].tail_local)
                for b in bones_spec]

        for v in mesh.vertices:
            p = obj_to_arm @ v.co
            scored: List[Tuple[float, int]] = []
            for bi, (a, b_pt) in enumerate(segs):
                d = _point_to_segment_distance(p, a, b_pt)
                w = 1.0 / ((d + 0.02) ** 3)
                scored.append((w, bi))
            scored.sort(key=lambda item: item[0], reverse=True)
            top = scored[:4]
            total = sum(w for w, _ in top)
            if total > 1e-12:
                for w, bi in top:
                    vgroups[bi].add([v.index], w / total, "REPLACE")


# ---------------------------------------------------------------------------
# Animations (Blender 5.3 Layered Action Slots / Channelbags + IK)
# ---------------------------------------------------------------------------


def _get_fcurves(anim_data: Optional[bpy.types.AnimData]) -> List[bpy.types.FCurve]:
    """Retrieve F-Curves for an ID's assigned action across Blender 5.x (channelbags) and 4.x."""
    if anim_data is None or anim_data.action is None:
        return []
    action = anim_data.action
    # Blender 5.0+ layered Action API
    if _anim_utils is not None and hasattr(_anim_utils, "animdata_get_channelbag_for_assigned_slot"):
        cb = _anim_utils.animdata_get_channelbag_for_assigned_slot(anim_data)
        if cb is not None:
            return list(cb.fcurves)
    if hasattr(action, "layers"):
        out: List[bpy.types.FCurve] = []
        for layer in action.layers:
            for strip in layer.strips:
                if hasattr(strip, "channelbags"):
                    for cb in strip.channelbags:
                        out.extend(cb.fcurves)
        return out
    # Legacy Blender 4.x fallback
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    return []


def _apply_easing_to_fcurves(
    anim_data: Optional[bpy.types.AnimData],
    data_path: str,
    keyframes: List[Dict[str, Any]],
) -> None:
    """Apply NeoBlender Easing types onto Blender F-Curve keyframe points."""
    fcurves = [fc for fc in _get_fcurves(anim_data) if fc.data_path == data_path]
    if not fcurves:
        return

    kf_by_frame = [(float(k["frame"]), k.get("easing") or {"type": "cubic_in_out"}) for k in keyframes]

    for fc in fcurves:
        pts = fc.keyframe_points
        n_pts = len(pts)
        for idx, kp in enumerate(pts):
            # Match keyframe metadata by closest frame
            easing = {"type": "cubic_in_out"}
            kp_frame = float(kp.co.x)
            for f_val, e_val in kf_by_frame:
                if abs(f_val - kp_frame) < 1e-3:
                    easing = e_val
                    break

            etype = easing.get("type", "cubic_in_out")
            if etype == "linear":
                kp.interpolation = "LINEAR"
            elif etype == "step":
                kp.interpolation = "CONSTANT"
            elif etype == "ease_in":
                kp.interpolation = "QUAD"
                kp.easing = "EASE_IN"
            elif etype == "ease_out":
                kp.interpolation = "QUAD"
                kp.easing = "EASE_OUT"
            elif etype == "ease_in_out":
                kp.interpolation = "BEZIER"
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"
            elif etype == "cubic_in_out":
                kp.interpolation = "CUBIC"
                kp.easing = "EASE_IN_OUT"
            elif etype == "bounce":
                kp.interpolation = "BOUNCE"
                kp.easing = "EASE_OUT"
            elif etype == "spring":
                kp.interpolation = "ELASTIC"
                kp.easing = "EASE_OUT"
            elif etype == "bezier":
                kp.interpolation = "BEZIER"
                if idx + 1 < n_pts:
                    nxt = pts[idx + 1]
                    dt = nxt.co.x - kp.co.x
                    dy = nxt.co.y - kp.co.y
                    x1 = float(easing.get("x1", 0.42))
                    y1 = float(easing.get("y1", 0.0))
                    x2 = float(easing.get("x2", 0.58))
                    y2 = float(easing.get("y2", 1.0))
                    kp.handle_right_type = "FREE"
                    kp.handle_right = (kp.co.x + dt * x1, kp.co.y + dy * y1)
                    nxt.handle_left_type = "FREE"
                    nxt.handle_left = (kp.co.x + dt * x2, kp.co.y + dy * y2)
                else:
                    kp.handle_left_type = "AUTO_CLAMPED"
                    kp.handle_right_type = "AUTO_CLAMPED"
            else:
                kp.interpolation = "BEZIER"
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"

        fc.update()


def _ensure_camera_target_empty(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    cam_specs: Dict[str, Dict[str, Any]],
    cache: Dict[str, bpy.types.Object],
) -> bpy.types.Object:
    key = cam_obj.name
    if key in cache:
        return cache[key]
    target_name = f"{cam_obj.name}_target"
    empty = bpy.data.objects.new(name=target_name, object_data=None)
    empty.empty_display_type = "PLAIN_AXES"
    empty.empty_display_size = 0.2
    spec = cam_specs.get(cam_obj.name) or {}
    tgt = spec.get("target", [0.0, 0.0, 0.0])
    empty.location = (float(tgt[0]), float(tgt[1]), float(tgt[2]))
    col = _get_or_create_collection(scene, "Cameras")
    col.objects.link(empty)

    con = cam_obj.constraints.new(type="TRACK_TO")
    con.target = empty
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"

    cache[key] = empty
    return empty


def _build_animations(
    scene: bpy.types.Scene,
    animations: List[Dict[str, Any]],
    objects_by_id: Dict[str, bpy.types.Object],
    cameras_by_id: Dict[str, bpy.types.Object],
    camera_specs: Dict[str, Dict[str, Any]],
    rigs_by_id: Dict[str, bpy.types.Object],
    baked_rigs: Dict[str, Any],
    ik_poles: Optional[Dict[Tuple[str, str], Tuple[Any, float]]] = None,
) -> None:
    cam_targets: Dict[str, bpy.types.Object] = {}
    ik_empties: Dict[Tuple[str, str], bpy.types.Object] = {}

    for track in animations:
        target_id = track.get("target_id", "")
        channel = track.get("channel") or {}
        kind = channel.get("kind", "")
        keyframes = track.get("keyframes") or []
        if not keyframes:
            continue

        # Sort keyframes ascending by frame
        keyframes = sorted(keyframes, key=lambda k: float(k["frame"]))

        if target_id in baked_rigs and target_id not in objects_by_id and kind in ("translation", "rotation_deg", "scale"):
            continue

        if kind == "translation":
            obj = objects_by_id.get(target_id) or rigs_by_id.get(target_id) or cameras_by_id.get(target_id)
            if obj is None:
                continue
            for kf in keyframes:
                v = kf["value"]
                obj.location = (float(v[0]), float(v[1]), float(v[2]))
                obj.keyframe_insert(data_path="location", frame=float(kf["frame"]))
            _apply_easing_to_fcurves(obj.animation_data, "location", keyframes)

        elif kind == "rotation_deg":
            obj = objects_by_id.get(target_id) or rigs_by_id.get(target_id) or cameras_by_id.get(target_id)
            if obj is None:
                continue
            obj.rotation_mode = "XYZ"
            for kf in keyframes:
                v = kf["value"]
                obj.rotation_euler = Euler(
                    (math.radians(float(v[0])), math.radians(float(v[1])), math.radians(float(v[2]))),
                    "XYZ",
                )
                obj.keyframe_insert(data_path="rotation_euler", frame=float(kf["frame"]))
            _apply_easing_to_fcurves(obj.animation_data, "rotation_euler", keyframes)

        elif kind == "scale":
            obj = objects_by_id.get(target_id) or rigs_by_id.get(target_id)
            if obj is None:
                continue
            for kf in keyframes:
                v = kf["value"]
                obj.scale = (float(v[0]), float(v[1]), float(v[2]))
                obj.keyframe_insert(data_path="scale", frame=float(kf["frame"]))
            _apply_easing_to_fcurves(obj.animation_data, "scale", keyframes)

        elif kind in ("camera_lens", "camera_focus", "camera_fstop"):
            cam_obj = cameras_by_id.get(target_id)
            if cam_obj is None:
                continue
            data = cam_obj.data
            path = {
                "camera_lens": "lens",
                "camera_focus": "dof.focus_distance",
                "camera_fstop": "dof.aperture_fstop",
            }[kind]
            for kf in keyframes:
                value = float(kf["value"][0])
                if kind == "camera_lens":
                    data.lens = value
                elif kind == "camera_focus":
                    data.dof.focus_distance = max(1e-6 / scene.unit_settings.scale_length, value)
                else:
                    data.dof.use_dof = True
                    _set_aperture(scene, data, value)
                data.keyframe_insert(data_path=path, frame=float(kf["frame"]))
            _apply_easing_to_fcurves(data.animation_data, path, keyframes)

        elif kind == "camera_pos":
            cam_obj = cameras_by_id.get(target_id) or scene.camera
            if cam_obj is None:
                continue
            # Ensure camera stays aimed at its target as it moves
            _ensure_camera_target_empty(scene, cam_obj, camera_specs, cam_targets)
            for kf in keyframes:
                v = kf["value"]
                cam_obj.location = (float(v[0]), float(v[1]), float(v[2]))
                cam_obj.keyframe_insert(data_path="location", frame=float(kf["frame"]))
            _apply_easing_to_fcurves(cam_obj.animation_data, "location", keyframes)

        elif kind == "camera_target":
            cam_obj = cameras_by_id.get(target_id) or scene.camera
            if cam_obj is None:
                continue
            tgt_empty = _ensure_camera_target_empty(scene, cam_obj, camera_specs, cam_targets)
            for kf in keyframes:
                v = kf["value"]
                tgt_empty.location = (float(v[0]), float(v[1]), float(v[2]))
                tgt_empty.keyframe_insert(data_path="location", frame=float(kf["frame"]))
            _apply_easing_to_fcurves(tgt_empty.animation_data, "location", keyframes)

        elif kind == "bone_rot_deg":
            if target_id in baked_rigs:
                continue
            arm_obj = rigs_by_id.get(target_id)
            bone_name = channel.get("bone", "")
            if arm_obj is None or bone_name not in arm_obj.pose.bones:
                continue
            pb = arm_obj.pose.bones[bone_name]
            pb.rotation_mode = "XYZ"
            dpath = f'pose.bones["{bone_name}"].rotation_euler'
            for kf in keyframes:
                v = kf["value"]
                pb.rotation_euler = Euler(
                    (math.radians(float(v[0])), math.radians(float(v[1])), math.radians(float(v[2]))),
                    "XYZ",
                )
                pb.keyframe_insert(data_path="rotation_euler", frame=float(kf["frame"]))
            _apply_easing_to_fcurves(arm_obj.animation_data, dpath, keyframes)

        elif kind == "ik_target":
            arm_obj = rigs_by_id.get(target_id)
            tip_bone = channel.get("tip_bone", "")
            if arm_obj is None or tip_bone not in arm_obj.pose.bones:
                continue
            pb = arm_obj.pose.bones[tip_bone]
            ik_key = (target_id, tip_bone)
            ik_empty = ik_empties.get(ik_key)
            if ik_empty is None:
                ik_name = f"{target_id}_{tip_bone}_ik_target"
                ik_empty = bpy.data.objects.new(name=ik_name, object_data=None)
                ik_empty.empty_display_type = "SPHERE"
                ik_empty.empty_display_size = 0.08
                first_v = keyframes[0]["value"]
                ik_empty.location = (float(first_v[0]), float(first_v[1]), float(first_v[2]))
                col = _get_or_create_collection(scene, "Rigs")
                col.objects.link(ik_empty)

                con = pb.constraints.new(type="IK")
                con.name = f"IK_{tip_bone}"
                con.target = ik_empty
                # Same chain length as NeoBlender's solver: ik(..., chain=N), 0 (default) = whole chain.
                con.chain_count = max(0, int(channel.get("chain", 0)))
                pole = (ik_poles or {}).get(ik_key)
                if pole is not None:
                    # NeoBlender's pole: Blender pole target + the pole angle its solver used.
                    pole_empty = bpy.data.objects.new(name=f"{target_id}_{tip_bone}_ik_pole", object_data=None)
                    pole_empty.empty_display_type = "PLAIN_AXES"
                    pole_empty.empty_display_size = 0.08
                    pole_empty.location = tuple(float(v) for v in pole[0])
                    _get_or_create_collection(scene, "Rigs").objects.link(pole_empty)
                    con.pole_target = pole_empty
                    con.pole_angle = float(pole[1])
                # Keep editable source targets, but never solve IK twice.
                con.mute = target_id in baked_rigs
                ik_empties[ik_key] = ik_empty

            for kf in keyframes:
                v = kf["value"]
                ik_empty.location = (float(v[0]), float(v[1]), float(v[2]))
                ik_empty.keyframe_insert(data_path="location", frame=float(kf["frame"]))
            _apply_easing_to_fcurves(ik_empty.animation_data, "location", keyframes)



def _bake_native_rig_poses(
    rigs_by_id: Dict[str, bpy.types.Object], baked_rigs: Dict[str, Any]
) -> None:
    """Turn native per-frame world deltas into editable Blender local pose keys."""
    for rig_id, frames in baked_rigs.items():
        arm = rigs_by_id[rig_id]
        arm_world = arm.matrix_world.copy()
        arm_inv = arm_world.inverted()
        prev_q = {}
        for sample in frames:
            # Native matrices are column-major. Blender pose matrices are armature-local.
            desired = {
                name: arm_inv @ Matrix(delta["cols"]).transposed() @ arm_world
                @ arm.pose.bones[name].bone.matrix_local
                for name, delta in sample["bones"].items()
            }
            for name, pose in desired.items():
                pb = arm.pose.bones[name]
                args = {}
                if pb.parent:
                    args["parent_matrix"] = desired[pb.parent.name]
                    args["parent_matrix_local"] = pb.parent.bone.matrix_local
                basis = pb.bone.convert_local_to_pose(
                    pose, pb.bone.matrix_local, invert=True, **args
                )
                loc, quat, scale = basis.decompose()
                if name in prev_q and prev_q[name].dot(quat) < 0:
                    quat.negate()
                prev_q[name] = quat.copy()
                pb.rotation_mode = "QUATERNION"
                pb.location, pb.rotation_quaternion, pb.scale = loc, quat, scale
                for path in ("location", "rotation_quaternion", "scale"):
                    pb.keyframe_insert(data_path=path, frame=sample["frame"], group=name)
        for fc in _get_fcurves(arm.animation_data):
            if fc.data_path.startswith('pose.bones['):
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"


# ---------------------------------------------------------------------------
# Main Scene Compiler Entrypoint
# ---------------------------------------------------------------------------


def compile_scene(
    scene_dict: Dict[str, Any],
    out_blend: Optional[str] = None,
) -> Dict[str, Any]:
    """Compile an neoblender_ir::Scene dict into native Blender 5.3 datablocks."""
    t0 = time.perf_counter()
    phases: Dict[str, float] = {}
    t_prev = [t0]

    def _lap(name: str) -> None:
        now = time.perf_counter()
        phases[name] = round((now - t_prev[0]) * 1000.0, 2)
        t_prev[0] = now

    external_blends = scene_dict.get("external_blends") or []
    if external_blends:
        first = external_blends[0]
        if not os.path.isfile(first):
            raise FileNotFoundError(f"External base .blend not found: {first}")
        bpy.ops.wm.open_mainfile(filepath=first)
        # Append any additional external .blend files
        for extra_path in external_blends[1:]:
            if os.path.isfile(extra_path):
                with bpy.data.libraries.load(extra_path, link=False) as (data_from, data_to):
                    data_to.objects = list(data_from.objects)
                for obj in data_to.objects:
                    if obj is not None and obj.name not in bpy.context.scene.collection.objects:
                        bpy.context.scene.collection.objects.link(obj)
    else:
        # Same empty factory scene as read_factory_settings(use_empty=True), without also resetting the user
        # preferences (2.5 ms instead of 13 ms per compile); the Cycles device prefs are set explicitly below.
        bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)

    scene = bpy.context.scene

    # 1. Units
    units_key = str(scene_dict.get("units", "meters")).lower()
    sys_name, scale_len = _UNIT_MAP.get(units_key, ("METRIC", 1.0))
    scene.unit_settings.system = sys_name
    scene.unit_settings.scale_length = scale_len

    # 2. Timeline
    timeline = scene_dict.get("timeline") or {}
    fps = max(1.0, float(timeline.get("fps", 30.0)))
    fps_int = int(round(fps))
    scene.render.fps = max(1, fps_int)
    scene.render.fps_base = float(scene.render.fps) / fps
    start_frame = int(timeline.get("start_frame", 0))
    end_frame = max(start_frame, int(timeline.get("end_frame", start_frame)))
    scene.frame_start = start_frame
    scene.frame_end = end_frame

    _lap("setup")
    # 3. Meshes (shared datablocks)
    meshes_spec: Dict[str, Dict[str, Any]] = scene_dict.get("meshes") or {}
    bpy_meshes: Dict[str, bpy.types.Mesh] = {}
    for mesh_id, mspec in meshes_spec.items():
        bpy_meshes[mesh_id] = _build_mesh(mesh_id, mspec)

    _lap("meshes")
    # 4. Materials (Principled BSDF + Procedural Shader Node graphs)
    mats_spec: Dict[str, Dict[str, Any]] = scene_dict.get("materials") or {}
    bpy_mats: Dict[str, bpy.types.Material] = {}
    # A captured InstancedMesh can have thousands of RGB tints on one
    # textured shader. Group strictly identical base-map shaders except the
    # tint, and carry the tint in Object Info; this avoids N full node trees.
    groups={};object_tints={}
    for mat_id, mspec in mats_spec.items():
        m=mspec.get("maps") or {}
        if m.get("base_color") and not m.get("unlit") and not m.get("transparent") and not m.get("alpha_test") and (mspec.get("procedural") or {"type":"none"}).get("type")=="none":
            key=json.dumps({k:v for k,v in mspec.items() if k!="base_color"},sort_keys=True)
            groups.setdefault(key,[]).append(mat_id)
    for ids in groups.values():
        if len(ids)<16: continue
        shader=_build_material(ids[0],{**mats_spec[ids[0]],"_object_color":True})
        for mat_id in ids:
            bpy_mats[mat_id]=shader;object_tints[mat_id]=_rgba(mats_spec[mat_id]["base_color"])
    for mat_id, mspec in mats_spec.items():
        if mat_id not in bpy_mats:bpy_mats[mat_id] = _build_material(mat_id, mspec)

    _lap("materials")
    # 5. Objects & Collections
    objs_spec: Dict[str, Dict[str, Any]] = scene_dict.get("objects") or {}
    bpy_objects: Dict[str, bpy.types.Object] = {}
    for obj_id, ospec in objs_spec.items():
        mesh_id = ospec.get("mesh_id", "")
        bpy_mesh = bpy_meshes.get(mesh_id)
        if bpy_mesh is None and mesh_id:
            continue
        obj = bpy.data.objects.new(name=obj_id, object_data=bpy_mesh)
        col_name = ospec.get("collection", "Scene")
        col = _get_or_create_collection(scene, col_name)
        col.objects.link(obj)

        # Assign material while preserving shared Mesh datablocks across instances
        mat_id = ospec.get("material_id", "")
        bpy_mat = bpy_mats.get(mat_id)
        if mat_id in object_tints: obj.color=object_tints[mat_id]
        if bpy_mat is not None and bpy_mesh is not None:
            if len(bpy_mesh.materials) == 0:
                bpy_mesh.materials.append(bpy_mat)
            if bpy_mesh.materials[0] != bpy_mat:
                obj.material_slots[0].link = "OBJECT"
                obj.material_slots[0].material = bpy_mat

        _apply_transform(obj, ospec.get("transform") or {})
        visible = bool(ospec.get("visible", True))
        obj.hide_viewport = not visible
        obj.hide_render = not visible

        tags = ospec.get("tags") or []
        if tags:
            obj["hb_tags"] = list(tags)

        bpy_objects[obj_id] = obj

    # Pass 2: Object-to-object parent-child relationships (non-rig)
    for obj_id, ospec in objs_spec.items():
        if ospec.get("rig_attach"):
            continue
        parent_id = ospec.get("parent")
        if parent_id and parent_id in bpy_objects and obj_id in bpy_objects:
            child_obj = bpy_objects[obj_id]
            child_obj.parent = bpy_objects[parent_id]
            child_obj.matrix_parent_inverse = Matrix.Identity(4)

    _lap("objects")
    # 6. Rigs (Armatures + EditBones + Rigid / Skinned Attachments)
    rigs_spec: Dict[str, Dict[str, Any]] = scene_dict.get("rigs") or {}
    baked_rigs = scene_dict.get("baked_rig_poses") or {}
    bpy_rigs: Dict[str, bpy.types.Object] = {}
    for rig_id, rspec in rigs_spec.items():
        bpy_rigs[rig_id] = _build_rig(scene, rig_id, rspec, baked=rig_id in baked_rigs)

    bpy.context.view_layer.update()

    for obj_id, ospec in objs_spec.items():
        rig_attach = ospec.get("rig_attach")
        if not rig_attach or obj_id not in bpy_objects:
            continue
        rig_id = rig_attach.get("rig_id", "")
        arm_obj = bpy_rigs.get(rig_id)
        if arm_obj is None:
            continue
        _attach_object_to_rig(
            obj=bpy_objects[obj_id],
            arm_obj=arm_obj,
            rig_spec=rigs_spec[rig_id],
            mesh_spec=meshes_spec.get(ospec.get("mesh_id", ""), {}),
            bone_name=rig_attach.get("bone_name"),
        )

    bpy.context.view_layer.update()

    # 7. Lights
    lights_spec: List[Dict[str, Any]] = scene_dict.get("lights") or []
    for lspec in lights_spec:
        _build_light(scene, lspec)

    # 7b. Ray visibility (Cycles' Object > Visibility > Ray Visibility) by object or light id.
    for vid, vis in (scene_dict.get("ray_visibility") or {}).items():
        vobj = bpy.data.objects.get(vid)
        if vobj is None:
            continue
        # NeoBlender's lights are never seen by the camera (as `_build_light` leaves them): keep that.
        rays = ("diffuse", "glossy", "transmission", "shadow") if vobj.type == "LIGHT" else (
            "camera", "diffuse", "glossy", "transmission", "shadow")
        for ray in rays:
            setattr(vobj, "visible_" + ray, bool(vis.get(ray, True)))

    # 8. World Environment
    _build_environment(scene, scene_dict.get("environment") or {})
    _build_capture_compositor(scene, scene_dict.get("environment") or {})

    # 9. Cameras
    cameras_spec: List[Dict[str, Any]] = scene_dict.get("cameras") or []
    bpy_cameras: Dict[str, bpy.types.Object] = {}
    camera_specs_map: Dict[str, Dict[str, Any]] = {}
    camera_world_bounds = _compute_world_bounds(list(bpy_objects.values())) if cameras_spec else None
    animated_dof = {
        tr.get("target_id") for tr in (scene_dict.get("animations") or [])
        if (tr.get("channel") or {}).get("kind") == "camera_fstop" and tr.get("keyframes")
    }
    for cspec in cameras_spec:
        cobj = _build_camera(scene, cspec, bpy_objects, camera_world_bounds, cspec.get("id", "main") in animated_dof)
        cid = cspec.get("id", cobj.name)
        bpy_cameras[cid] = cobj
        camera_specs_map[cobj.name] = cspec
    if cameras_spec and scene.camera is None:
        first_cid = cameras_spec[0].get("id", "")
        if first_cid in bpy_cameras:
            scene.camera = bpy_cameras[first_cid]
    elif cameras_spec:
        first_cid = cameras_spec[0].get("id", "")
        if first_cid in bpy_cameras:
            scene.camera = bpy_cameras[first_cid]

    _lap("rigs_lights_world_cameras")
    # 10. Animations (Keyframes + Easing + IK Constraints)
    animations_spec: List[Dict[str, Any]] = scene_dict.get("animations") or []
    if animations_spec:
        _build_animations(
            scene=scene,
            animations=animations_spec,
            objects_by_id=bpy_objects,
            cameras_by_id=bpy_cameras,
            camera_specs=camera_specs_map,
            rigs_by_id=bpy_rigs,
            baked_rigs=baked_rigs,
            ik_poles={
                (c.get("rig_id", ""), c.get("tip_bone", "")): (
                    c.get("pole", (0.0, 0.0, 0.0)),
                    (scene_dict.get("ik_pole_angles") or {}).get(c.get("rig_id", ""), {}).get(c.get("tip_bone", ""), 0.0),
                )
                for c in (scene_dict.get("constraints") or [])
                if c.get("kind") == "ik_pole_target"
            },
        )
    _bake_native_rig_poses(bpy_rigs, baked_rigs)

    _lap("animations")
    # Set active frame to timeline start and evaluate depsgraph
    scene.frame_set(start_frame)
    bpy.context.view_layer.update()

    _lap("depsgraph")
    # 11. Auto-configure Cycles GPU + OIDN denoiser, pin light paths and colour management
    configure_cycles_device(scene, prefer_gpu=True)
    configure_render_look(scene, volume_transport(scene_dict, bool(external_blends)), preserve=bool(external_blends))
    # The scene's pinned integrator settings (render_settings), the same values NeoBlender renders with.
    pinned = scene_dict.get("render_settings") or {}
    if not external_blends and not scene_dict.get("cycles") and getattr(scene, "cycles", None) is not None:
        if pinned.get("clamp_indirect") is not None:
            scene.cycles.sample_clamp_indirect = float(pinned["clamp_indirect"])
        if pinned.get("filter_glossy") is not None:
            scene.cycles.blur_glossy = float(pinned["filter_glossy"])
    captured=scene_dict.get("capture_display")
    if captured:
        # Current Blender OCIO includes Khronos PBR Neutral; ACES variants
        # aren't identical to the small three.js ACES fit.
        name={"standard":"Standard","neutral":"Khronos PBR Neutral","aces-three":"ACES 2.0","agx-three":"AgX"}.get(captured["look"],"AgX")
        try: scene.view_settings.view_transform=name
        except Exception: pass
        scene.view_settings.exposure=float(captured["exposure"])

    _lap("render_config")
    # 12. Save .blend if requested
    saved_blend: Optional[str] = None
    editable_booleans, boolean_fallbacks = {}, {}
    if out_blend:
        # Render-only bridge requests keep the evaluated native meshes. Save
        # editable stacks only after camera framing and depsgraph initialization.
        for obj_id, recipe in scene_dict.get("editable_booleans", {}).items():
            try:
                mat_id = objs_spec[obj_id].get("material_id", "")
                if mats_spec.get(mat_id, {}).get("maps"):
                    raise ValueError("image textures require baked UVs")
                editable_booleans[obj_id] = _install_boolean_stack(bpy_objects[obj_id], recipe)
            except (ValueError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
                boolean_fallbacks[obj_id] = str(exc)
        if editable_booleans or boolean_fallbacks:
            bpy.context.view_layer.update()
            _lap("editable_booleans")
        abs_out = os.path.abspath(out_blend)
        parent_dir = os.path.dirname(abs_out)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=abs_out)
        saved_blend = abs_out

    _lap("save")
    compile_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "objects": len(bpy.data.objects),
        "mesh_objects": len(bpy_objects),
        "meshes": len(bpy.data.meshes),
        "materials": len(bpy.data.materials),
        "lights": len(bpy.data.lights),
        "cameras": len(bpy.data.cameras),
        "rigs": len(bpy.data.armatures),
        "actions": len(bpy.data.actions),
        "out_blend": saved_blend,
        "editable_booleans": editable_booleans,
        "boolean_fallbacks": boolean_fallbacks,
        "compile_ms": round(compile_ms, 2),
        "phases_ms": phases,
    }
