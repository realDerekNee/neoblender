"""Compact semantic .blend inspector and optional glTF (.glb) proxy exporter.

Designed for AI agent consumption (<500 tokens even for multi-part scenes):
extracts world AABBs, dimensions, materials, evaluated triangle counts,
parent hierarchy, cameras, lights, armatures/bones + IK, actions/frame ranges,
and collections into a tight, zero-bloat JSON summary.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import bpy
from mathutils import Vector


def _r3(val: float) -> float:
    v = round(float(val), 3)
    return 0.0 if v == 0.0 else v


def _r3_vec(vec: Any) -> List[float]:
    return [_r3(vec[0]), _r3(vec[1]), _r3(vec[2])]


def _action_fcurves(action: bpy.types.Action) -> List[Dict[str, Any]]:
    # Blender 5.x layered Actions (layers -> strips -> channelbags -> fcurves)
    if hasattr(action, "layers"):
        curves = []
        for layer in action.layers:
            for strip in layer.strips:
                if hasattr(strip, "channelbags"):
                    for cb in strip.channelbags:
                        curves.extend(cb.fcurves)
        if curves:
            return [{"data_path": fc.data_path, "array_index": fc.array_index} for fc in curves]
    # Blender 4.x legacy fallback
    if hasattr(action, "fcurves"):
        return [{"data_path": fc.data_path, "array_index": fc.array_index} for fc in action.fcurves]
    return []


def _world_aabb(obj: bpy.types.Object) -> tuple[List[float], List[float], List[float]]:
    mw = obj.matrix_world
    if obj.bound_box and obj.type in {"MESH", "CURVE", "SURFACE", "META", "FONT"}:
        bmin = Vector((float("inf"), float("inf"), float("inf")))
        bmax = Vector((float("-inf"), float("-inf"), float("-inf")))
        for corner in obj.bound_box:
            wp = mw @ Vector(corner)
            bmin.x = min(bmin.x, wp.x)
            bmin.y = min(bmin.y, wp.y)
            bmin.z = min(bmin.z, wp.z)
            bmax.x = max(bmax.x, wp.x)
            bmax.y = max(bmax.y, wp.y)
            bmax.z = max(bmax.z, wp.z)
        dims = bmax - bmin
        return _r3_vec(bmin), _r3_vec(bmax), _r3_vec(dims)
    loc = mw.translation
    return _r3_vec(loc), _r3_vec(loc), [0.0, 0.0, 0.0]


def _eval_tri_count(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> int:
    if obj.type != "MESH":
        return 0
    try:
        eval_obj = obj.evaluated_get(depsgraph)
        me = eval_obj.to_mesh()
        try:
            me.calc_loop_triangles()
            return len(me.loop_triangles)
        finally:
            eval_obj.to_mesh_clear()
    except Exception:
        me = obj.data
        if me is None:
            return 0
        return sum(max(0, len(p.vertices) - 2) for p in me.polygons)


def _primary_collection_name(obj: bpy.types.Object) -> str:
    cols = obj.users_collection
    if cols:
        return cols[0].name
    return "Scene"


def _export_glb(
    export_glb: str,
    object_name: Optional[str] = None,
) -> str:
    abs_glb = os.path.abspath(export_glb)
    parent = os.path.dirname(abs_glb)
    if parent:
        os.makedirs(parent, exist_ok=True)

    use_selection = False
    if object_name:
        target = bpy.data.objects.get(object_name)
        if target is None:
            raise ValueError(f"Object '{object_name}' not found in .blend for GLB export")
        bpy.ops.object.select_all(action="DESELECT")
        target.select_set(True)
        bpy.context.view_layer.objects.active = target
        use_selection = True

    # Editable .blends have hidden operands and the uncut base in obj.data.
    # Flatten the modifiers for the proxy and keep its helpers out of the file.
    kwargs = {}
    if any(o.get("neoblender_boolean_tool") for o in bpy.context.scene.objects):
        kwargs.update(export_apply=True, use_renderable=True)
    bpy.ops.export_scene.gltf(
        filepath=abs_glb,
        export_format="GLB",
        use_selection=use_selection,
        **kwargs,
    )
    return abs_glb


def inspect_current_scene(
    blend_path: Optional[str] = None,
    export_glb: Optional[str] = None,
    object_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Inspect the currently loaded Blender scene into a compact semantic JSON dict."""
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()

    scene_min = Vector((float("inf"), float("inf"), float("inf")))
    scene_max = Vector((float("-inf"), float("-inf"), float("-inf")))
    has_bounds = False

    objects_out: List[Dict[str, Any]] = []
    cameras_out: List[Dict[str, Any]] = []
    lights_out: List[Dict[str, Any]] = []
    armatures_out: List[Dict[str, Any]] = []

    for obj in scene.objects:
        if obj.get("neoblender_boolean_tool") and obj.hide_render:
            continue
        if obj.type == "CAMERA" and obj.data is not None:
            cam = obj.data
            entry: Dict[str, Any] = {
                "name": obj.name,
                "lens_mm": _r3(cam.lens),
                "sensor_width_mm": _r3(cam.sensor_width),
                "location": _r3_vec(obj.matrix_world.translation),
            }
            if scene.camera == obj:
                entry["active"] = True
            cameras_out.append(entry)
            continue

        if obj.type == "LIGHT" and obj.data is not None:
            ld = obj.data
            lights_out.append(
                {
                    "name": obj.name,
                    "light_type": ld.type,
                    "energy": _r3(ld.energy),
                    "color": _r3_vec(ld.color),
                    "location": _r3_vec(obj.matrix_world.translation),
                }
            )
            continue

        if obj.type == "ARMATURE" and obj.data is not None:
            arm = obj.data
            bone_names = [b.name for b in arm.bones]
            ik_list: List[str] = []
            if obj.pose:
                for pb in obj.pose.bones:
                    for con in pb.constraints:
                        if con.type == "IK":
                            tgt = con.target.name if con.target else ""
                            ik_list.append(f"{pb.name}->{tgt}(chain={con.chain_count})")
            arm_entry: Dict[str, Any] = {
                "name": obj.name,
                "bones": bone_names,
            }
            if ik_list:
                arm_entry["ik_constraints"] = ik_list
            armatures_out.append(arm_entry)
            continue

        # Geometry / Empty scene objects (deduplicated from lights/cameras/armatures)
        aabb_min, aabb_max, dims = _world_aabb(obj.evaluated_get(depsgraph))
        if obj.type == "MESH" and not obj.hide_render:
            has_bounds = True
            for i in range(3):
                scene_min[i] = min(scene_min[i], aabb_min[i])
                scene_max[i] = max(scene_max[i], aabb_max[i])

        mat_names = [slot.material.name for slot in obj.material_slots if slot.material is not None]
        tris = _eval_tri_count(obj, depsgraph)

        obj_entry: Dict[str, Any] = {
            "name": obj.name,
            "type": obj.type,
            "collection": _primary_collection_name(obj),
            "location": _r3_vec(obj.matrix_world.translation),
            "aabb_min": aabb_min,
            "aabb_max": aabb_max,
            "dimensions": dims,
        }
        if obj.parent is not None:
            obj_entry["parent"] = obj.parent.name
            if obj.parent_type == "BONE" and obj.parent_bone:
                obj_entry["parent_bone"] = obj.parent_bone
        if obj.hide_render:
            obj_entry["visible"] = False
        if mat_names:
            obj_entry["materials"] = mat_names
        if tris > 0:
            obj_entry["tris"] = tris
        if obj.type == "MESH" and obj.data is not None:
            obj_entry["mesh_name"] = obj.data.name
        objects_out.append(obj_entry)

    materials_out: List[Dict[str, Any]] = []
    for mat in bpy.data.materials:
        base_col = [0.8, 0.8, 0.8]
        metallic = 0.0
        roughness = 0.5
        nt = getattr(mat, "node_tree", None)
        if nt is not None:
            for node in nt.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    bc = node.inputs.get("Base Color")
                    if bc is not None:
                        base_col = _r3_vec(bc.default_value)
                    m_in = node.inputs.get("Metallic")
                    if m_in is not None:
                        metallic = _r3(m_in.default_value)
                    r_in = node.inputs.get("Roughness")
                    if r_in is not None:
                        roughness = _r3(r_in.default_value)
                    break
        materials_out.append(
            {
                "name": mat.name,
                "base_color": base_col,
                "metallic": metallic,
                "roughness": roughness,
            }
        )

    actions_out: List[Dict[str, Any]] = []
    for act in bpy.data.actions:
        fr = act.frame_range
        curves = _action_fcurves(act)
        actions_out.append(
            {
                "name": act.name,
                "frame_range": [_r3(fr[0]), _r3(fr[1])],
                "fcurve_count": len(curves),
                "fcurves": curves,
            }
        )

    collections_out = [c.name for c in bpy.data.collections]
    fps_actual = float(scene.render.fps) / max(1e-6, float(scene.render.fps_base))

    exported_glb_path: Optional[str] = None
    if export_glb:
        exported_glb_path = _export_glb(export_glb, object_name=object_name)

    report: Dict[str, Any] = {
        "blend_path": os.path.basename(blend_path or bpy.data.filepath or ""),
        "blender_version": bpy.app.version_string,
        "units": {
            "system": scene.unit_settings.system,
            "scale_length": _r3(scene.unit_settings.scale_length),
        },
        "frame_range": [int(scene.frame_start), int(scene.frame_end)],
        "fps": _r3(fps_actual),
        "scene_bounds_min": _r3_vec(scene_min) if has_bounds else [0.0, 0.0, 0.0],
        "scene_bounds_max": _r3_vec(scene_max) if has_bounds else [0.0, 0.0, 0.0],
        "collections": collections_out,
        "objects": objects_out,
        "materials": materials_out,
        "cameras": cameras_out,
        "lights": lights_out,
        "armatures": armatures_out,
        "actions": actions_out,
    }
    if exported_glb_path is not None:
        report["exported_glb"] = exported_glb_path
    return report


def inspect_blend(
    blend_path: str,
    export_glb: Optional[str] = None,
    object_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Open an existing .blend file and extract its compact semantic JSON report."""
    abs_path = os.path.abspath(blend_path)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f".blend file not found: {abs_path}")
    bpy.ops.wm.open_mainfile(filepath=abs_path)
    return inspect_current_scene(
        blend_path=abs_path,
        export_glb=export_glb,
        object_name=object_name,
    )
