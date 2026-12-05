"""Bake captured samples into a Blender scene; shared geometry/material datablocks."""
import bpy
from compiler import _build_mesh, _build_material, _apply_transform, _build_camera, _build_light, _build_environment, _build_capture_compositor
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.resolution_x, scene.render.resolution_y = NB_SIZE
scene.render.resolution_percentage = 100
scene.render.fps = max(1, round(NB_CAPTURE["fps"]))
scene.render.fps_base = scene.render.fps / NB_CAPTURE["fps"]
scene.frame_start = 0
scene.frame_end = len(NB_CAPTURE["frames"]) - 1
scene.render.engine = "CYCLES"
look = NB_CAPTURE["frames"][0]["render"]["look"]
try:
    scene.view_settings.view_transform = {"standard":"Standard", "neutral":"Khronos PBR Neutral", "aces-three":"ACES 2.0"}.get(look, "AgX")
except Exception:
    scene.view_settings.view_transform = "AgX"
scene.view_settings.exposure = NB_CAPTURE["frames"][0]["render"]["exposure"]
mesh_cache = {}
material_cache = {}
def visible_only(obj, i):
    for f, hide in ((max(-1, i-1), True), (i, False), (i+1, True)):
        obj.hide_render = obj.hide_viewport = hide
        obj.keyframe_insert(data_path="hide_render", frame=f)
        obj.keyframe_insert(data_path="hide_viewport", frame=f)
for i, frame in enumerate(NB_CAPTURE["frames"]):
    for oid, spec in frame["objects"].items():
        key = (spec["mesh_id"], spec["material_id"])
        if key not in mesh_cache:
            data = _build_mesh(spec["mesh_id"], NB_CAPTURE["meshes"][spec["mesh_id"]])
            if key[1] not in material_cache:
                material_cache[key[1]] = _build_material(key[1], NB_CAPTURE["materials"][key[1]])
            data.materials.append(material_cache[key[1]])
            mesh_cache[key] = data
        obj = bpy.data.objects.new(f"{oid}@{i}", mesh_cache[key])
        scene.collection.objects.link(obj)
        _apply_transform(obj, spec["transform"])
        visible_only(obj, i)
    for spec in frame["lights"]:
        obj = _build_light(scene, spec)
        visible_only(obj, i)
        energy = obj.data.energy
        for f, e in ((i-1, 0), (i, energy), (i+1, 0)):
            obj.data.energy=e
            obj.data.keyframe_insert(data_path="energy", frame=f)
    if frame["cameras"]:
        cam = _build_camera(scene, frame["cameras"][0], {})
        marker = scene.timeline_markers.new(f"Capture {i}", frame=i)
        marker.camera = cam
        if i == 0: scene.camera = cam
_build_environment(scene, NB_CAPTURE["frames"][0]["environment"])
_build_capture_compositor(scene, NB_CAPTURE["frames"][0]["environment"])
scene.frame_set(0)
scene["NeoBlender capture limitations"] = "Sampled mesh poses, no editable source skeleton; world uses first frame; animation fidelity at captured integer frames."
