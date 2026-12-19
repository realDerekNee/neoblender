"""Blender 5.3. Extract a portable, animated product shot. No rendering."""

from pathlib import Path
import os, sys, json, hashlib
import bpy
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from neoblender_bridge.compiler import compile_scene, _apply_transform, _look_at_euler

name, source, ir, out = sys.argv[sys.argv.index("--") + 1 :]
source, ir, out = map(Path, (source, ir, out))
os.environ["NB_VOLUME_CACHE"] = str(ir.parent / "vdb")
data = json.loads(ir.read_text())
compile_scene(data)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.frame_start, scene.frame_end = 1, 60
scene.render.fps = 24
scene.render.resolution_x = 1920
scene.render.resolution_y = 1080
scene.render.resolution_percentage = 100
scene.render.filepath = f"//{name}_"
scene.render.image_settings.file_format = "PNG"
scene.render.dither_intensity = 0
scene.cycles.device = "GPU"
scene.cycles.samples = 256
scene.cycles.use_adaptive_sampling = False
scene.cycles.use_denoising = False
for lamp in bpy.data.lights:
    if lamp.type == "SPOT":
        lamp.shadow_soft_size = 0

frames = [json.loads((source / f"{i:03d}.motion.json").read_text()) for i in range(60)]
moving = {
    o for o, spec in frames[0][0].items() if any(f[0][o]["transform"] != spec["transform"] for f in frames)
}
for i, (objs, lights, cams) in enumerate(frames, 1):

    def key(obj, values):
        for val in values:
            obj.keyframe_insert(data_path=val, frame=i)

    for o in moving:
        obj = scene.objects[o]
        _apply_transform(obj, objs[o]["transform"])
        key(obj, ("location", "rotation_euler", "scale"))
    for spec in lights:
        lamp = scene.objects[spec["id"]]
        shape = spec["kind"]
        lamp.location = shape["position"]
        lamp.rotation_euler = _look_at_euler(shape["position"], shape["target"])
        lamp.data.energy = spec["energy"]
        key(lamp, ("location", "rotation_euler"))
        key(lamp.data, ("energy",))
    cam = cams[0]
    obj = scene.camera
    obj.location = cam["position"]
    obj.rotation_euler = _look_at_euler(cam["position"], cam["target"], cam["up"])
    obj.data.lens = cam["lens_mm"]
    key(obj, ("location", "rotation_euler"))
    key(obj.data, ("lens",))

if name == "stage":
    import openvdb

    folder = out / "smoke"
    folder.mkdir(exist_ok=True)
    vol = next(obj.data for obj in scene.objects if obj.type == "VOLUME")
    grid = openvdb.read(vol.filepath, "density")
    # Reuse the reference transform. X is the fastest dimension on disk.
    dims = (160, 104, 96)
    cells = np.empty(dims, np.float32)
    grid.copyToArray(cells)
    grid_hashes = set()
    for i in range(60):
        a = np.fromfile(source / f"{i:03d}.density", dtype=np.uint8).reshape(dims[::-1])
        grid_hashes.add(hashlib.sha256(a.tobytes()).digest())
        g = openvdb.FloatGrid()
        g.gridClass = openvdb.GridClass.FOG_VOLUME
        g.name = "density"
        g.transform = grid.transform
        v = np.ascontiguousarray(a.transpose(2, 1, 0), dtype=np.float32) / 255.0
        if i == 35:
            np.testing.assert_array_equal(cells, v)
        g.copyFromArray(v)
        openvdb.write(str(folder / f"plume_{i+1:04d}.vdb"), grids=[g])
    assert len(grid_hashes) == 60
    vol.grids.unload()
    vol.filepath = str(folder / "plume_0001.vdb")
    vol.is_sequence = True
    vol.frame_start = 1
    vol.frame_duration = 60
    vol.frame_offset = 0
    vol.sequence_mode = "CLIP"

for area in bpy.context.screen.areas:
    if area.type == "VIEW_3D":
        area.spaces.active.region_3d.view_perspective = "CAMERA"
        area.spaces.active.overlay.show_overlays = False
scene.frame_set(36)
bpy.context.view_layer.update()
file = out / f"{name}.blend"
if file.exists():
    raise FileExistsError(file)
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(file), relative_remap=True, compress=True)
if name == "stage":
    vol.filepath = "//smoke/plume_0001.vdb"
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
bpy.ops.wm.open_mainfile(filepath=str(file))
scene = bpy.context.scene
assert scene.render.engine == "CYCLES"
for k in (1, 36, 60):
    scene.frame_set(k)
    bpy.context.view_layer.update()
    objs, lights, cams = frames[k - 1]
    np.testing.assert_allclose(scene.camera.location, cams[0]["position"], atol=1e-5)
    for l in lights:
        np.testing.assert_allclose(scene.objects[l["id"]].location, l["kind"]["position"], atol=1e-5)
        np.testing.assert_allclose(scene.objects[l["id"]].data.energy, l["energy"], rtol=1e-5)
    for m in moving:
        np.testing.assert_allclose(
            scene.objects[m].location, objs[m]["transform"]["translation"], atol=1e-5
        )
    if name == "stage":
        vol = next(
            o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            for o in scene.objects
            if o.type == "VOLUME"
        )
        assert vol.filepath.startswith("//") and vol.is_sequence
        vol.grids.load()
        assert "density" in vol.grids and vol.grids.frame_filepath.endswith(
            f"plume_{k:04d}.vdb"
        ), vol.grids.frame_filepath
print("Verified portable sequence", name, len(moving), "moving objects", flush=True)
