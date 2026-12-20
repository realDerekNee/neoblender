"""Read the source bindings and probe missing and same-name inputs in Cycles."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np

root = Path(sys.argv[-1])
original = bpy.context.scene
cases = {
    "Plane.021": "Col_frost",
    "Plane.017": "Col_frost",
    "Plane.019": "Col_frost",
    "Plane.011": "Col_frost",
    "Plane.004": "Col_sss",
    "GEO_autumn_scarf.endpiece": "default",
}
found = []


# The viewport can omit modifiers and evaluate different subdivision
# levels. Read the actual render dependency graph as an independent witness.
class ReadChannels(bpy.types.RenderEngine):
    bl_idname = "NB_BINDINGS"
    bl_label = "Attribute witness"

    def render(self, dg):
        assert dg.mode == "RENDER"
        for obj in original.objects:
            if obj.type != "MESH" or obj.data.name not in cases:
                continue
            key = cases[obj.data.name]
            mesh = obj.evaluated_get(dg).data
            layer = mesh.attributes.get(key)
            if key == "default":
                colors = np.array([item.color[:] for item in layer.data], dtype="<f4")
                loops = np.array([tri.loops[:] for tri in mesh.loop_triangles]).ravel()
                colors[loops].tofile(root / "scarf.rgba")
            found.append(
                {
                    "mesh": obj.data.name,
                    "object": obj.name,
                    "key": key,
                    "kind": [layer.domain, layer.data_type] if layer else None,
                    "uv": [u.name for u in mesh.uv_layers],
                    "active": next(
                        (u.name for u in mesh.uv_layers if u.active_render), None
                    ),
                }
            )
        self.end_result(self.begin_result(0, 0, 1, 1))


bpy.utils.register_class(ReadChannels)
old = original.render.engine
original.render.engine = ReadChannels.bl_idname
original.render.use_compositing = False
bpy.ops.render.render()
original.render.engine = old
bpy.utils.unregister_class(ReadChannels)
if {x["mesh"] for x in found} != set(cases):
    raise ValueError(found)
scene = bpy.data.scenes.new("Attribute controls")
bpy.context.window.scene = scene
r = scene.render
r.engine = "CYCLES"
p = bpy.context.preferences.addons["cycles"].preferences
p.compute_device_type = "METAL"
p.get_devices()
for dev in p.devices:
    dev.use = dev.type == "METAL"
p.metalrt = "ON"
assert any(dev.use for dev in p.devices)
c = scene.cycles
c.device = "GPU"
c.samples = 4
c.use_adaptive_sampling = c.use_denoising = False
c.max_bounces = 0
r.threads_mode = "FIXED"
r.threads = 4
tests = [
    ("Attribute", "Col_frost", "Color"),
    ("Attribute", "Col_sss", "Color"),
    ("Attribute", "Col_sss", "Alpha"),
    ("UVMap", "missing", "UV"),
    ("UVMap", "default", "UV"),
    ("UVMap", "default.001", "UV"),
    ("Attribute", "default", "Color"),
    ("Attribute", "default.001", "Vector"),
]
r.resolution_x, r.resolution_y, r.resolution_percentage = 32 * len(tests), 32, 100
cam = bpy.data.objects.new("Observer", bpy.data.cameras.new("Observer"))
scene.collection.objects.link(cam)
scene.camera = cam
cam.location = (len(tests) / 2, 0.5, 4)
cam.data.type = "ORTHO"
cam.data.ortho_scale = len(tests)
for i, (node, name, socket) in enumerate(tests):
    mesh = bpy.data.meshes.new(f"Control {i}")
    mesh.from_pydata(
        [(i, 0, 0), (i + 1, 0, 0), (i + 1, 1, 0), (i, 1, 0)], [], [(0, 1, 2, 3)]
    )
    mesh.update()
    ob = bpy.data.objects.new(f"Probe {i}", mesh)
    scene.collection.objects.link(ob)
    col = mesh.color_attributes.new(name="default", type="BYTE_COLOR", domain="CORNER")
    for elem in col.data:
        elem.color = (0.24, 0.63, 0.42, 1.0)
    layer = mesh.uv_layers.new(name="default.001")
    for elem in layer.data:
        elem.uv = (0.8, 0.3)
    mat = bpy.data.materials.new(f"Control {i}")
    mesh.materials.append(mat)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    emission = tree.nodes.new("ShaderNodeEmission")
    attr = tree.nodes.new("ShaderNode" + node)
    if node == "UVMap":
        attr.uv_map = name
    else:
        attr.attribute_name = name
    tree.links.new(attr.outputs[socket], emission.inputs[0])
    tree.links.new(emission.outputs[0], output.inputs["Surface"])
if bpy.ops.render.render() != {"FINISHED"}:
    raise ValueError("render")
r.image_settings.file_format = "OPEN_EXR"
r.image_settings.color_depth = "32"
image_path = str(root / "bindings.exr")
bpy.data.images["Render Result"].save_render(image_path, scene=scene)
pixels = np.array(bpy.data.images.load(image_path).pixels).reshape(
    32, len(tests), 32, 4
)
values = pixels[8:24, :, 8:24, :3].mean((0, 2))
if (
    not np.isfinite(values).all()
    or not np.allclose(values[5, :2], [0.8, 0.3], atol=0.001)
    or min(values[6]) < 0.1
):
    raise ValueError(values)
if not (
    np.all(values[[0, 1, 3]] == 0)
    and np.all(values[2] == 1)
    and np.allclose(values[4], values[6], atol=1e-6)
    and not np.allclose(values[4], values[5])
):
    raise ValueError(("unrecognized Cycles defaults", values))
print(
    "RESULT",
    json.dumps(
        {
            "blender": bpy.app.build_hash.decode(),
            "source": found,
            "cycles": [
                {"node": node, "name": name, "socket": socket, "rgb": rgb.tolist()}
                for (node, name, socket), rgb in zip(tests, values)
            ],
        }
    ),
    flush=True,
)
