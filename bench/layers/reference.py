"""Independent Blender reference. Keep the compositor and all enabled render layers."""

import json
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inspect_scene import manifest


def disable_writers(tree):
    if tree:
        for n in tree.nodes:
            if n.bl_idname == "CompositorNodeOutputFile":
                n.mute = True
            if getattr(n, "node_tree", None):
                disable_writers(n.node_tree)


def run():
    job = json.loads(sys.argv[sys.argv.index("--") + 1])
    out = Path(job["out"]).resolve()
    sc = bpy.context.scene
    (out / "graph.json").write_text(json.dumps(manifest(sc), indent=2))
    disable_writers(sc.compositing_node_group)
    r = sc.render
    r.engine = "CYCLES"
    r.use_sequencer = r.use_border = r.use_single_layer = False
    r.resolution_x = round(job["height"] * r.resolution_x / r.resolution_y)
    r.resolution_y = job["height"]
    r.resolution_percentage = 100
    r.threads_mode, r.threads = "FIXED", 4
    r.image_settings.media_type = "IMAGE"
    c = sc.cycles
    c.device = "CPU"
    c.samples = job["spp"]
    c.use_denoising = c.use_adaptive_sampling = False
    c.seed = job["seed"]
    c.use_animated_seed = False
    for layer in sc.view_layers:
        layer.samples = 0
    r.filepath = str(out / "cycles.exr")
    r.image_settings.media_type = "MULTI_LAYER_IMAGE"
    r.image_settings.color_depth = "32"
    r.image_settings.exr_codec = "ZIP"
    r.image_settings.color_mode = "RGBA"
    if hasattr(r, "compositor_device"):
        r.compositor_device = "CPU"
    if "FINISHED" not in bpy.ops.render.render(write_still=True):
        raise RuntimeError("Cycles render failed")
    r.image_settings.media_type = "IMAGE"
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_depth = "32"
    bpy.data.images["Render Result"].save_render(str(out / "blender.exr"), scene=sc)
    (out / "reference.json").write_text(
        json.dumps(
            {
                "frame": sc.frame_current,
                "device": c.device,
                "samples": c.samples,
                "seed": c.seed,
                "size": [r.resolution_x, r.resolution_y],
                "denoise": c.use_denoising,
                "adaptive": c.use_adaptive_sampling,
                "layers": [v.name for v in sc.view_layers if v.use],
                "compositor": r.use_compositing,
            }
        )
    )


if __name__ == "__main__":
    run()
