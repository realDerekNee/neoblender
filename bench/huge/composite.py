"""Use Blender's original post-processing graph on raw, independent Metal passes."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integrated"))
from release_policy import PASS_INDEX, input_passes, layer_samples, verify_depth_source

start = time.perf_counter()
job = json.loads(sys.argv[-1])
single = globals().get("capture_start")
if single is not None and not (
    Path(bpy.data.filepath).resolve() == Path(job["blend"]).resolve()
    and job["count"] == 1
    and not bpy.app.autoexec_fail
):
    raise RuntimeError("mismatched first-frame session")
if single is None and (
    bpy.ops.wm.open_mainfile(
        filepath=job.get("blend", bpy.data.filepath), load_ui=False, use_scripts=False
    )
    != {"FINISHED"}
    or bpy.app.autoexec_fail
):
    raise RuntimeError("project load failed")
out = Path(job["out"])
sc = bpy.context.scene
r = sc.render
project_device = [r.compositor_device, r.compositor_precision]
requested = job.get("compositor", "project")
if requested == "gpu":
    r.compositor_device = "GPU"
    r.compositor_precision = "FULL"
elif requested != "project":
    raise ValueError("unknown compositor")
configured = [r.compositor_device, r.compositor_precision]
if requested == "gpu" and configured != ["GPU", "FULL"]:
    raise ValueError("requested full precision GPU unavailable")
parallel = job.get("parallel_post", False)
if parallel:
    if single is not None or job["count"] != 1 or not job.get("staged"):
        raise ValueError("invalid parallel first frame")
    single = float((out / "first-clock").read_text())
    if not 0 < single <= start or (out / "0.film").exists():
        raise RuntimeError("invalid parallel handoff")
    job["source"] = job["out"]
    job["width"] = round(job["height"] * r.resolution_x / r.resolution_y)
w, h = job["width"], job["height"]
if w != round(h * r.resolution_x / r.resolution_y) or not r.use_compositing:
    raise ValueError("camera framing")
r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
r.dither_intensity = 0
r.image_settings.file_format = "PNG"
r.image_settings.color_mode = "RGB"
r.image_settings.color_depth = "8"
if job.get("auto_threads"):
    r.threads_mode = "AUTO"
else:
    r.threads_mode = "FIXED"
    r.threads = 6
tree = sc.compositing_node_group
if any(n.type == "OUTPUT_FILE" for n in tree.nodes):
    raise ValueError("unexpected output path")
# Only the source sockets are replaced. The original nodes, groups, masks,
# socket defaults, OCIO view and output settings stay inside this .blend.
# Read pass availability with the same transport as the measured control.
# In particular Blender registers Noisy Image only when both the scene and
# layer use denoising. A saved link can still exist on an unavailable output.
if "use_denoising" in job:
    sc.cycles.use_denoising = job["use_denoising"]
    for layer in sc.view_layers:
        if job.get("uniform") and layer.use:
            layer.cycles.use_denoising = job["use_denoising"]
        layer.update_render_passes()
expected_passes = input_passes(tree)
unavailable = []
images = {}
for link in list(tree.links):
    if link.from_node.type != "R_LAYERS":
        continue
    name = link.from_socket.name
    index = PASS_INDEX[name]
    if link.from_node.scene and link.from_node.scene != sc:
        raise ValueError("cross-scene Render Layers require separate scene captures")
    layer = link.from_node.layer
    if name == "Noisy Image" and not (sc.cycles.use_denoising and sc.view_layers[layer].cycles.use_denoising):
        # Leave the original unavailable socket and its consumer untouched.
        # Blender resolves the inactive link according to the node defaults.
        unavailable.append((layer, name))
        continue
    group = images.setdefault(layer, {})
    if index not in group:
        node = tree.nodes.new("CompositorNodeImage")
        node.image = bpy.data.images.new(
            "NB " + name, width=w, height=h, alpha=True, float_buffer=True
        )
        node.image.alpha_mode = "PREMUL"
        group[index] = node
    tree.links.new(group[index].outputs["Image"], link.to_socket)
supplied = {i for group in images.values() for i in group}
if not images or supplied | {PASS_INDEX[name] for _, name in unavailable} != expected_passes:
    raise ValueError("missing original pass")

# The in-memory image nodes now supply every pass. Even when disconnected,
# a Render Layers source can cause Blender to evaluate all particles again.
# Retain every node with a consumer and never modify the saved .blend.
for node in list(tree.nodes):
    if node.type == "R_LAYERS" and not any(s.is_linked for s in node.outputs):
        tree.nodes.remove(node)


class Film(bpy.types.RenderEngine):
    bl_idname = "NB_FILM"
    bl_label = "Native pass input"
    bl_use_postprocess = True

    def render(self, dg):
        self.end_result(self.begin_result(0, 0, w, h))


bpy.utils.register_class(Film)
r.engine = Film.bl_idname
sys.path.insert(0, str(Path(__file__).resolve().parent))
import shared_film
from constant_mask import prepare
from film_planes import open_film, unpack

constant = {}
if requested == "project" and os.getenv("NB_STATIC_MASK", "1") == "1":
    constant = prepare(bpy, sc, tree, out)

from live_film import LiveFilm
if job.get("live") and (single is not None or "film_fd" in job):
    raise ValueError("live post requires a regular, resident frame clock")
sources = job.get("layer_sources")
if len(images) > 1 and (not sources or "film_fd" in job or single is not None):
    raise ValueError("each view layer needs an independent film")
if not sources:
    sources = {layer: job.get("source") for layer in images}
if not images.keys() <= sources.keys():
    raise ValueError("missing view layer source")
live = {}
layer_mode = getattr(sc.cycles, "use_layer_samples", "USE")
budgets = {
    name: layer_samples(layer_mode, job["spp"], sc.view_layers[name].samples)
    if job.get("live") else job["spp"] for name in images
}
if job.get("live"):
    import atexit
    for layer in images:
        folder = Path(sources[layer])
        spec = json.loads((folder / "native.json").read_text())
        if spec.get("view_layer", layer) != layer:
            raise ValueError("incorrect view layer capture")
        if job.get("uniform"):
            verify_depth_source(images[layer], spec, sc.view_layers[layer])
        live[layer] = LiveFilm(dict(job, source=str(folder), spp=budgets[layer], requested_passes=set(images[layer])), spec)
        atexit.register(live[layer].close)
rows = []
for i in range(job["count"]):
    t = time.perf_counter()
    if job.get("frames"):
        # Scene evaluation and geometry capture were timed at export. Set
        # the compositor time without updating a second viewport graph.
        sc.frame_current = job["frames"][i]
    if i == 0:
        prep_ms = 1000 * (t - start)
    if single is not None:
        while not (out / "0.film").exists():
            if time.perf_counter() - single > 180:
                raise TimeoutError("no film")
            time.sleep(0.002)
        t = time.perf_counter()
    handles = {layer: worker.frame(i) for layer, worker in live.items()}
    loaded = time.perf_counter()
    planes = {}
    for layer, group in images.items():
        handle = (
            shared_film.reader(job["film_fd"], w, h, job["count"], i, job.get("film_bytes", 48))
            if "film_fd" in job
            else handles[layer] if live else open_film(Path(sources[layer]) / f"{i}.film", w, h)
        )
        with handle as source:
            planes[layer] = unpack(source, w, h, budgets[layer], group)
        if live:
            live[layer].combined(planes[layer])
    normalized = time.perf_counter()
    for layer, group in images.items():
        for j, node in group.items():
            node.image.pixels.foreach_set(planes[layer][j].ravel())
            node.image.update()
    del planes
    tree.update_tag()
    sc.update_tag()
    ready = time.perf_counter()
    if bpy.ops.render.render() != {"FINISHED"}:
        raise ValueError("incomplete film")
    done = time.perf_counter()
    elapsed = done - t
    if [r.compositor_device, r.compositor_precision] != configured:
        raise ValueError("compositor changed")
    phases = {
        "read": (loaded - t) * 1000,
        "normalize": (normalized - loaded) * 1000,
        "nodes": (ready - normalized) * 1000,
        "blender": (done - ready) * 1000,
    }
    stem = out / str(i)
    res = bpy.data.images["Render Result"]
    res.save_render(str(stem.with_suffix(".png")), scene=sc)
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_depth = "32"
    r.image_settings.exr_codec = "NONE"
    path = stem.with_suffix(".exr")
    res.save_render(str(path), scene=sc)
    img = bpy.data.images.load(str(path), check_existing=False)
    if tuple(img.size) != (w, h):
        raise ValueError("film dimensions")
    pixels = np.empty((h, w, 4), np.float32)
    img.pixels.foreach_get(pixels.ravel())
    rgb = pixels[::-1, :, :3].copy()
    if not np.isfinite(rgb).all() or rgb.max() <= 0:
        raise ValueError("bad composite")
    rgb.tofile(stem.with_suffix(".rgb"))
    bpy.data.images.remove(img)
    path.unlink()
    r.image_settings.file_format = "PNG"
    r.image_settings.color_depth = "8"
    rows.append(
        {
            **({"frame": sc.frame_current} if job.get("frames") else {}),
            "phases_ms": phases,
            "ms": elapsed * 1000,
            "sha": hashlib.sha256(rgb).hexdigest(),
        }
    )
traces = {layer: worker.finish() for layer, worker in live.items()}
print(
    "RESULT",
    json.dumps(
        {
            "rows": rows,
            "version": bpy.app.build_hash.decode(),
            "camera": sc.camera.name,
            "frame": sc.frame_current,
            "exposure": sc.view_settings.exposure,
            "gamma": sc.view_settings.gamma,
            **({"trace": next(iter(traces.values())), "layer_traces": traces} if live else {}),
            "constant": constant,
            **({"first_ms": (done - single) * 1000} if single is not None else {}),
            **(
                {"capture_start": single, "post_start": start, "post_done": done}
                if parallel
                else {}
            ),
            "project_device": project_device,
            "configured": configured,
            "cpu_threads": [r.threads_mode, r.threads],
            "requested": requested,
            "prep_ms": prep_ms,
            "passes": sorted(supplied),
            "unavailable": unavailable,
            "layer_samples": budgets,
            "layer_mode": layer_mode,
            "layer_passes": {k: sorted(group) for k, group in images.items()},
            "view": sc.view_settings.view_transform,
            "look": sc.view_settings.look,
        }
    ),
    flush=True,
)
