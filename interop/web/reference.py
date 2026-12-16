"""Render the reference a web conversion is measured against: the film camera at the converted frame,
through the scene's own view transform, with Blender's own engine and with Cycles.

    blender -b --disable-autoexec scene.blend --python interop/web/reference.py -- \
        --frame 120 --height 540 --out refs/ [--cycles-samples 512]

Writes refs/original.png (the scene's engine and samples) and refs/cycles.png (Cycles, denoised), sized to
the film's aspect ratio. scene.json's `frame` is the frame the web scene was baked at.
"""
import bpy, os, sys, time

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
arg = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d  # noqa: E731
out = os.path.abspath(arg("--out", "refs"))
os.makedirs(out, exist_ok=True)
sc = bpy.context.scene
if arg("--frame"):
    sc.frame_set(int(arg("--frame")))
h = int(arg("--height", "540"))
aspect = sc.render.resolution_x * sc.render.pixel_aspect_x / (sc.render.resolution_y * sc.render.pixel_aspect_y)
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = round(h * aspect), h, 100
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGB"
sc.render.film_transparent = False
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
except Exception:
    pass


def render(name):
    sc.render.filepath = os.path.join(out, name)
    t = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"[ref] {name} {sc.render.engine} {sc.render.resolution_x}x{h} in {time.time() - t:.1f}s", flush=True)


render("original.png")
sc.render.engine = "CYCLES"
# --device CPU: immune to GPU resets from other work on the machine (slower).
sc.cycles.device = arg("--device", "GPU").upper()
sc.cycles.samples = int(arg("--cycles-samples", "512"))
sc.cycles.use_denoising = True
render("cycles.png")
