"""The scene's colour management (view transform, look, exposure, gamma) as a 3D lookup table, so a browser
viewer shows the same picture Blender does: three.js ships an approximation of AgX that runs ~10 levels
brighter in the mid-tones, and has no Filmic, looks or Blender's gamut handling at all.

    blender -b --disable-autoexec scene.blend --python interop/web/tonemap_lut.py -- --out web/scene/tonemap.png

blend_to_web.py writes it too. The table is N³ display-referred sRGB colours in an N²×N PNG: column
r + g·N, row b (top row first). Each axis spans log2(linear Rec.709) from MIN_EV to MAX_EV, AgX's range.
"""
import os, sys

import bpy
import numpy as np

MIN_EV, MAX_EV = -12.47393, 4.026069


def write_lut(sc, path, n=33):
    """Write the table for scene `sc` to `path` (PNG). Returns the JSON record for scene.json."""
    axis = np.power(2.0, MIN_EV + np.linspace(0.0, 1.0, n) * (MAX_EV - MIN_EV)).astype(np.float32)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")  # [b][g][r]
    px = np.ones((n, n * n, 4), np.float32)
    px[..., 0] = r.reshape(n, n * n)
    px[..., 1] = g.reshape(n, n * n)
    px[..., 2] = b.reshape(n, n * n)
    img = bpy.data.images.new("nb_tonemap_lut", n * n, n, float_buffer=True)
    img.colorspace_settings.name = "Linear Rec.709"
    # Blender rows run bottom-up: flip so the file's first row is b = 0.
    img.pixels.foreach_set(px[::-1].ravel())
    st = sc.render.image_settings
    saved = (st.file_format, st.color_depth, st.color_mode)
    st.file_format, st.color_depth, st.color_mode = "PNG", "8", "RGB"
    try:
        # save_render applies the scene's view transform, look, exposure and gamma, as a render would.
        img.save_render(path, scene=sc)
    finally:
        st.file_format, st.color_depth, st.color_mode = saved
        bpy.data.images.remove(img)
    return {"file": os.path.basename(path), "size": n, "min_ev": MIN_EV, "max_ev": MAX_EV}


if __name__ == "__main__" and "--" in sys.argv:
    argv = sys.argv[sys.argv.index("--") + 1:]
    out = argv[argv.index("--out") + 1]
    print("tonemap", write_lut(bpy.context.scene, os.path.abspath(out)))
