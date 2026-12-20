"""CPU-only, unfiltered 96 x 90 crop to identify the source of the window highlights."""

import os
import subprocess
import sys
from pathlib import Path

from metal_batch import BLENDER
from trace_split_report import decode


def run(root):
    p = root / "round126/cpu/cycles"
    body = (p / "batch.py").read_text()
    init = body[: body.index("    s.render.image_settings.file_format")]
    assert "s.cycles.device='CPU'" in init and "GPU" not in init
    src = (
        init
        + """    assert v['seed']==16319
    s.render.use_border=True
    s.render.use_crop_to_border=True
    s.render.border_min_x=544/640
    s.render.border_max_x=1
    s.render.border_min_y=.75
    s.render.border_max_y=1
    s.cycles.use_denoising=False
    s.cycles.use_adaptive_sampling=False
    layer=bpy.context.view_layer
    for name in ['diffuse_direct','diffuse_indirect','diffuse_color','glossy_direct','glossy_indirect','glossy_color','transmission_direct','transmission_indirect','transmission_color','emit','environment']:
        setattr(layer,'use_pass_'+name,True)
    s.render.image_settings.media_type='MULTI_LAYER_IMAGE'
    s.render.image_settings.file_format='OPEN_EXR_MULTILAYER'
    s.render.image_settings.color_depth='32'
    s.render.image_settings.exr_codec='NONE'
    s.render.filepath=str(plan.with_name('crop.exr'))
    assert bpy.ops.render.render(write_still=True)=={'FINISHED'}
    lamp=bpy.data.objects['exterior_fillLight']
    print('Exterior light',lamp.data.energy, lamp.data.normalize, lamp.data.spread,flush=True)
    lamp.hide_render=True
    s.render.filepath=str(plan.with_name('unlit.exr'))
    assert bpy.ops.render.render(write_still=True)=={'FINISHED'}
    break
"""
    )
    (p / "passes.py").write_text(src)
    with (p / "passes.log").open("w") as f:
        subprocess.run(
            [
                BLENDER,
                "-b",
                "--factory-startup",
                "--disable-autoexec",
                "-t",
                "2",
                "--python-exit-code",
                "2",
                "--python",
                p / "passes.py",
                "--",
                p / "plan.json",
            ],
            env={**os.environ, "OIDN_DEFAULT_DEVICE": "CPU"},
            check=True,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    print(list(decode(p / "crop.exr", (96, 90))))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
