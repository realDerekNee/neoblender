"""Read saved Cycles settings without rendering or changing any source file."""

import hashlib
import json
import sys
from pathlib import Path

import bpy

FIELDS = """sample_clamp_direct sample_clamp_indirect blur_glossy max_bounces
min_light_bounces diffuse_bounces glossy_bounces transmission_bounces
volume_bounces transparent_max_bounces min_transparent_bounces caustics_reflective
caustics_refractive samples seed use_adaptive_sampling adaptive_threshold
adaptive_min_samples use_denoising denoiser use_light_tree light_sampling_threshold
volume_step_rate volume_max_steps use_fast_gi""".split()


def state(sc):
    return dict(
        engine=sc.render.engine,
        view=sc.view_settings.view_transform,
        frame=sc.frame_current,
        resolution=[sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage],
        cycles={k: getattr(sc.cycles, k, None) for k in FIELDS},
    )


if __name__ == "__main__":
    out, *files = map(Path, sys.argv[sys.argv.index("--") + 1 :])
    rows = {}
    for f in files:
        assert "FINISHED" in bpy.ops.wm.open_mainfile(
            filepath=str(f.resolve()), load_ui=False, use_scripts=False
        )
        rows[f.stem] = dict(
            path=str(f),
            blender=bpy.app.version_string,
            sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
            **state(bpy.context.scene)
        )
    out.write_text(json.dumps(rows, indent=2) + "\n")
