"""Blender-side conversion for a Studio lineup, before display quantization.

Use the fixed view, exposure and camera vignette from the scene preset.
The converter accepts only opaque, scene-linear input. It has no access to
a target frame or fitted color correction. This also handles archived
Cycles sample subsets without resampling the original image.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

GRADE = ['agx-punchy', '0.6', '0.1']


def linear(path):
    import bpy
    import numpy as np
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = img.size
        assert img.is_float and img.channels == 4 and (w, h) == (1920, 1080)
        data = np.empty(w * h * 4, dtype='f')
        img.pixels.foreach_get(data)
        return data
    finally:
        bpy.data.images.remove(img)


def display(executable, linear_rgba, path):
    subprocess.run([str(executable), '1920', '1080', *GRADE, str(path)],
                   input=linear_rgba.astype('<f4', copy=False).tobytes(), check=True)


def reference(executable, source, destination):
    paths = [source / f'chunk_{offset:06}_512.exr' for offset in range(0, 2048, 512)]
    total = None
    for path in paths:
        pixels = linear(path)
        if total is None:
            total = pixels.astype('d')
        else:
            total += pixels
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.exists():
        raise FileExistsError(destination)
    display(executable, total / 4, destination)
    destination.with_suffix('.json').write_text(json.dumps(dict(
        studio_grade=GRADE, spp=2048, reference_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}), indent=2))
    print('SHARED_REFERENCE', json.dumps(dict(spp=2048, view=GRADE, inputs=list(map(str, paths)),
                                               output=str(destination))), flush=True)


if __name__ == '__main__':
    reference(*map(Path, sys.argv[sys.argv.index('--') + 1:]))
