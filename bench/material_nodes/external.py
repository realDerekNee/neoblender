"""Inside Blender. Record scene contents before rendering or evaluated graph capture."""

import json
import sys
from collections import Counter
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scenes import capture, references

mode, folder, spp, size, *frames = sys.argv[sys.argv.index("--") + 1 :]
scene = bpy.context.scene
for i in frames or [None]:
    d = Path(folder).resolve()
    if i is not None:
        scene.frame_set(int(i))
        d = d / ("%06d" % int(i))
    d.mkdir(exist_ok=True, parents=True)
    nodes = Counter()
    for m in [*bpy.data.materials, *bpy.data.worlds, *bpy.data.lights]:
        if m.node_tree:
            nodes.update(n.type for n in m.node_tree.nodes)
    (d / "inventory.json").write_text(
        json.dumps(
            dict(
                scene=scene.name,
                camera=scene.camera.name if scene.camera else None,
                frame=scene.frame_current,
                objects=len(scene.objects),
                nodes=nodes,
            ),
            indent=2,
        )
    )
    if mode == "inventory":
        continue
    if not scene.camera:
        raise RuntimeError("no active render camera")
    if mode == "ref":
        references(scene, d, int(spp), int(size))
    elif mode == "capture":
        capture(d, int(size))
    else:
        raise ValueError(mode)
