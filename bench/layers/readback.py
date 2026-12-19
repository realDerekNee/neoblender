"""Ask Blender which sockets an actual compositor user can connect to in both EXRs."""

import json
import sys
from pathlib import Path

import bpy


def interfaces(path, layers):
    image = bpy.data.images.load(str(path.resolve(strict=True)), check_existing=False)
    tree = bpy.data.node_groups.new("EXR readback", "CompositorNodeTree")
    try:
        # Multilayer images are loaded lazily. Their pixels are accessed by
        # the compositor through a selected layer, not Image.pixels.
        _ = image.size[:]
        if image.type != "MULTILAYER":
            raise ValueError(f"{path} loaded as {image.type}")
        node = tree.nodes.new("CompositorNodeImage")
        node.image = image
        result = {}
        for name in layers:
            node.layer = name
            if node.layer != name:
                raise ValueError(f"{path} missing layer {name}")
            sockets = [
                (s.name, s.type, s.identifier) for s in node.outputs if s.enabled and not s.is_unavailable
            ]
            if not sockets:
                raise ValueError(f"{path} has no usable sockets for {name}")
            result[name] = sockets
        return result
    finally:
        bpy.data.node_groups.remove(tree)
        bpy.data.images.remove(image)


def check(reference, neo, target):
    request = json.loads((reference / "reference.json").read_text())
    names = list(request["layers"])
    if request["compositor"]:
        names.append("Composite")
    cycles = interfaces(reference / "cycles.exr", names)
    candidate = interfaces(neo, names)
    rows = {}
    for name in names:
        expected = cycles[name]
        actual = candidate[name]
        rows[name] = {
            "count": len(actual),
            "same_order": expected == actual,
            "missing": sorted(set(expected) - set(actual)),
            "extra": sorted(set(actual) - set(expected)),
            "sockets": actual,
        }
    target.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print("READBACK", {k: v["count"] for k, v in rows.items()})
    if any(v["missing"] or v["extra"] for v in rows.values()):
        raise ValueError("EXR sockets differ, see " + str(target))


if __name__ == "__main__":
    check(*map(Path, sys.argv[sys.argv.index("--") + 1 :]))

