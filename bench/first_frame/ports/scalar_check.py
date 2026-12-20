"""Run inside a factory-startup background Blender, in the target checkout."""
import json
import sys
import tempfile
from pathlib import Path

import bpy


def srgb(value):
    return round(255 * (12.92 * value if value <= .0031308 else 1.055 * value ** (1 / 2.4) - .055))


def check(folder):
    sys.path.insert(0, str(Path("bench/production").resolve(strict=True)))
    sys.argv = [sys.argv[0], "--", json.dumps({"height": 64, "out": folder})]
    from materials import Materials

    scene = bpy.context.scene
    scene.render.use_simplify = False
    material = bpy.data.materials.new("scalar input")
    if material.node_tree is None:
        material.use_nodes = True
    tree = material.node_tree
    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    color = tree.nodes.new("ShaderNodeRGB").outputs[0]
    green = 189 / 255
    color.default_value = (0., green, 0., 1.)
    atlas = Materials()
    atlas.table[material.name_full] = {}
    for field in ("Roughness", "Metallic", "Base Color"):
        sock = shader.inputs[field]
        tree.links.new(color, sock)
        atlas.tile(material, sock, "Color" if field == "Base Color" else field)
    # An explicit scalar is already a value and must retain its channel.
    separated = tree.nodes.new("ShaderNodeSeparateColor")
    tree.links.new(color, separated.inputs[0])
    other = tree.nodes.new("ShaderNodeBsdfPrincipled")
    tree.links.new(separated.outputs[1], other.inputs["Roughness"])
    atlas.tile(material, other.inputs["Roughness"], "Roughness")

    size = 16
    side = atlas.bake(scene, size=size)
    data = (Path(folder) / "tiles0.tga").read_bytes()
    assert data[2] == 2 and data[16] == 24 and side == 4
    width = size * side
    row = width - 1 - size // 2 if data[17] & 32 else size // 2

    def pixel(i):
        offset = 18 + data[0] + 3 * (row * width + i * size + size // 2)
        return tuple(data[offset:offset + 3][::-1])

    y = srgb(green * .7152)
    g = srgb(green)
    expected = [(y,) * 3, (y,) * 3, (0, g, 0), (g,) * 3]
    actual = [pixel(i) for i in range(4)]
    print("Atlas RGB", actual, "expected", expected, flush=True)
    for a, b in zip(actual, expected):
        assert max(abs(u - v) for u, v in zip(a, b)) <= 1, (a, b)
    assert shader.inputs["Roughness"].links[0].from_socket == color
    print("PASS scalar RGB links, base color, explicit channel, unchanged source")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
        check(directory)
