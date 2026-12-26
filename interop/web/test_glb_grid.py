"""glb_grid.py on small made-up GLBs (no Blender, no gltfpack needed): python3 interop/web/test_glb_grid.py"""
import json
import math
import os
import struct
import tempfile
import unittest
from array import array

from glb_grid import fold, MIN_STEPS, _read, _rotate, read_glb, regrid, regrid_file, write_glb


def scene(meshes, nodes, animations=None):
    """meshes: [(positions, indices)], nodes: glTF nodes. Returns (gltf, blob)."""
    blob, views, accs, out = bytearray(), [], [], []
    for pos, idx in meshes:
        p, i = array("f", [c for v in pos for c in v]), array("H", idx)
        for data, target in ((p, 34962), (i, 34963)):
            blob.extend(b"\0" * (-len(blob) % 4))
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data) * data.itemsize, "target": target})
            blob.extend(data.tobytes())
        accs.append({"bufferView": len(views) - 2, "componentType": 5126, "type": "VEC3", "count": len(pos),
                     "min": [min(p[k::3]) for k in range(3)], "max": [max(p[k::3]) for k in range(3)]})
        accs.append({"bufferView": len(views) - 1, "componentType": 5123, "type": "SCALAR", "count": len(idx)})
        out.append({"primitives": [{"attributes": {"POSITION": len(accs) - 2}, "indices": len(accs) - 1}]})
    g = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "accessors": accs,
         "meshes": out, "nodes": nodes, "scenes": [{"nodes": list(range(len(nodes)))}]}
    if animations:
        g["animations"] = animations
    return g, blob


def world(g, blob):
    """Every node's triangles in the scene, corner by corner: {name: [xyz, ...]}."""
    parents = {c for n in g["nodes"] for c in n.get("children", [])}
    res = {}

    def walk(i, path, name):
        n = g["nodes"][i]
        name = n.get("name") or name
        path = [n] + path
        if "mesh" in n:
            for p in g["meshes"][n["mesh"]]["primitives"]:
                v = _read(g, blob, p["attributes"]["POSITION"], 3)
                for k in _read(g, blob, p["indices"], 1):
                    q = list(v[k * 3:k * 3 + 3])
                    for m in path:
                        q = _rotate(m.get("rotation", [0, 0, 0, 1]), [a * b for a, b in zip(q, m.get("scale", [1, 1, 1]))])
                        q = [a + b for a, b in zip(q, m.get("translation", [0, 0, 0]))]
                    res.setdefault(name, []).append(q)
        for c in n.get("children", []):
            walk(c, path, name)

    for i in range(len(g["nodes"])):
        if i not in parents:
            walk(i, [], None)
    return res


# A cable modelled 300 units long and scaled down, and a 2 cm bead modelled in metres, far from its origin.
CABLE = ([(-150, 0, 0), (150, 0, 0), (0, 2, 0), (0, 2, 3)], [0, 1, 2, 0, 1, 3])
BEAD = ([(5, 1, 1), (5.02, 1, 1), (5, 1.02, 1), (5, 1, 1.02)], [0, 1, 2, 0, 1, 3, 0, 2, 3])
TURN = [0, math.sin(0.4), 0, math.cos(0.4)]


class GlbGrid(unittest.TestCase):
    def close(self, a, b, tol):
        self.assertEqual(a.keys(), b.keys())
        for k in a:
            self.assertEqual(len(a[k]), len(b[k]), k)
            for p, q in zip(a[k], b[k]):
                self.assertLess(max(abs(x - y) for x, y in zip(p, q)), tol, k)

    def test_small_props_keep_their_shape(self):
        g, blob = scene([CABLE, BEAD], [{"name": "cable", "mesh": 0, "scale": [0.02] * 3},
                                        {"name": "bead", "mesh": 1, "rotation": TURN, "translation": [1, 2, 3], "scale": [1, 2, 1]}])
        before = world(g, blob)
        self.assertLess(0.02 / (300 / 65535), 5, "as it came, the bead is a few steps wide")
        stats = regrid(g, blob)
        self.close(before, world(g, blob), 1e-5)
        spans = [max(b - a for a, b in zip(x["min"], x["max"])) for x in g["accessors"] if x["type"] == "VEC3"]
        self.assertGreaterEqual(min(spans) / max(spans) * 65535, MIN_STEPS)
        self.assertEqual((stats["zero_area"], stats["regridded"]), (0, 2))

    def test_no_triangles_without_area(self):
        # The second mesh's last two triangles: one point three times, and a sliver thinner than the grid.
        pos = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0.5, 1e-7, 0)]
        g, blob = scene([CABLE, (pos, [0, 1, 2, 1, 1, 1, 0, 3, 1]), (pos, [0, 0, 1])],
                        [{"name": "cable", "mesh": 0}, {"name": "card", "mesh": 1}, {"name": "gone", "mesh": 2}])
        stats = regrid(g, blob)
        self.assertEqual((stats["triangles"], stats["zero_area"]), (6, 3))
        w = world(g, blob)
        self.assertEqual({k: len(v) for k, v in w.items()}, {"cable": 6, "card": 3})
        # The mesh left without triangles is gone, its node stays, and the others still find theirs.
        self.assertEqual(len(g["meshes"]), 2)
        self.assertNotIn("mesh", g["nodes"][2])

    def test_children_and_animation_stay_put(self):
        # A parent with a child, and an animated node: the mesh moves one node down, with the node's extras.
        g, blob = scene([CABLE, BEAD], [{"name": "parent", "mesh": 0, "scale": [0.02] * 3, "children": [1], "extras": {"nb_page": 2}},
                                        {"name": "bead", "mesh": 1}, {"name": "spin", "mesh": 1}],
                        [{"channels": [{"sampler": 0, "target": {"node": 2, "path": "scale"}}], "samplers": []}])
        g["scenes"][0]["nodes"] = [0, 2]
        before = world(g, blob)
        regrid(g, blob)
        self.close(before, world(g, blob), 1e-4)
        self.assertEqual(g["nodes"][0]["scale"], [0.02] * 3)
        self.assertNotIn("scale", g["nodes"][2])
        self.assertEqual(g["nodes"][g["nodes"][0]["children"][1]]["extras"], {"nb_page": 2})

    def test_meshes_that_share_positions_move_together(self):
        g, blob = scene([CABLE, BEAD], [{"name": "a", "mesh": 1}, {"name": "b", "mesh": 2, "scale": [3] * 3}, {"name": "cable", "mesh": 0}])
        g["meshes"].append({"primitives": [dict(g["meshes"][1]["primitives"][0], material=1)]})
        before = world(g, blob)
        regrid(g, blob)
        self.close(before, world(g, blob), 1e-4)

    def test_extra_nodes_fold_into_the_mesh(self):
        # What gltfpack makes of a regridded scene: part > grid node > mesh. An animated part and a part with a name stay.
        g, blob = scene([CABLE, BEAD], [{"name": "cable", "children": [3]}, {"name": "spin", "children": [4]}, {"name": "bare", "mesh": 1},
                                        {"translation": [1, 2, 3], "scale": [64] * 3, "children": [5], "extras": {"nb_page": 1}},
                                        {"scale": [2] * 3, "children": [6]},
                                        {"translation": [0.5, 0, 0], "scale": [0.25] * 3, "mesh": 0}, {"mesh": 1}],
                        [{"channels": [{"sampler": 0, "target": {"node": 1, "path": "scale"}}], "samplers": []}])
        g["scenes"][0]["nodes"] = [0, 1, 2]
        before = world(g, blob)
        self.assertEqual(fold(g), 2)
        self.close(before, world(g, blob), 1e-6)
        self.assertEqual(len(g["nodes"]), 5)
        cable = g["nodes"][g["nodes"][0]["children"][0]]
        self.assertEqual((cable["translation"], cable["scale"], cable["extras"]), ([33, 2, 3], [16] * 3, {"nb_page": 1}))
        self.assertEqual(g["nodes"][g["animations"][0]["channels"][0]["target"]["node"]]["name"], "spin")

    def test_file_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.glb"), os.path.join(d, "b.glb")
            write_glb(a, *scene([CABLE], [{"name": "cable", "mesh": 0}]))
            regrid_file(a, b)
            with open(b, "rb") as f:
                head = f.read(20)
            self.assertEqual(struct.unpack("<I", head[8:12])[0], os.path.getsize(b))
            g, blob = read_glb(b)
            self.assertEqual(g["buffers"][0]["byteLength"], len(blob))
            json.dumps(g)


if __name__ == "__main__":
    unittest.main()
