"""Capture complex, ray-independent shader inputs as per-corner fields.

Only field data crosses the exporter boundary. BSDFs, scattering, lighting and
visibility are evaluated by the production kernel. Paths are kept as names
because evaluated node handles expire at the end of the RenderEngine callback.
"""
import numpy as np

from node_graph import Compiler, Unsupported, require


class Surface(Compiler):
    field_inputs = True

    def __init__(self):
        super().__init__(None, {})
        self.bindings = []

    def input(self, socket, shift=0):
        require(not shift, "field derivative")
        if not socket.is_linked:
            return super().input(socket)
        src = socket.links[0].from_socket
        if src.node.type == "NEW_GEOMETRY" and src.name == "Backfacing":
            # The sign depends on the incoming ray. Never store it on vertices.
            return self.coord("Backfacing")
        if socket.name in ("Normal", "Coat Normal", "Tangent"):
            if "geometric frame for linked bump" not in self.issues:
                self.issues.append("geometric frame for linked bump")
            return self.zero
        require(socket.type in ("VALUE", "VECTOR", "RGBA"), "unsupported field socket")
        binding = ([g.name for g in self.groups], socket.node.name, list(socket.node.inputs).index(socket))
        if binding not in self.bindings:
            self.bindings.append(binding)
        require(len(self.bindings) <= 16, "over 16 surface fields")
        return self.emit("corner_field", mode=self.bindings.index(binding))

    def surface(self, mat):
        node = next((o for o in mat.node_tree.nodes if o.type == "OUTPUT_MATERIAL" and o.is_active_output
                     and o.target in ("ALL", "CYCLES") and o.inputs[0].is_linked), None)
        require(node and not node.inputs[1].is_linked, "no isolated surface")
        self.issues.append("corner interpolation of grouped surface inputs")
        desc = self.compile(node.inputs[0].links[0].from_node, mat)
        principled = 1 <= len(self.leaves) <= 2 and all(leaf[0] == 0 for leaf in self.leaves)
        # A linked translucent BSDF can share the same point fields as a
        # Principled leaf. Visibility still comes from the actual closures.
        translucent = sorted(leaf[0] for leaf in self.leaves) == [0, 5]
        require(("subsurface_weight" in desc or principled or translucent) and self.bindings,
                "no bound Principled surface")
        if len(self.leaves) == 1 and "subsurface_weight" not in desc:
            import height_fields

            sources = height_fields.leaves(None, resolve(mat, self.bindings))
            require(len({name for cat, name, _ in sources if cat == "OBJECT"}) >= 2,
                    "no multiple object properties")
        for op in self.ops:
            if op[0] == "corner_field":
                op[1] += (len(self.bindings) - 1) * 16
        desc["node_graph"]["fields"] = self.bindings
        return desc


def resolve(mat, bindings):
    feeds = []
    for path, name, index in bindings:
        tree = mat.node_tree
        groups = []
        for key in path:
            group = tree.nodes[key]
            groups.append(group)
            tree = group.node_tree
        feeds.append((tree.nodes[name].inputs[index], tuple(groups)))
    return feeds


def queue(pending, materials, key, o, mat, mesh, local, normals, corners, selected, matrix, data):
    """Use the original fixed material on unsupported graphs. Report every fallback."""
    import height_fields

    record = materials.audit[key]
    if record.get("field_skip"):
        return key
    try:
        desc = Surface().surface(mat)
        feeds = resolve(mat, desc["node_graph"]["fields"])
        snap = height_fields.snapshot(o, mat, mesh, local, normals, corners, selected, matrix, data, feeds)
        require(any(k[0] in ("GEOMETRY", "OBJECT", "uv") for k in snap[0]), "no bound surface inputs")
        require(not desc.get("node_transparent"), "mixed transparent skin")
    except (Unsupported, KeyError, IndexError) as e:
        record["field_skip"] = str(e)
        return key
    if any(k == key for k, *_ in pending):
        variant = f"{key} [surface {len(pending)}]"
        materials.table[variant] = dict(materials.table[key])
        materials.audit[variant] = dict(record)
        key = variant
    pending.append((key, mat.original, snap, desc))
    return key


def pack(desc, values):
    """Fold constant fields before upload. Return only varying planes."""
    live = []
    for op in desc["node_graph"]["ops"]:
        if op[0] != "corner_field":
            continue
        index = op[1] % 16
        a = values[index]
        if np.all(a == a[0, 0]):
            op[:] = ["constant", 0, [], [a[0, 0].tolist()]]
        else:
            op[1] = len(live)
            live.append(index)
    for op in desc["node_graph"]["ops"]:
        if op[0] == "corner_field":
            op[1] += (len(live) - 1) * 16
    return live


def finish(out, materials, pending):
    import bpy
    import height_fields

    import time
    start = time.perf_counter()
    profile = []
    original = bpy.context.window.scene
    scene = bpy.data.scenes.new("Surface fields")
    cache = {}
    try:
        bpy.context.window.scene = scene
        setup = time.perf_counter() - start
        for key, mat, snap, desc in pending:
            began = time.perf_counter()
            audit = materials.audit[key]
            graph = desc["node_graph"]
            try:
                feeds = resolve(mat, graph["fields"])
                values = height_fields.evaluate(scene, mat, snap, cache, feeds)
            except (Unsupported, RuntimeError, TypeError, ValueError, KeyError, IndexError) as e:
                audit["field_skip"] = str(e)
                continue
            evaluated = time.perf_counter()
            planes = pack(desc, values)
            if planes:
                desc["node_attr"] = materials.attr_count
                materials.attr_count += 1
                with (out / f"attr{desc['node_attr']}.rgba").open("wb") as f:
                    for i in planes:
                        values[i].astype("<f4", copy=False).tofile(f)
            desc["node_instance"] = [[0.0] * 4 for _ in range(11)]
            for k in range(3):
                desc["node_instance"][k][k] = desc["node_instance"][k + 8][k] = 1.0
            materials.table[key].clear()
            materials.table[key].update(desc)
            audit.update(path="surface-fields", approximations=graph["limits"],
                         varying=len(planes), inputs=len(feeds))
            profile.append(dict(material=key, points=len(snap[1]), eval_seconds=evaluated-began,
                                pack_seconds=time.perf_counter()-evaluated))
    finally:
        cleanup = time.perf_counter()
        bpy.context.window.scene = original
        bpy.data.scenes.remove(scene)
        for tree in cache.values():
            bpy.data.node_groups.remove(tree)
    return dict(setup=setup, cleanup=time.perf_counter()-cleanup, fields=profile)
