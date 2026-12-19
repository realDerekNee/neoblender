"""Blender-side inspection. Run with -b --factory-startup -Y source.blend -P ... -- graph.json."""

import json
import sys
from pathlib import Path

import bpy


def collections(node, path=()):
    path = (*path, node.name)
    if node.exclude or node.holdout or node.indirect_only or node.collection.hide_render:
        yield {
            "path": path,
            "exclude": node.exclude,
            "holdout": node.holdout,
            "indirect_only": node.indirect_only,
            "hide_render": node.collection.hide_render,
        }
    for child in node.children:
        yield from collections(child, path)


def layer(v):
    passes = [p[9:] for p in dir(v) if p.startswith("use_pass_") and getattr(v, p)]
    for name in ("volume_direct", "volume_indirect", "shadow_catcher"):
        if getattr(v.cycles, "use_pass_" + name, False):
            passes.append(name)
    return {
        "name": v.name,
        "enabled": v.use,
        "passes": passes,
        "aovs": [(a.name, a.type) for a in v.aovs],
        "crypto_depth": v.pass_cryptomatte_depth,
        "denoising_data": v.cycles.denoising_store_passes,
        "collections": list(collections(v.layer_collection)),
        "override": v.material_override.name if v.material_override else None,
    }


def value(sock):
    val = getattr(sock, "default_value", None)
    if val is None or isinstance(val, (int, float, str)):
        return val
    if hasattr(val, "name"):
        return val.name
    return list(val)


def graph(tree):
    if not tree:
        return {}
    nodes = {}
    for n in tree.nodes:
        if n.type == "FRAME":
            continue
        props = {
            p.identifier: getattr(n, p.identifier)
            for p in n.bl_rna.properties
            if p.type in ("ENUM", "FLOAT", "INT", "BOOLEAN", "STRING")
            and p.identifier not in bpy.types.Node.bl_rna.properties
            and not getattr(p, "is_array", False)
            and not getattr(p, "is_enum_flag", False)
        }
        nodes[n.name] = {
            "op": n.bl_idname,
            "mute": n.mute,
            "props": props,
            "inputs": [
                {
                    "name": i.name,
                    "identifier": i.identifier,
                    "enabled": i.enabled,
                    "type": i.type,
                    "value": value(i),
                    "link": next(
                        ([e.from_node.name, e.from_socket.identifier] for e in i.links if not e.is_muted),
                        None,
                    ),
                }
                for i in n.inputs
            ],
            "outputs": {o.identifier: [o.name, o.type, value(o)] for o in n.outputs if o.is_linked},
            "bypass": {e.to_socket.identifier: list(n.inputs).index(e.from_socket) for e in n.internal_links},
        }
        if n.bl_idname in ("CompositorNodeHueCorrect", "CompositorNodeCurveRGB"):
            mapping = n.mapping
            mapping.initialize()
            nodes[n.name]["curves"] = [
                [mapping.evaluate(c, k / 1024) for k in range(1025)] for c in mapping.curves
            ]
        if n.bl_idname == "CompositorNodeMask":
            mask = getattr(n, "mask", None) or getattr(n, "id", None)
            if mask:
                nodes[n.name]["mask"] = [
                    {
                        "alpha": l.alpha,
                        "invert": l.invert,
                        "blend": l.blend,
                        "splines": [
                            {
                                "cyclic": s.use_cyclic,
                                "points": [
                                    [
                                        list(p.handle_left),
                                        list(p.co),
                                        list(p.handle_right),
                                        p.weight,
                                    ]
                                    for p in s.points
                                ],
                            }
                            for s in l.splines
                        ],
                    }
                    for l in mask.layers
                    if not l.hide_render
                ]
        if getattr(n, "node_tree", None):
            nodes[n.name]["group"] = graph(n.node_tree)
        if getattr(n, "scene", None):
            nodes[n.name]["scene"] = n.scene.name
        if getattr(n, "image", None):
            nodes[n.name]["image"] = n.image.name
    return nodes


def manifest(sc):
    r = sc.render
    return {
        "blender": bpy.app.version_string,
        "scene": sc.name,
        "frame": sc.frame_current,
        "camera": sc.camera.name if sc.camera else None,
        "engine": r.engine,
        "size": [r.resolution_x, r.resolution_y, r.resolution_percentage],
        "transparent": r.film_transparent,
        "compositing": r.use_compositing,
        "layers": [layer(v) for v in sc.view_layers],
        "graph": graph(sc.compositing_node_group),
        "catchers": [o.name for o in sc.objects if o.is_shadow_catcher],
        "linked": [o.name for o in sc.objects if o.light_linking.receiver_collection],
    }


if __name__ == "__main__":
    target = Path(sys.argv[sys.argv.index("--") + 1])
    target.write_text(json.dumps(manifest(bpy.context.scene), indent=2, ensure_ascii=False))
