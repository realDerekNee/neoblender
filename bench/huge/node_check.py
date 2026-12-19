"""Start the same node compiler on the studio shots without producing fallback images."""

import importlib.util
import json
import os


def check(sc, root, dest):
    import bpy

    # The sandbox grants the compiler file, not directory enumeration.
    spec = importlib.util.spec_from_file_location(
        "node_graph", root / "bench/production/node_graph.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    Compiler, Unsupported = module.Compiler, module.Unsupported

    class Capture(Compiler):
        instanced = True

    os.environ["NB_PACK_IMAGES"] = "1"
    report = {
        "motion": sc.render.use_motion_blur,
        "active_layers": [layer.name for layer in sc.view_layers if layer.use],
        "camera": sc.camera.name,
        "frame": sc.frame_current,
        "composite": sc.render.use_compositing,
        "programs": {},
        "unsupported": {},
        "no_surface": [],
        "hair": [],
        "rough_glass": [],
        "script_fail": bpy.app.autoexec_fail,
    }
    if report["script_fail"]:
        raise ValueError("rig error")
    images = {}
    # Static, file-level coverage only. A material slot does not establish
    # visibility and this check never bypasses a render or a layer.
    bindings = {
        slot.material.name_full: slot.material
        for ob in sc.objects
        for slot in ob.material_slots
        if slot.material
    }
    for name, mat in sorted(bindings.items()):
        if not mat.node_tree:
            report["no_surface"].append(name)
            continue
        outputs = [
            n
            for n in mat.node_tree.nodes
            if n.type == "OUTPUT_MATERIAL"
            and n.is_active_output
            and n.target in ("CYCLES", "ALL")
        ]
        outputs.sort(key=lambda n: n.target != "CYCLES")
        shader = next(
            (
                sock.links[0].from_node
                for n in outputs
                for sock in n.inputs[:2]
                if sock.is_linked
            ),
            None,
        )
        if not shader:
            report["no_surface"].append(name)
            continue
        for n in mat.node_tree.nodes:
            if n.type in ("BSDF_HAIR", "BSDF_HAIR_PRINCIPLED"):
                report["hair"].append([name, n.type, getattr(n, "model", "")])
            if n.type == "BSDF_GLASS":
                r = n.inputs["Roughness"]
                report["rough_glass"].append(
                    [name, "linked" if r.is_linked else r.default_value]
                )
        c = Capture(dest, images)
        try:
            result = c.compile(shader, mat)
            graph = result["node_graph"]
            report["programs"][name] = {
                "ops": len(graph["ops"]),
                "leaves": [l[0] for l in graph["leaves"]],
                "limits": graph["limits"],
            }
        except (Unsupported, KeyError, ValueError, TypeError, AttributeError) as e:
            report["unsupported"][name] = str(e)
    report["atlas_bytes"] = sum(n * 16 for _, n in images.values())
    report["slots"] = len(bindings)
    print("RESULT", json.dumps({"coverage": report}), flush=True)
