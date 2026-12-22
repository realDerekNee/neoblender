"""Offline Blender metadata check. No rendering, device selection or project writes."""
from pathlib import Path
import hashlib
import json
import sys

import bpy

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "integrated"))
import cycles_policy
import raw_passes

assert bpy.app.background and bpy.app.build_hash == b"02f0899d78e3"
root = Path(sys.argv[-2])
report = {}
for job in json.loads((here/"suite.json").read_text())["development"]:
    if job["backend"] != "instance":
        continue
    path = root/job["source"]
    def digest():
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    assert digest() == job["source_sha256"]
    doc = {"source":digest()}
    for reference in (False,True):
        assert bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False) == {"FINISHED"}
        sc = bpy.context.scene
        cycles_policy.configure(sc,reference)
        for layer in sc.view_layers:
            if layer.use:
                layer.update_render_passes()
        graph = sc.compositing_node_group
        before = []
        if sc.render.use_compositing and graph:
            for link in graph.links:
                if link.from_node.type=="R_LAYERS" and link.from_socket.name=="Noisy Image":
                    dst = link.to_socket
                    default=getattr(dst,"default_value",None)
                    before.append(dict(enabled=link.from_socket.enabled and not link.from_socket.is_unavailable,
                                       destination=[dst.node.name,dst.identifier],
                                       default=list(default) if hasattr(default,"__len__") else default,
                                       mode=getattr(dst.node,"blend_type",None),
                                       factor=dst.node.inputs["Factor"].default_value if dst.node.type=="MIX" else None))
        mapped = raw_passes.bind(sc,reference)
        bpy.context.view_layer.update()
        doc["raw" if reference else "timed"]=dict(
            consumers=raw_passes.receipt(mapped,reference),pre=before,
            effective=[link.from_socket.name for _,dst in mapped for link in dst.links],
            controls=[sc.name,sc.camera.name,sc.frame_current,sc.view_settings.view_transform,
                      sc.view_settings.exposure,sc.cycles.film_exposure,
                      [[v.name,v.use,v.samples] for v in sc.view_layers]])
    assert doc["raw"]["consumers"]==doc["timed"]["consumers"]
    assert doc["raw"]["controls"]==doc["timed"]["controls"]
    assert digest()==doc["source"]
    report[job["id"]]=doc
Path(sys.argv[-1]).write_text(json.dumps(report,indent=2)+"\n")
