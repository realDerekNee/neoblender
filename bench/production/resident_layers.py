"""Blender worker for one cold frame. The parent traces each batch on receipt."""

import gc
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import time

import bpy

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "layers"), str(HERE.parent / "first_frame")]
from layer_charts import Charts
from frame_stream import Pages, publish_batch
from inspect_scene import manifest
from layer_batch import groups


def main():
    options = json.loads(sys.argv[sys.argv.index("--") + 1])
    out = Path(options["out"])
    sc = bpy.context.scene
    graph = manifest(sc)
    with Path(bpy.data.filepath).open("rb") as f:
        graph["source_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    (out / "graph.json").write_text(json.dumps(graph, indent=2))
    batches = groups(sc) if options["share"] else [[i] for i, l in enumerate(sc.view_layers) if l.use]
    pages = Pages(out / "pages")
    world = {}
    size = sc.render.resolution_x, sc.render.resolution_y
    engine = sc.render.engine

    def view(index):
        return dict(view_layer=sc.view_layers[index].name, out=str(out / str(index)))

    consumed = set()
    for step, group in enumerate(batches):
        indices = [i for i in group if i not in consumed]
        if not indices:
            continue
        if step:
            # Some capture profiles use a staging scene to keep the viewport empty.
            if bpy.context.window.scene != sc:
                bpy.context.window.scene = sc
            os.environ["NB_BENCH_LAUNCH_NS"] = str(time.time_ns())
        sc.render.resolution_x, sc.render.resolution_y = size
        args = dict(height=options["height"], **view(indices[0]), instances=True, stream=True, exact_instance_info=True,
                    pipe_geometry=options.get("pipe_geometry", False), bulk_mesh=options.get("bulk_mesh", False),
                    direct_mesh=options.get("direct_mesh", False),
                    siblings=[view(i) for i in indices[1:]])
        extra = []
        if options.get("share_holdouts") and options["share"]:
            extra = [i for batch in batches[step+1:] for i in batch if i not in consumed]
            args["siblings"].extend(dict(view(i), subset=True) for i in extra)
        Path(args["out"]).mkdir()
        sys.argv[sys.argv.index("--") + 1] = json.dumps(args)
        for name in ("materials", "config"):
            sys.modules.pop(name, None)
        with Charts() as charts:
            state = runpy.run_path(str(HERE / "capture.py"), init_globals=dict(
                frame_pages=pages, frame_world=world, frame_charts=charts if options.get("parallel_charts") else None))
        sc.render.engine = engine
        bpy.utils.unregister_class(state["Capture"])
        payload = state["mesh_payload"]
        del state
        gc.collect()
        # No next-frame evaluation or in-flight geometry while Metal is tracing.
        indices.extend(i for i in extra if (out / str(i) / "scene.json").exists())
        consumed.update(indices)
        publish_batch(out, indices, payload)
        if sys.stdin.readline().strip() != "NEXT":
            raise RuntimeError("parent stopped before consuming the batch")


if __name__ == "__main__":
    main()
