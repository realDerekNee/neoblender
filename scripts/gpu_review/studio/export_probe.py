"""Re-export registered source vertices only. No path tracing, denoising or timing."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import project_stills as s
import projects as p
from plan import check, data, digest, write
from verify_ci import CONTEXT

# Original asset index and triangle offset. Last pair of descriptors in Junk Shop
# is a different command, recorded separately from the 8,192-triangle cohorts.
PARTS = {"monster": {"mask": [(6, 8192)], "sheet": [(8, 0)]},
         "junk-shop": {"pipes": [(1, 0)], "gears": [(5, 0)], "stoplight": [(17, 0), (18, 0)]}}


def export(key, base, artifacts, out):
    old = data(base / "summary.json")
    out.mkdir()
    doc = dict(scene=key, phase="capture", tickets={}, original=digest(base / "summary.json"))
    with tempfile.TemporaryDirectory(dir=out) as path:
        tmp = Path(path)
        ctx = s.Still(p.SCENES[key], 0, out, tmp, None, p.BLENDER, tmp)
        ctx.summary, ctx.scratch, ctx.temp = doc, tmp, tmp
        ctx.target = doc["target"] = p.TARGETS[key]
        src, doc["inputs"] = p.project(CONTEXT, p.SCENES[key], tmp)
        ctx.source, ctx.cfg["blend"] = src, str(src)
        ctx.cfg["scratch"] = ctx.env["TMPDIR"] = str(tmp)
        ctx.env.update(s.FLAGS, NB_INSTANCED_ARCHIVES=str(tmp / "archives"), NB_CACHE_DIR=str(tmp / "cache"))
        ctx.huge = s.prepare_worker(artifacts, tmp, doc)
        ctx.queue = s.SceneQueue(CONTEXT, out)
        ctx.queue.report = doc
        ctx.transport = old["transport"]
        check(all(doc[k] == old[k] for k in ("inputs", "mesh_sha256", "bulk_mesh", "target"))
              and digest(p.BLENDER) == old["blender_sha256"], "incompatible geometry source")
        ctx.capture()
        layer, = ctx.layers.values()
        layer = Path(layer)
        meta = data(layer / "native.json")
        orig = data(base / "layer-0-native.json")
        check(all(meta[k] == orig[k] for k in ("assets", "frame", "camera", "view_layer"))
              and doc["saved_camera"] == old["saved_camera"], "changed asset order, ranges or camera")
        doc.update(native=digest(layer / "native.json"), previous_native=digest(base / "layer-0-native.json"),
                   parts={}, bytes=(layer / "corners.bin").stat().st_size, stream=digest(layer / "corners.bin"))
        with (layer / "corners.bin").open("rb") as f:
            for label, pieces in PARTS[key].items():
                packet = out / (label + ".bin")
                rows = []
                with packet.open("xb") as dst:
                    for i, offset in pieces:
                        a = meta["assets"][i]
                        count = min(8192, a["count"] - offset)
                        check(not a["stride"] and count > 0, "invalid asset")
                        start = (a["base"] + 3 * offset) * 32
                        f.seek(start)
                        payload = f.read(count * 96)
                        check(len(payload) == count * 96, "short read")
                        dst.write(payload)
                        rows.append(dict(asset=i, name=a["name"], triangles=count, start=start))
                doc["parts"][label] = dict(descriptors=rows, sha256=digest(packet))
        write(out / "export.json", doc)
        print(key, doc["native"] == doc["previous_native"], doc["parts"])


if __name__ == "__main__":
    name, folder, build = sys.argv[1:]
    root = Path(folder).resolve()
    export(name, root / "work" / name / "capture", Path(build).resolve(), root / "BLAS" / name)
