"""Separate the tangent transform from lighting and self-occlusion on the original sphere."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path("target/normal_probe").resolve()
CASES = ("mapped", "normal", "flat", "diffuse", "world", "mapped-off", "diffuse-off", "world-off")
SEEDS = (42, 83, 149, 211, 307, 433, 547, 641)


def scene(name):
    import bpy
    import scenes

    sc = scenes.setup("NormalMap")
    nt = bpy.data.materials["Material_NormalMap"].node_tree
    n, p, out = [
        next(x for x in nt.nodes if x.type == k) for k in ("NORMAL_MAP", "BSDF_PRINCIPLED", "OUTPUT_MATERIAL")
    ]
    if name.endswith("-off"):
        bpy.data.materials["Material_NormalMap"].cycles.use_bump_map_correction = False
    if name == "normal":
        # Encode the signed XYZ explicitly so dark lobes and negative channels survive.
        scale = nt.nodes.new("ShaderNodeVectorMath")
        scale.operation = "SCALE"
        scale.inputs["Scale"].default_value = 0.5
        nt.links.new(n.outputs[0], scale.inputs[0])
        add = nt.nodes.new("ShaderNodeVectorMath")
        add.operation = "ADD"
        nt.links.new(scale.outputs[0], add.inputs[0])
        add.inputs[1].default_value = (0.5, 0.5, 0.5)
        emit = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(add.outputs[0], emit.inputs[0])
        nt.links.new(emit.outputs[0], out.inputs[0])
    elif name == "flat":
        n.inputs["Strength"].default_value = 0
    elif name.startswith("diffuse"):
        d = nt.nodes.new("ShaderNodeBsdfDiffuse")
        d.inputs["Color"].default_value = p.inputs["Base Color"].default_value
        nt.links.new(n.outputs[0], d.inputs["Normal"])
        nt.links.new(d.outputs[0], out.inputs[0])
    elif name.startswith("world"):
        for obj in sc.objects:
            if obj.type == "LIGHT":
                obj.hide_render = True
    return sc


def blender(mode):
    sys.path.insert(0, str(HERE))
    import scenes

    for name in CASES:
        d = ROOT / name
        d.mkdir(exist_ok=True, parents=True)
        sc = scene(name)
        if mode == "reference":
            scenes.references(sc, d, 64, 128, SEEDS)
        else:
            scenes.capture(d, 128)


def metal(binary, tag):
    if Path("../../.gpu-bench.lock").read_text().strip() != str(os.getppid()):
        raise RuntimeError("missing GPU lease")
    for name in CASES:
        d = ROOT / name
        job = {
            "out": str(d),
            "spp": 64,
            "seed": 117,
            "ref": True,
            "probe": True,
            "tag": tag,
            "height": 128,
            "runs": len(SEEDS),
        }
        env = dict(os.environ, NB_ADAPTIVE="0", NB_RENDER_CORE="1", NB_DUMP_AOV=str(d / "probe"))
        proc = subprocess.run(
            [binary, json.dumps(job)],
            check=False,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        (d / (tag + ".log")).write_text(proc.stdout)
        proc.check_returncode()
        (meta,) = [json.loads(s[7:]) for s in proc.stdout.splitlines() if s.startswith("RESULT ")]
        assert meta["seeds"] == [117 + 41 * i for i in range(len(SEEDS))]
        assert meta["device"] == "metal" and meta["denoiser"] == "none"
        meta["binary_sha256"] = hashlib.sha256(Path(binary).read_bytes()).hexdigest()
        (d / (tag + ".json")).write_text(json.dumps({"job": job, "result": meta}))
        print(name, meta["seeds"], flush=True)


if __name__ == "__main__":
    if "--" in sys.argv:
        blender(sys.argv[-1])
    else:
        # Take a single lease for capture and the multi-seed GPU run.
        if Path("../../.gpu-bench.lock").read_text().strip() != str(os.getppid()):
            raise RuntimeError("missing GPU lease")
        subprocess.run(
            [
                "/Applications/Blender.app/Contents/MacOS/Blender",
                "-b",
                "--factory-startup",
                "-Y",
                "-t",
                "3",
                "--python-exit-code",
                "1",
                "-P",
                __file__,
                "--",
                "capture",
            ],
            check=True,
        )
        from render import BINARY

        if len(sys.argv) > 1:
            metal(sys.argv[1], "before")
        metal(BINARY, "after")
