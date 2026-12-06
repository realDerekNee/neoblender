"""Dump Blender's own posed armature joints per frame (IK reference for NeoBlender parity).

Run inside Blender:
  blender -b scene.blend --python bench/ik_parity.py -- --out ref.json [--frames 0 60]
  blender -b --python bench/ik_parity.py -- --script setup.py --out ref.json [--frames 0 40]

With --script the bpy setup script is executed first (in the output file's directory, so any files it
writes land there). Every armature in the scene is dumped; IK constraints are evaluated by Blender
itself, so make sure they are live (not muted / not baked) in the input.

Output JSON: {"frames": {"<f>": {"<armature>": {"<bone>": {head, tail, matrix, rest, delta}}}}}
  head/tail : world-space posed joint positions
  matrix    : world-space posed bone matrix (4x4, row-major)
  rest      : world-space rest bone matrix (4x4, row-major)
  delta     : world-space rotation taking the rest bone frame to the posed one (3x3, row-major)
"""

import json
import os
import sys

import bpy


def _args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    out, script, frames = None, None, None
    i = 0
    while i < len(argv):
        if argv[i] == "--out":
            out = argv[i + 1]
            i += 2
        elif argv[i] == "--script":
            script = argv[i + 1]
            i += 2
        elif argv[i] == "--frames":
            frames = (int(argv[i + 1]), int(argv[i + 2]))
            i += 3
        else:
            raise SystemExit(f"unknown argument {argv[i]}")
    if out is None:
        raise SystemExit("--out is required")
    return os.path.abspath(out), script, frames


def _rows(m):
    return [list(map(float, row)) for row in m]


def main():
    out, script, frames = _args()
    if script:
        prev = os.getcwd()
        os.chdir(os.path.dirname(out))
        try:
            code = open(script).read()
            exec(compile(code, script, "exec"), {"__name__": "__main__", "__file__": script})
        finally:
            os.chdir(prev)
    scene = bpy.context.scene
    f0, f1 = frames if frames else (scene.frame_start, scene.frame_end)
    arms = [o for o in scene.objects if o.type == "ARMATURE"]
    iks = []
    for arm in arms:
        for pb in arm.pose.bones:
            for c in pb.constraints:
                if c.type == "IK":
                    iks.append(
                        dict(
                            armature=arm.name,
                            bone=pb.name,
                            mute=c.mute,
                            chain_count=c.chain_count,
                            iterations=c.iterations,
                            use_tail=c.use_tail,
                            use_stretch=c.use_stretch,
                            pole=c.pole_target.name if c.pole_target else None,
                            pole_angle=c.pole_angle,
                            solver=arm.pose.ik_solver,
                        )
                    )
    data = {"blender": bpy.app.version_string, "ik_constraints": iks, "frames": {}}
    for f in range(f0, f1 + 1):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        fr = {}
        for arm in arms:
            mw = arm.matrix_world
            bones = {}
            for pb in arm.pose.bones:
                pose = mw @ pb.matrix
                rest = mw @ pb.bone.matrix_local
                delta = pose.to_3x3().normalized() @ rest.to_3x3().normalized().inverted()
                bones[pb.name] = dict(
                    head=list(mw @ pb.head),
                    tail=list(mw @ pb.tail),
                    matrix=_rows(pose),
                    rest=_rows(rest),
                    delta=_rows(delta),
                )
            for pb in arm.pose.bones:
                for c in pb.constraints:
                    if c.type == "IK" and c.target is not None:
                        bones.setdefault("__ik_targets__", {})[pb.name] = list(c.target.matrix_world.translation)
            fr[arm.name] = bones
        data["frames"][str(f)] = fr
    with open(out, "w") as fh:
        json.dump(data, fh)
    print(f"ik_parity: wrote {len(data['frames'])} frames for {len(arms)} armature(s) -> {out}")


main()
