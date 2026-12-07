"""Compare NeoBlender rig joints (ik_pose_dump) against Blender's own IK solve (bench/ik_parity.py).

  python bench/ik_compare.py blender.json neoblender.json [--segments 1-30,31-60] [--label name]

Prints, per trajectory segment and per bone: max head/tail position error (mm) and max rotation error
(deg, angle of delta_nb^T * delta_blender). Exit code 1 if any frame is >= 1 mm or >= 0.05 deg.
"""

import json
import math
import sys

import numpy as np


def load(path):
    with open(path) as fh:
        return json.load(fh)["frames"]


def angle_deg(a, b):
    # atan2 of the skew/symmetric parts: well conditioned for tiny angles (acos of the trace is not).
    r = np.asarray(a).T @ np.asarray(b)
    s = 0.5 * np.linalg.norm([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return math.degrees(math.atan2(s, 0.5 * (np.trace(r) - 1.0)))


def main():
    argv = sys.argv[1:]
    segments, label = None, ""
    if "--segments" in argv:
        i = argv.index("--segments")
        segments = [tuple(int(x) for x in s.split("-")) for s in argv[i + 1].split(",")]
        del argv[i : i + 2]
    if "--label" in argv:
        i = argv.index("--label")
        label = argv[i + 1]
        del argv[i : i + 2]
    ref, nb = load(argv[0]), load(argv[1])
    frames = sorted(set(map(int, ref)) & set(map(int, nb)))
    if segments is None:
        segments = [(min(frames), max(frames))]
    worst_pos = worst_rot = 0.0
    print(f"== {label} ({len(frames)} common frames)")
    for lo, hi in segments:
        per_bone = {}
        for f in frames:
            if f < lo or f > hi:
                continue
            rf, nf = ref[str(f)], nb[str(f)]
            rigs = [(r, r) for r in nf if r in rf]
            if not rigs and len(rf) == 1 and len(nf) == 1:
                rigs = [(next(iter(nf)), next(iter(rf)))]
            for nr, br in rigs:
                for tip, tv in nf[nr].get("__ik_targets__", {}).items():
                    bt = rf[br].get("__ik_targets__", {}).get(tip)
                    if bt is not None:
                        et = np.linalg.norm(np.subtract(tv, bt)) * 1000
                        s = per_bone.setdefault("target:" + tip, [0.0, 0.0, 0.0, None, None])
                        if et > s[0]:
                            s[0], s[3] = et, f
                for bone, nbd in nf[nr].items():
                    if bone.startswith("__"):
                        continue
                    bd = rf[br].get(bone)
                    if bd is None:
                        continue
                    eh = np.linalg.norm(np.subtract(nbd["head"], bd["head"])) * 1000
                    et = np.linalg.norm(np.subtract(nbd["tail"], bd["tail"])) * 1000
                    er = angle_deg(nbd["delta"], bd["delta"])
                    s = per_bone.setdefault(bone, [0.0, 0.0, 0.0, None, None])
                    if max(eh, et) > max(s[0], s[1]):
                        s[3] = f
                    if er > s[2]:
                        s[4] = f
                    s[0], s[1], s[2] = max(s[0], eh), max(s[1], et), max(s[2], er)
        print(f"  frames {lo}..{hi}")
        for bone, (eh, et, er, fp, fr) in per_bone.items():
            if bone.startswith("target:"):
                print(f"    {bone:12s} IK target position mismatch {eh:9.4f} mm (worst f{fp})")
                continue
            print(f"    {bone:12s} head {eh:9.4f} mm  tail {et:9.4f} mm  (worst f{fp})  rot {er:10.6f} deg (worst f{fr})")
            worst_pos, worst_rot = max(worst_pos, eh, et), max(worst_rot, er)
    print(f"  WORST joint {worst_pos:.4f} mm, rotation {worst_rot:.6f} deg")
    sys.exit(0 if worst_pos < 1.0 and worst_rot < 0.05 else 1)


main()
