#!/usr/bin/env python3
"""Detailed product models for the Apple comparison (round 1, v2): a Pro-style phone and a pair of earbuds.

    python3 bench/studio/models_v2.py OUT_DIR    -> phone2.base.nb / .subject, buds.base.nb / .subject
"""
import math
import sys
from pathlib import Path


def f(v):
    return f"{v:.6f}".rstrip("0").rstrip(".")


def pts(ps):
    return "[" + ",".join("(" + ",".join(f(c) for c in p) + ")" for p in ps) + "]"


def rounded_rect(w, h, r, n=12):
    out = []
    for cx, cy, a0 in [(w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)]:
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            out.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return out


def phone2():
    # Built lying flat (x width, y height, z thickness; +z = back), stood up by rot(90,0,0) about the origin and
    # lifted so it rests on z = 0. rot after move turns the whole part rigidly.
    W, H, T, R = 0.0715, 0.1466, 0.00825, 0.0105
    up = f" | rot(90,0,0) | move(0, 0, {f(H/2)})"
    L = ['units("m")']
    names = []

    def part(name, expr, x, y, z, mat):
        names.append(name)
        L.append(f"{name} = {expr} | move({f(x)}, {f(y)}, {f(z)}){up} | {mat}")

    COLOR = "#3e4f63"
    part("frame", f'extrude(pts={pts(rounded_rect(W, H, R))}, h={f(T)}) | bevel(0.0007, sel="top_rim", segs=3) | bevel(0.0007, sel="bottom_rim", segs=3)', 0, 0, 0, 'material("satin_titanium")')
    inset = rounded_rect(W - 0.002, H - 0.002, R - 0.001)
    part("back", f"extrude(pts={pts(inset)}, h=0.0004)", 0, 0, T / 2 + 0.0002, f'material("matte_glass", color={COLOR})')
    part("screen", f"extrude(pts={pts(inset)}, h=0.0004)", 0, 0, -(T / 2 + 0.0002), 'material("black_glass")')
    # Camera plateau: the same glass, polished.
    px, py = -W / 2 + 0.004 + 0.0178, H / 2 - 0.004 - 0.018
    pz = T / 2 + 0.0004 + 0.0006
    part("plateau", f'extrude(pts={pts(rounded_rect(0.0356, 0.036, 0.0088))}, h=0.0012) | bevel(0.0005, sel="top_rim", segs=3)', px, py, pz, f'material("matte_glass", color={COLOR}, roughness=0.12)')
    top = pz + 0.0006
    for i, (dx, dy) in enumerate([(-0.0087, 0.0088), (-0.0087, -0.0088), (0.0089, 0.0)]):
        x, y = px + dx, py + dy
        # Stack (from the plateau top): ring 0..2.4 mm, barrel 0.2..2.7 mm (rises above the ring), then the cover
        # glass, an inner element and the pupil, each 0.3 mm on the last.
        part(f"ring_{i}", 'cyl(0.0075, 0.0024, segs=96) | bevel(0.0005, sel="top_rim", segs=3)', x, y, top + 0.0012, 'material("satin_titanium")')
        part(f"barrel_{i}", "cyl(0.0064, 0.0025, segs=96)", x, y, top + 0.00145, 'material("soft_touch")')
        part(f"lens_{i}", "cyl(0.0057, 0.0003, segs=96)", x, y, top + 0.00285, 'material("black_glass", ior=1.15, coat_weight=0, roughness=0.04)')
        part(f"elem_{i}", "cyl(0.0040, 0.0003, segs=96)", x, y, top + 0.00315, 'material("black_glass", color=#141d3a, ior=1.2, coat_weight=0, roughness=0.03)')
        part(f"pupil_{i}", "cyl(0.0019, 0.0003, segs=64)", x, y, top + 0.00345, 'material("black_glass", color=#020306, ior=1.1, coat_weight=0, roughness=0.02)')
    part("flash", "cyl(0.0024, 0.0006, segs=48)", px + 0.0089, py + 0.0106, top + 0.0003, 'material("gloss_plastic", color=#efe6cf)')
    part("lidar", "cyl(0.0027, 0.0006, segs=48)", px + 0.0089, py - 0.0106, top + 0.0003, 'material("black_glass")')
    part("mic", "cyl(0.0006, 0.0003, segs=24)", px + 0.0005, py + 0.0001, top + 0.00015, 'material("soft_touch")')
    # Buttons on the frame's flat sides.
    for name, side, yc, ln, mat in [
        ("action", -1, H / 2 - 0.027, 0.0075, 'material("satin_titanium")'),
        ("vol_up", -1, H / 2 - 0.041, 0.011, 'material("satin_titanium")'),
        ("vol_dn", -1, H / 2 - 0.055, 0.011, 'material("satin_titanium")'),
        ("power", 1, H / 2 - 0.046, 0.017, 'material("satin_titanium")'),
        ("capture", 1, H / 2 - 0.088, 0.0145, 'material("sapphire")'),
    ]:
        part(name, f'box(0.0012, {f(ln)}, 0.0028) | bevel(0.0005, sel="all", segs=2)', side * (W / 2 + 0.0004), yc, 0, mat)
    return "\n".join(L), "[" + ",".join(f'"{n}"' for n in names) + "]"


def buds():
    # One earbud in its own frame (head at the origin, stem down), placed twice with different turns.
    L = ['units("m")']
    names = []

    def bud(tag, euler, at):
        rx, ry, rz = euler
        tx, ty, tz = at
        place = f" | rot({f(rx)},{f(ry)},{f(rz)}) | move({f(tx)},{f(ty)},{f(tz)})"
        parts = [
            ("head", "sphere(0.0105, segs=96) | scale((1.0, 0.84, 0.92))", 'material("gloss_plastic", color=#f4f4f2)'),
            ("tip", "sphere(0.0080, segs=64) | scale((1.0, 1.0, 0.6)) | rot(90,0,0) | move(0, -0.0088, 0.0012)", 'material("silicone", color=#e9e9e6, roughness=0.6)'),
            ("vent", "sphere(0.0034, segs=48) | scale((1, 1, 0.3)) | rot(90,0,0) | move(0, -0.0128, 0.0012)", 'material("soft_touch", color=#2a2a2c)'),
            ("grille", "sphere(0.0026, segs=48) | scale((1, 0.55, 0.28)) | rot(0, 62, 0) | move(0.0088, 0.0015, 0.0042)", 'material("soft_touch", color=#1b1b1d)'),
            ("stem", 'cyl(0.0031, 0.022, segs=64) | bevel(0.0013, sel="bottom_rim", segs=4) | rot(-12, 0, 0) | move(0, 0.0034, -0.0175)', 'material("gloss_plastic", color=#f4f4f2)'),
            ("cap", "cyl(0.00318, 0.0011, segs=64) | rot(-12, 0, 0) | move(0, 0.0055, -0.0262)", 'material("polished_silver")'),
            ("sensor", "sphere(0.0011, segs=32) | scale((1, 1, 0.35)) | rot(0, 90, 0) | move(0.0029, 0.0028, -0.0105)", 'material("black_glass")'),
        ]
        for n, expr, mat in parts:
            name = f"{tag}_{n}"
            names.append(name)
            L.append(f"{name} = {expr}{place} | {mat}")

    bud("l", (-24, 8, 32), (-0.019, 0.0, 0.052))
    bud("r", (18, -6, 205), (0.018, 0.012, 0.046))
    return "\n".join(L), "[" + ",".join(f'"{n}"' for n in names) + "]"


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/studio")
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in {"phone2": phone2, "buds": buds}.items():
        body, subject = fn()
        (out / f"{name}.base.nb").write_text(body + "\n")
        (out / f"{name}.subject").write_text(subject + "\n")
        print(out / f"{name}.base.nb")


if __name__ == "__main__":
    main()
