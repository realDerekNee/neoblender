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
        part(f"ring_{i}", 'cyl(0.0075, 0.0024, segs=96) | cut(cyl(0.0062, 0.003, segs=96)) | bevel(0.0005, sel="top_rim", segs=3)', x, y, top + 0.0012, 'material("satin_titanium")')
        # A recessed barrel: a black well 1.2 mm deep under a clear, shallow dome. Inside, two thin element rings at
        # different depths and a glossy dark element with a black pupil: through the glass they read as the
        # layered optics of a real lens, not a black ball.
        bt = top + 0.0027
        part(f"barrel_{i}", "cyl(0.0064, 0.0025, segs=96) | cut(cyl(0.0053, 0.0026, segs=96), at=[(0, 0, 0.0013)])",
             x, y, top + 0.00145, 'material("soft_touch", color=#050506)')
        part(f"elem1_{i}", "torus(0.0047, 0.00022, segs=96, minor_segs=12)", x, y, bt - 0.00045,
             'material("stainless_steel", color=#3a3c42, roughness=0.25)')
        part(f"elem2_{i}", "torus(0.0033, 0.00018, segs=96, minor_segs=12)", x, y, bt - 0.00085,
             'material("stainless_steel", color=#2a2c33, roughness=0.3)')
        part(f"glass_{i}", "sphere(0.0050, segs=96) | scale((1, 1, 0.12))", x, y, bt - 0.0011,
             'material("black_glass", color=#05070e, ior=1.3, coat_weight=0, roughness=0.04)')
        part(f"pupil_{i}", "cyl(0.0016, 0.0002, segs=64)", x, y, bt - 0.00045,
             'material("black_glass", color=#010102, ior=1.1, coat_weight=0)')
        part(f"cover_{i}", "sphere(0.0056, segs=96) | scale((1, 1, 0.1))", x, y, bt,
             'material("optical_glass", ior=1.12, roughness=0.0)')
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
    """AirPods-Pro-like earbuds. One bud in its own frame: head bulb at the origin leaning toward the ear tip (-y, up),
    an oval silicone tip on a short nozzle, and a stem lofted from inside the head (a wide flare, so head and stem
    blend) down to a rounded foot with a metal mic grille. Placed twice, large and close, at different turns."""
    L = ['units("m")']
    names = []

    def ellipse_ring(cx, cy, z, rx, ry, n=48):
        return [(cx + rx * math.cos(2 * math.pi * i / n), cy + ry * math.sin(2 * math.pi * i / n), z) for i in range(n)]

    # One continuous body, head and stem in a single loft (no ball on a stick): (z, rx, ry, y-centre) in metres. The
    # head is widest just above its middle, leans toward the tip side (-y), then necks smoothly into an oval stem
    # that ends rounded.
    profile = [
        (0.0112, 0.0012, 0.0010, -0.0030),
        (0.0104, 0.0052, 0.0046, -0.0032),
        (0.0088, 0.0080, 0.0073, -0.0032),
        (0.0062, 0.0093, 0.0086, -0.0028),
        (0.0030, 0.0095, 0.0089, -0.0020),
        (0.0000, 0.0088, 0.0083, -0.0010),
        (-0.0030, 0.0072, 0.0067, 0.0002),
        (-0.0058, 0.0052, 0.0048, 0.0012),
        (-0.0082, 0.0040, 0.0036, 0.0018),
        (-0.0110, 0.0035, 0.0031, 0.0022),
        (-0.0180, 0.0033, 0.0029, 0.0027),
        (-0.0236, 0.0032, 0.0028, 0.0030),
        (-0.0256, 0.0029, 0.0025, 0.0031),
        (-0.0266, 0.0021, 0.0018, 0.0032),
        (-0.0272, 0.0011, 0.0009, 0.0032),
        (-0.0274, 0.0002, 0.0002, 0.0032),
    ]
    body_rings = [ellipse_ring(0.0, yc, z, rx, ry, n=64) for z, rx, ry, yc in profile]

    def bud(tag, euler, at):
        rx, ry, rz = euler
        tx, ty, tz = at
        place = f" | rot({f(rx)},{f(ry)},{f(rz)}) | move({f(tx)},{f(ty)},{f(tz)})"
        white = 'material("gloss_plastic", color=#f3f3f1, roughness=0.18)'
        parts = [
            ("body", "loft(rings=[" + ",".join(pts(r) for r in body_rings) + "])", white),
            ("tip", "sphere(0.0062, segs=96) | scale((1.0, 0.84, 0.6)) | rot(60, 0, 0) | move(0, -0.0124, 0.0068)",
             'material("silicone", color=#ecebe8, roughness=0.55)'),
            ("nozzle", "cyl(0.0034, 0.0060, segs=64) | rot(60, 0, 0) | move(0, -0.0094, 0.0050)", white),
            ("mesh", "sphere(0.0026, segs=48) | scale((1.0, 0.84, 0.25)) | rot(60, 0, 0) | move(0, -0.01570, 0.00873)",
             'material("soft_touch", color=#1c1c1e)'),
            ("vent", "sphere(0.0028, segs=48) | scale((0.22, 0.7, 1.0)) | move(0.0093, -0.0018, 0.0050)",
             'material("soft_touch", color=#1a1a1c)'),
            ("grille", "sphere(0.0019, segs=48) | scale((1.0, 0.85, 0.3)) | move(0, 0.0032, -0.0272)", 'material("polished_silver", roughness=0.3)'),
        ]
        for n, expr, mat in parts:
            name = f"{tag}_{n}"
            names.append(name)
            L.append(f"{name} = {expr}{place} | {mat}")

    bud("l", (-14, 10, 40), (-0.0115, 0.0, 0.046))
    bud("r", (20, -12, 214), (0.0115, 0.009, 0.042))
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
