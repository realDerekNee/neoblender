#!/usr/bin/env python3
"""Product scenes for the studio renderer benchmarks (round 1).

Each scene is plain NeoBlender DSL with no lights, world or camera of its own: `shot(...)` (appended per
variant) brings them. `--bare` writes the subject with the scene an agent typically writes without shot():
a floor plane, env("studio_softbox") and an auto-framed camera.

    python3 bench/studio/scenes.py OUT_DIR
"""
import math
import sys
from pathlib import Path


def f(v):
    return f"{v:.5f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v)


def pts(ps):
    return "[" + ",".join("(" + ",".join(f(float(c)) for c in p) + ")" for p in ps) + "]"


def rounded_rect(w, h, r, n=10):
    """Outline of a w x h rectangle with corner radius r, counter-clockwise, centred on the origin."""
    out = []
    corners = [(w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)]
    for cx, cy, a0 in corners:
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            out.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return out


def phone():
    # A phone standing on its long edge... built lying flat (x = width, y = height, z = thickness), then stood up:
    # rot(90,0,0) maps local (x, y, z) to (x, -z, y); the back (local +z) faces -y, toward a camera in front.
    W, H, T, R = 0.0716, 0.1475, 0.0080, 0.0105
    lines = ['units("m")']
    body = rounded_rect(W, H, R)
    lines.append(f'body = extrude(pts={pts(body)}, h={T}) | bevel(0.0011, sel="top_rim", segs=3) | bevel(0.0011, sel="bottom_rim", segs=3) | rot(90,0,0) | ground() | material("satin_titanium")')
    # Back glass: a thin inset plate on the back face (local z = +T/2).
    back = rounded_rect(W - 0.0016, H - 0.0016, R - 0.0008)
    zb = T / 2 + 0.00025
    lines.append(f'back = extrude(pts={pts(back)}, h=0.0005) | rot(90,0,0) | move(0, {-zb:.5f}, {H/2:.5f}) | material("matte_glass", color=#3b4a5c)')
    # Screen on the front.
    lines.append(f'screen = extrude(pts={pts(back)}, h=0.0005) | rot(90,0,0) | move(0, {zb:.5f}, {H/2:.5f}) | material("black_glass")')
    # Camera plateau: top-left of the back (as seen from behind: local x < 0 is the camera's right... keep it simple).
    cx, cy = -W / 2 + 0.0205, H / 2 - 0.0205
    plateau = rounded_rect(0.034, 0.034, 0.0085)
    zp = T / 2 + 0.0005 + 0.0007
    lines.append(f'plateau = extrude(pts={pts(plateau)}, h=0.0014) | bevel(0.0005, sel="top_rim", segs=2) | rot(90,0,0) | move({cx:.5f}, {-zp:.5f}, {cy + H/2:.5f}) | material("matte_glass", color=#33414f)')
    # Three lenses: titanium ring, black glass, sapphire cover.
    for i, (dx, dy) in enumerate([(-0.0078, 0.0078), (-0.0078, -0.0078), (0.0082, 0.0)]):
        x, y = cx + dx, cy + dy
        zl = zp + 0.0007 + 0.0009
        lines.append(f'ring_{i} = cyl(0.0068, 0.0018, segs=64) | bevel(0.0004, sel="top_rim", segs=2) | rot(90,0,0) | move({x:.5f}, {-zl:.5f}, {y + H/2:.5f}) | material("stainless_steel")')
        lines.append(f'lens_{i} = cyl(0.0056, 0.0006, segs=64) | rot(90,0,0) | move({x:.5f}, {-(zl + 0.0007):.5f}, {y + H/2:.5f}) | material("black_glass")')
    # Flash and buttons.
    lines.append(f'flash = cyl(0.0022, 0.0004, segs=32) | rot(90,0,0) | move({cx + 0.0082:.5f}, {-(zp + 0.0009):.5f}, {cy + 0.011 + H/2:.5f}) | material("gloss_plastic", color=#e8e0c8)')
    lines.append(f'btn_a = box(0.0012, 0.0024, 0.018) | bevel(0.0005, sel="all", segs=2) | move({W/2 + 0.0004:.5f}, 0, {H*0.62:.5f}) | material("satin_titanium")')
    lines.append(f'btn_b = box(0.0012, 0.0024, 0.010) | bevel(0.0005, sel="all", segs=2) | move({-W/2 - 0.0004:.5f}, 0, {H*0.70:.5f}) | material("satin_titanium")')
    lines.append(f'btn_c = box(0.0012, 0.0024, 0.010) | bevel(0.0005, sel="all", segs=2) | move({-W/2 - 0.0004:.5f}, 0, {H*0.62:.5f}) | material("satin_titanium")')
    subject = '["body","back","screen","plateau","ring_0","ring_1","ring_2","lens_0","lens_1","lens_2","flash","btn_a","btn_b","btn_c"]'
    return "\n".join(lines), subject


def perfume():
    # A heavy-based square flacon with a gold cap (metres).
    lines = ['units("m")']
    lines.append('bottle = box(0.062, 0.036, 0.074) | bevel(0.0045, sel="all", segs=4) | ground() | material("optical_glass")')
    lines.append('juice = box(0.050, 0.024, 0.050) | bevel(0.003, sel="all", segs=3) | move(0, 0, 0.034) | material("optical_glass", color=#f0b46a, ior=1.36)')
    lines.append('neck = cyl(0.0085, 0.008, segs=48) | move(0, 0, 0.078) | material("polished_gold")')
    lines.append('cap = box(0.030, 0.030, 0.030) | bevel(0.0025, sel="all", segs=3) | move(0, 0, 0.097) | material("polished_gold", roughness=0.12)')
    subject = '["bottle","juice","neck","cap"]'
    return "\n".join(lines), subject


def speaker():
    # A round smart speaker: knit fabric body, glossy top with a glowing ring.
    lines = ['units("m")']
    prof = [(0.0, 0.0), (0.060, 0.0)]
    for i in range(1, 9):
        a = math.radians(90 * i / 8)
        prof.append((0.060 + 0.012 * math.sin(a), 0.012 * (1 - math.cos(a))))
    prof += [(0.072, 0.148)]
    for i in range(1, 9):
        a = math.radians(90 * i / 8)
        prof.append((0.072 - 0.014 * (1 - math.cos(a)), 0.148 + 0.014 * math.sin(a)))
    prof += [(0.0, 0.162)]
    lines.append(f'body = revolve(profile={pts(prof)}, segs=96) | material("knit_fabric", color=#3a3d44)')
    lines.append('top = cyl(0.052, 0.002, segs=96) | move(0, 0, 0.1625) | material("black_glass")')
    lines.append('glow = torus(0.040, 0.0016, segs=96, minor_segs=12) | move(0, 0, 0.1635) | material("emissive_warm", emission_strength=6.0, base_color=#ff8a3d, emission_color=#ff8a3d)')
    lines.append('foot = cyl(0.054, 0.003, segs=96) | move(0, 0, 0.0015) | material("soft_touch")')
    subject = '["body","top","glow","foot"]'
    return "\n".join(lines), subject


SCENES = {"phone": phone, "perfume": perfume, "speaker": speaker}

# What the same model looks like with the material presets that existed before the studio library (the "before"
# scene an agent writes today): nearest old preset per studio material.
OLD_MATERIALS = {
    "satin_titanium": "titanium",
    "matte_glass": "matte_plastic",
    "black_glass": "matte_black",
    "stainless_steel": "brushed_steel",
    "gloss_plastic": "glossy_ceramic",
    "optical_glass": "clear_glass",
    "polished_gold": "gold",
    "knit_fabric": "fabric",
    "soft_touch": "rubber",
}


def old_materials(body):
    for new, old in OLD_MATERIALS.items():
        body = body.replace(f'material("{new}"', f'material("{old}"')
    return body


def bare_tail(subject):
    # What an agent writes without shot(): a floor, the default studio world, an auto-framed camera.
    return '\n'.join([
        'floor = plane(4, 4) | material("concrete")',
        'env("studio_softbox", strength=1.2)',
        f'cam("hero", frame={subject}, angle=(30, 18), fill=0.7)',
    ])


def turntable(body, subject, frames=120):
    """The subject's parts parented to an empty at the origin that turns once over `frames` frames (seamless loop),
    under fixed lights and backdrop: a product turntable."""
    parts = [p.strip('" ') for p in subject.strip("[]").split(",")]
    out = []
    for line in body.splitlines():
        name = line.split("=", 1)[0].strip()
        out.append(line + " | parent(rig)" if name in parts else line)
    head = out[:1] + ['rig = empty(pos=(0,0,0))'] + out[1:]
    return "\n".join(head + [f"timeline(fps=30, frames={frames - 1})", f'turntable(rig, 0..{frames}, deg=360, ease="linear")'])


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/studio")
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in SCENES.items():
        body, subject = fn()
        (out / f"{name}.base.nb").write_text(body + "\n")
        (out / f"{name}.bare.nb").write_text(body + "\n" + bare_tail(subject) + "\n")
        (out / f"{name}.before.nb").write_text(old_materials(body) + "\n" + bare_tail(subject) + "\n")
        (out / f"{name}.subject").write_text(subject + "\n")
        (out / f"{name}.turntable.nb").write_text(turntable(body, subject) + "\n")
        print(out / f"{name}.base.nb")


if __name__ == "__main__":
    main()
