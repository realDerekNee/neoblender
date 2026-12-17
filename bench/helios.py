#!/usr/bin/env python3
"""Generate the HELIOS orrery regression scene. No Blender installation required.

The default DSL uses only operations available on the base branch. Pass
--compact to exercise named instancing and transform-only animation nodes.
Use --segment for the 25-frame test shot, preserving the original frame times.
"""

import argparse
import itertools
import json
import math as m
from math import cos, pi, radians, sin
from pathlib import Path


def design(revision=False):
    N = 192
    M = {}
    O = []
    L = []
    T = 2 * pi

    def paint(n, c, metal=0, rough=0.28, coat=0, em=None, power=0, tr=0):
        M[n] = {
            "color": c,
            "metallic": metal,
            "roughness": rough,
            "coat": coat,
            "coat_roughness": 0.16,
            "ior": 1.5,
            "transmission": tr,
            "emission": em or (0, 0, 0),
            "strength": power,
        }

    paint("velvet", (0.009, 0.025, 0.040), 0.22, 0.39)
    paint("slate", (0.017, 0.039, 0.061), 0.78, 0.26, 0.25)
    paint("enamel", (0.008, 0.086, 0.104) if not revision else (0.125, 0.012, 0.032), 0.43, 0.205, 0.6)
    paint("black", (0.005, 0.008, 0.013), 0.64, 0.29, 0.22)
    paint("brass", (0.92, 0.51, 0.177), 0.96, 0.224, 0.24)
    paint("champagne", (0.956, 0.723, 0.39), 0.9, 0.188, 0.28)
    paint("copper", (0.852, 0.226, 0.058), 0.94, 0.21)
    paint("silver", (0.61, 0.74, 0.78), 0.98, 0.18)
    paint("porcelain", (0.78, 0.74, 0.56), 0.15, 0.22, 0.55)
    paint("turquoise", (0.015, 0.329, 0.354), 0.32, 0.19, 0.7)
    paint("rust", (0.62, 0.059, 0.018), 0.35, 0.2, 0.55)
    paint("sun", (0.96, 0.155, 0.018), 0.31, 0.22, 0.35, (1, 0.12, 0.009), 1.85)
    paint("light", (1, 0.64, 0.23), 0.16, 0.29, 0, (1, 0.42, 0.085), 5.0)
    paint("aqua", (0.03, 0.66, 0.73), 0.1, 0.25, 0, (0.015, 0.77, 0.96), 3.4)
    paint("jadeglass", (0.14, 0.78, 0.72), 0.05, 0.088, 0.18, tr=0.90)

    def obj(name, kind, args, mat, pos=(0, 0, 0), rot=(0, 0, 0), parent=None, **extra):
        O.append(
            dict(name=name, kind=kind, args=args, mat=mat, pos=pos, rot=rot, parent=parent, **extra)
        )

    def cyl(name, r, h, z, mat, parent=None, segments=128, xy=(0, 0)):
        obj(name, "cyl", [r, h, segments], mat, (*xy, z), parent=parent)

    def ring(name, r, w, z, mat, parent=None, rot=(0, 0, 0), n=128, b=10):
        obj(name, "torus", [r, w, n, b], mat, (0, 0, z), rot, parent)

    def ball(name, r, p, mat, parent=None, n=40):
        obj(name, "sphere", [r, n, n // 2], mat, p, parent=parent)

    def polar(r, a, z=0):
        return r * cos(a), r * sin(a), z

    def keys(fn, step=3):
        return [(i, fn(i / N)) for i in list(range(0, N - 1, step)) + [N - 1]]

    def group(name, parent=None, p=(0, 0, 0), rot=(0, 0, 0), spin=None, travel=None):
        tr = {}
        if spin:
            tr["rotkeys"] = keys(spin)
        if travel:
            tr["poskeys"] = keys(travel)
        obj(name, "group", [], None, p, rot, parent, **tr)

    def ease(t):
        u = max(0, min(t, 1))
        return u * u * u * (10 + u * (-15 + 6 * u))

    def gate(t, a, b, c, d):
        return ease((t - a) / (b - a)) - ease((t - c) / (d - c))

    def lift(t):
        return gate(t, 0.01, 0.265, 0.725, 0.99)

    def arc(name, r, w, z, mat, a0, a1, parent):
        pts = [polar(r, radians(a0 + (a1 - a0) * i / 24), z) for i in range(25)]
        obj(name, "tube", [pts, w, 8], mat, parent=parent)

    # Fluted, stepped case. Raised scales and rivets sit on the lacquer dial.
    obj("floor", "box", [350, 350, 0.06], "velvet", (0, 0, -0.031))
    obj(
        "case",
        "lathe",
        [
            [
                [0, 0],
                [1.53, 0],
                [1.6, 0.018],
                [1.63, 0.05],
                [1.63, 0.081],
                [1.74, 0.105],
                [1.765, 0.14],
                [1.765, 0.282],
                [1.741, 0.315],
                [1.69, 0.33],
                [0, 0.33],
            ],
            144,
        ],
        "slate",
    )
    cyl("coin_edge", 1.772, 0.101, 0.211, "black")
    for k, (r, w, z, c) in enumerate(
        [
            (1.618, 0.014, 0.058, "copper"),
            (1.761, 0.014, 0.15, "champagne"),
            (1.77, 0.011, 0.274, "brass"),
            (1.72, 0.024, 0.318, "brass"),
            (1.672, 0.009, 0.346, "champagne"),
            (1.5, 0.005, 0.35, "copper"),
            (1.452, 0.007, 0.35, "brass"),
            (1.04, 0.007, 0.351, "brass"),
            (0.991, 0.005, 0.351, "copper"),
            (0.872, 0.011, 0.354, "aqua"),
        ]
    ):
        ring(f"rim_{k:02d}", r, w, z, c)
    cyl("dial", 1.68, 0.022, 0.34, "enamel")
    for i in range(96):
        a = T * i / 96
        obj(
            f"flute_{i:03d}",
            "box",
            [0.016, 0.021, 0.074],
            "brass",
            polar(1.775, a, 0.212),
            (0, 0, i * 360 / 96),
        )
        major = i % 8 == 0
        obj(
            f"scale_{i:03d}",
            "box",
            [0.125 if major else (0.077 if i % 2 == 0 else 0.045), 0.028 if major else 0.011, 0.01],
            "champagne" if major else "brass",
            polar(1.581 if major else 1.606, a, 0.355),
            (0, 0, i * 360 / 96),
        )
        if major:
            x, y, z = polar(1.405, a, 0.355)
            cyl(f"bezel_{i}", 0.036, 0.012, z, "brass", segments=24, xy=(x, y))
            ball(f"jewel_{i}", 0.022, (x, y, z + 0.004), "aqua", n=12)
    # Astrolabe pointers, counter-rotating escapement and launch rings.
    group("escapement", spin=lambda t: (0, 0, -180 * t))
    for i in range(12):
        a = T * i / 12
        obj(
            f"spoke_{i:02d}",
            "box",
            [0.372, 0.021, 0.014],
            "brass",
            polar(1.207, a, 0.364),
            (0, 0, 30 * i),
            "escapement",
        )
        obj(
            f"diamond_{i:02d}",
            "box",
            [0.072, 0.072, 0.02],
            "champagne",
            polar(1.211, a, 0.371),
            (0, 0, 30 * i + 45),
            "escapement",
        )
        arc(f"orbit_mark_{i}", 1.21, 0.006, 0.363, "brass", 30 * i + 5, 30 * i + 25, "escapement")
    obj(
        "rotor",
        "lathe",
        [
            [
                [0, 0.35],
                [0.802, 0.35],
                [0.815, 0.365],
                [0.815, 0.394],
                [0.774, 0.421],
                [0.57, 0.421],
                [0.53, 0.45],
                [0.505, 0.45],
                [0.472, 0.43],
                [0, 0.43],
            ],
            112,
        ],
        "black",
    )
    for k, (r, w, z, mat) in enumerate(
        [
            (0.807, 0.01, 0.399, "champagne"),
            (0.723, 0.007, 0.422, "brass"),
            (0.595, 0.014, 0.425, "light"),
            (0.514, 0.014, 0.451, "brass"),
            (0.437, 0.008, 0.434, "aqua"),
            (0.258, 0.021, 0.435, "brass"),
            (0.208, 0.01, 0.439, "light"),
        ]
    ):
        ring(f"ignition_{k}", r, w, z, mat, n=96)
    for i in range(36):
        a = T * i / 36
        obj(
            f"teeth_{i:02d}",
            "box",
            [0.072, 0.026, 0.017],
            "copper" if i % 3 else "light",
            polar(0.665, a, 0.429),
            (0, 0, i * 10 - 16),
            "escapement",
        )
    # The three gimbals occupy disjoint radial shells at every inclination.
    group(
        "levitation", travel=lambda t: (0, 0, 0.93 + 1.172 * lift(t) + 0.026 * sin(2 * T * t) * lift(t))
    )
    group("star_axis", "levitation", spin=lambda t: (14 + 6 * sin(T * t), -19, 360 * t))
    ball("helios", 0.388, (0, 0, 0), "sun", "star_axis", 80)
    for i, lat in enumerate([-61, -43, -28, 0, 28, 43, 61]):
        ring(
            f"latitude_{i}",
            0.388 * cos(radians(lat)),
            0.009 if lat else 0.017,
            0.388 * sin(radians(lat)),
            "light" if lat == 0 else "brass",
            "star_axis",
            n=88,
        )
    for i in range(4):
        ring(f"meridian_{i}", 0.393, 0.0055, 0, "champagne", "star_axis", (90, 0, i * 45), n=88, b=8)
    for i, s in enumerate([-1, 1]):
        cyl(f"cap_{i}", 0.123, 0.037, s * 0.382, "brass", "star_axis", 48)
        ball(f"pole_{i}", 0.055, (0, 0, s * 0.398), "light", "star_axis", 24)
    specs = [
        (0.692, 49, 18, 360, 2, 28, "silver", "rust", 0.102),
        (1.076, -66, 112, -360, -1, 201, "copper", "porcelain", 0.137),
        (1.47, 73, -28, 0, 1, -29, "brass", "turquoise", 0.155),
    ]
    for j, (r, inc, az, pre, turn, phase, metal, stone, rp) in enumerate(specs):
        a = f"gimbal_{j}"
        b = f"orbit_{j}"
        c = f"planet_{j}"
        group(
            a,
            "levitation",
            spin=lambda t, inc=inc, j=j, az=az, pre=pre: (
                inc * gate(t, 0.07 + 0.018 * j, 0.29 + 0.025 * j, 0.72 - 0.025 * j, 0.93 - 0.018 * j),
                0,
                az + pre * t + (22 * sin(T * t) if j == 2 else 0),
            ),
        )
        group(b, a, spin=lambda t, phase=phase, turn=turn: (0, 0, phase + turn * 360 * t))
        ring(f"rail_{j}", r, 0.023 if j < 2 else 0.032, 0, metal, b, n=160, b=14)
        ring(f"filament_{j}", r - 0.048, 0.006, 0, "light" if j == 1 else "champagne", b, n=144, b=8)
        if j == 2:
            ring("outer_band", r + 0.044, 0.009, 0, "champagne", b, n=160)
        for k in range(24 if j == 2 else 12):
            if not k:
                continue
            angle = k * T / (24 if j == 2 else 12)
            size = 0.102 if j == 2 else 0.078
            obj(
                f"clasp_{j}_{k:02d}",
                "box",
                [size, 0.02, 0.024],
                "champagne",
                polar(r - (0 if j == 2 else 0.024), angle),
                (0, 0, m.degrees(angle)),
                b,
            )
            if k % 3 == 0:
                ball(
                    f"stud_{j}_{k:02d}",
                    0.042,
                    polar(r, angle),
                    "aqua" if k % 2 == 0 else "brass",
                    b,
                    16,
                )
        group(c, b, (r, 0, 0), spin=lambda t: (32, -22, 720 * t))
        ball(f"moon_{j}", rp, (0, 0, 0), stone, c, 48)
        ring(f"seal_{j}", rp, 0.009, 0, "champagne", c, n=52)
        if j == 2:
            ring("moon_halo", rp + 0.057, 0.01, 0, "champagne", c, n=72)
            ring("moon_halo_inner", rp + 0.035, 0.004, 0, "light", c, n=72)
        if j == 1:
            ring("ice_cap", rp * 0.90, 0.005, rp * 0.42, "copper", c, n=52)
        for k in range(1, 4):
            ball(
                f"bead_{j}_{k}",
                0.049 - 0.007 * k,
                polar(r, -0.112 * k - 0.11),
                "jadeglass" if k == 1 else "champagne",
                b,
                20,
            )
    # Secondary engraving on the broad stage.
    for i, r in enumerate([2.37, 2.402, 3.05, 4.9]):
        ring(
            f"floor_trace_{i}",
            r,
            0.005 if i != 1 else 0.003,
            -0.002,
            "brass" if i == 0 else "slate",
            n=192,
            b=6,
        )
    for j in range(12):
        a = T * j / 12
        obj(f"bearing_{j}", "box", [0.154, 0.017, 0.006], "brass", polar(2.385, a, 0), (0, 0, 30 * j))

    def light(name, p, t, size, color, w):
        L.append({"name": name, "pos": p, "target": t, "size": size, "color": color, "energy": w})

    light("key", (-3.3, -3.5, 5.8), (0, 0, 1.1), (3.6, 2.1), (1, 0.81, 0.63), 385)
    light("rim", (2.6, 2.8, 4.6), (0, 0, 1.6), (2.6, 1.5), (0.40, 0.78, 1), 530)
    light("strip", (4, -1.8, 2.5), (0, 0, 1.4), (0.55, 3), (0.76, 0.9, 1), 205)
    light("kicker", (-3.1, 1, 2.4), (0, 0, 1.2), (0.65, 2.65), (1, 0.39, 0.162), 190)
    light("pool", (0, 3.7, 2.6), (0, 3.6, 0), (2.9, 1.5), (0.1, 0.68, 1), 180)

    def camera(t):
        u = 0.5 - 0.5 * cos(T * t)
        a = radians(-103 + 41 * sin(T * t - 0.42))
        h = radians(53 - 33 * (gate(t, 0.005, 0.349, 0.633, 1)) + 2 * sin(T * t))
        dist = (8.95 + 2.72 * lift(t) + 0.72 * sin(pi * lift(t)) - 0.21 * sin(pi * u)) * (
            1.05 if revision else 1
        )
        z = 0.34 + 1.14 * lift(t)
        return polar(dist * cos(h), a, z + dist * sin(h)), (0, 0, z)

    cams = [[i, *camera(i / N)] for i in range(N)]
    d = {
        "fps": 24,
        "frames": N,
        "bg": (0.036, 0.051, 0.075),
        "lens": 47,
        "camera": cams,
        "materials": M,
        "lights": L,
        "objects": O,
    }
    return d


def val(x):
    if isinstance(x, (tuple, list)):
        if x and isinstance(x[0], (list, tuple)):
            return "[" + ",".join(map(val, x)) + "]"
        return "(" + ",".join(map(val, x)) + ")"
    if isinstance(x, int):
        return str(x)
    return f"{x:.9f}".rstrip("0").rstrip(".") or "0"


def args(d):
    return ",".join(k + "=" + val(v) for k, v in d.items())


def build(d):
    s = [
        "# HELIOS / Mechanical orrery",
        'units("m")',
        f"timeline(fps={d['fps']},frames={d['frames'] - 1})",
        f'env("solid",bg={val(d["bg"])},strength=1)',
    ]
    paint = {}
    for mat, p in d["materials"].items():
        paint[mat] = (
            ' | mat("studio_clay",'
            + args(
                {
                    "color": p["color"],
                    "metallic": p["metallic"],
                    "roughness": p["roughness"],
                    "coat_weight": p["coat"],
                    "coat_roughness": p["coat_roughness"],
                    "ior": p["ior"],
                    "transmission": p["transmission"],
                    "emission": p["emission"],
                    "emission_strength": p["strength"],
                }
            )
            + ")"
        )
    for o in d["objects"]:
        name = o["name"]
        kind = o["kind"]
        if kind == "group":
            # The DSL places transform pivots at bottom center. A hidden origin
            # gives each gimbal and planet an independent local coordinate system.
            src = "cube(0.002) | ground()"
        else:
            src = ("revolve" if kind == "lathe" else kind) + "(" + ",".join(map(val, o["args"])) + ")"
            if any(o["rot"]):
                src += " | rot" + val(o["rot"])
            src += paint[o["mat"]]
        if any(o["pos"]):
            src += " | move" + val(o["pos"])
        if o["parent"]:
            src += ' | parent("' + o["parent"] + '")'
        s.append(name + " = " + src)
        if kind == "group":
            s.append("hide(" + name + ")")
        for k in ("poskeys", "rotkeys"):
            track = o.get(k, [])
            for (a, v), (b, w) in itertools.pairwise(track):
                mode = (
                    f"from_pos={val(v)},to_pos={val(w)}"
                    if k == "poskeys"
                    else f"from_rot={val(v)},rot={val([y - x for x, y in zip(v, w)])}"
                )
                s.append(f'anim({name},{a}..{b},{mode},ease="linear")')
    for l in d["lights"]:
        s.append(
            'light_area("' + l["name"] + '",' + args({k: v for k, v in l.items() if k != "name"}) + ")"
        )
    _, p, t = d["camera"][0]
    s.append(f'cam("hero",pos={val(p)},target={val(t)},lens={d["lens"]})')
    for f, q, u in d["camera"]:
        s.append(
            f'dolly_cam("hero",{max(f - 1, 0)}..{f},from={val(p)},to={val(q)},target={val(u)},ease="linear")'
        )
        p = q
    return "\n".join(s) + "\n"


def compact(design):
    groups = {}
    parents = {o["parent"] for o in design["objects"]}
    for o in design["objects"]:
        if (
            o["kind"] in ("sphere", "cyl", "box", "torus")
            and o["name"] not in parents
            and not o.get("rotkeys")
            and not o.get("poskeys")
        ):
            key = o["kind"], repr(o["args"]), o["mat"], o["parent"]
            groups.setdefault(key, []).append(o)
    batches = {o["name"]: batch for batch in groups.values() if len(batch) > 1 for o in batch}
    result = []
    n = 0
    for line in build(design).splitlines():
        name = line.partition(" = ")[0]
        batch = batches.get(name)
        if not batch:
            if not line.startswith("hide("):
                result.append(line.replace("cube(0.002) | ground()", "empty()"))
            continue
        if name != batch[0]["name"]:
            continue
        n += 1
        proto = "_prototype_" + str(n)
        primitive = batch[0]["kind"] + "(" + ",".join(map(val, batch[0]["args"])) + ")"
        paint = line[line.index(" | mat(") :].split(" | move(")[0]
        if batch[0]["parent"] and " | parent(" not in paint:
            paint += ' | parent("' + batch[0]["parent"] + '")'
        result.append(f"{proto} = {primitive}{paint}")
        pos = val([o["pos"] for o in batch])
        names = json.dumps([o["name"] for o in batch], separators=(",", ":"))
        rot = val([o["rot"] for o in batch])
        result.append(f'inst({proto},at={pos},rot={rot},names={names},pivot="origin")')
    return "\n".join(result) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New .nb scene to write")
    parser.add_argument("--segment", action="store_true", help="Use frames 78 through 102")
    parser.add_argument("--compact", action="store_true", help="Use named instances and empty parents")
    parser.add_argument("--revision", action="store_true", help="Change enamel and camera distance")
    args = parser.parse_args()
    scene = design(args.revision)
    if args.segment:
        a, b = 78, 102
        scene["frames"] = b - a + 1
        scene["camera"] = [(i - a, p, t) for i, p, t in scene["camera"] if a <= i <= b]
        for obj in scene["objects"]:
            for channel in ("rotkeys", "poskeys"):
                if channel in obj:
                    obj[channel] = [(i - a, v) for i, v in obj[channel] if a <= i <= b]
    source = compact(scene) if args.compact else build(scene)
    with args.output.open("x", encoding="utf-8") as dest:
        dest.write(source)


if __name__ == "__main__":
    main()
