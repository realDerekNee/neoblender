"""Three original product sets. Any instant can be rendered by gpu_bench or exported to Blender."""

import math
import sys


def shot(name, time):
    lines = []
    emit = lines.append
    t = time
    ease = t * t * (3 - 2 * t)

    def part(shape, pos, material, rot=(0, 0, 0), group=""):
        emit(f"piece_{len(lines)} = {shape} | rot{rot} | move{pos}{group} | mat({material})")

    def ring(r, wire):
        return f"torus({r},{wire},segs=96,minor_segs=12)"

    def disc(r, h, b=0):
        return f"cyl({r},{h},segs=96)" + (f" | bevel({b},segs=4)" if b else "")

    def block(x, y, z, b=0):
        return f"box({x},{y},{z})" + (f" | bevel({b},segs=6)" if b else "")

    def slab(w, h, r, thick):
        pts = []
        for i in range(4):
            for j in range(13):
                a = math.pi / 2 * (i + j / 12)
                x = (w / 2 - r) * (1 if i in (0, 3) else -1) + r * math.cos(a)
                y = (h / 2 - r) * (1 if i < 2 else -1) + r * math.sin(a)
                pts.append((round(x, 6), round(y, 6)))
        return f"extrude(pts={pts},h={thick})"

    def area(pos, at, size, watts, color):
        emit(
            f'light_area("panel{len(lines)}",pos={pos},target={at},size={size},energy={watts},color=#{color})'
        )

    def spot(pos, at, cone, blend, watts, color):
        emit(
            f'light_spot("beam{len(lines)}",pos={pos},target={at},spot={cone},blend={blend},energy={watts},color=#{color})'
        )

    def cam(pos, at, lens):
        emit(f'cam("hero",pos={pos},target={at},lens={lens})')

    def metal(color, rough):
        return f'"titanium",color=#{color},roughness={rough}'

    def satin(color, rough):
        return f'"ceramic",color=#{color},roughness={rough}'

    def glass(color, ior):
        return f'"clear_glass",color=#{color},ior={ior},transmission=1,roughness=0.012'

    black = satin("090910", 0.19)
    gold = metal("ffdc9c", 0.19)
    silver = metal("d6e5f2", 0.21)
    dark = metal("282834", 0.28)
    front = (90, 0, 0)

    def cove(material):
        # Roll the far floor into the wall, keeping the denoiser's normal guide
        # continuous through the horizon even when the camera tilts.
        arc = [
            (round(11 + 8 * math.sin(a * math.pi / 64), 6), round(8 - 8 * math.cos(a * math.pi / 64), 6))
            for a in range(33)
        ]
        pts = [(-10.0, 0.0)] + arc + [(19.0, 15.0), (19.25, 15.0), (19.25, -0.2), (-10.0, -0.2)]
        part(f"extrude(pts={pts},h=90)", (0, 0, 0), material, (90, 0, 90))

    if name == "phone":
        emit(
            'env("dark_studio",strength=0,fog=0.088,fog_size=(11,3.1,5.8),fog_center=(0,0.95,2.7),fog_color=#ddeaff,fog_anisotropy=0.46)'
        )
        part("plane(200,200)", (0, 0, 0), satin("151b28", 0.3))
        group = f" | rot(-8,{-17+9*ease},{-34+18*ease}) | move(0,0,{1.34+0.055*ease})"

        def body(shape, x, z, y, mat):
            part(shape, (x, y, z), mat, front, group)

        body(slab(1.04, 2.148, 0.178, 0.118), 0, 0, 0, metal("989da8", 0.25))
        body(slab(1.035, 2.142, 0.174, 0.012), 0, 0, -0.062, silver)
        body(slab(1.018, 2.125, 0.167, 0.01), 0, 0, -0.072, metal("4a6178", 0.44))
        body(slab(1.028, 2.14, 0.178, 0.012), 0, 0, 0.065, black)
        body(slab(0.879, 0.652, 0.154, 0.057), 0, 0.652, -0.103, metal("748ba6", 0.3))
        body(slab(0.866, 0.639, 0.148, 0.01), 0, 0.652, -0.136, metal("435269", 0.32))
        for x, z in [(-0.246, 0.793), (-0.246, 0.511), (0.023, 0.652)]:
            for r, h, y, m in [
                (0.137, 0.042, -0.159, dark),
                (0.132, 0.018, -0.185, silver),
                (0.122, 0.005, -0.195, black),
                (0.094, 0.005, -0.198, metal("191e2a", 0.14)),
                (0.083, 0.003, -0.2, black),
                (0.049, 0.003, -0.203, metal("081329", 0.12)),
            ]:
                body(disc(r, h), x, z, y, m)
            body(ring(0.115, 0.003), x, z, -0.198, metal("43536c", 0.19))
            body(ring(0.079, 0.002), x, z, -0.203, metal("6b7795", 0.15))
            body("sphere(0.042,segs=40) | scale(1,1,0.24)", x, z, -0.204, metal("183466", 0.12))
        for z, r, m in [(0.835, 0.064, satin("fff3d7", 0.37)), (0.654, 0.014, black), (0.489, 0.055, dark)]:
            body(disc(r + 0.005, 0.01), 0.29, z, -0.145, silver)
            body(disc(r, 0.011), 0.29, z, -0.148, m)
        for x, z, h in [(0.524, 0.32, 0.22), (0.524, 0.025, 0.148), (-0.524, 0.25, 0.25)]:
            part(block(0.016, 0.05, h, 0.007), (x, 0, z), silver, group=group)
        for z in (-0.744, 0.75):
            for x in (-0.52, 0.52):
                part(block(0.003, 0.117, 0.014), (x, 0, z), dark, group=group)
        body(ring(0.071, 0.006), 0, -0.12, -0.078, metal("9db6cd", 0.28))
        body(ring(0.045, 0.004), 0, -0.12, -0.078, metal("a2b5c7", 0.21))
        spot((-4.65, -1.43, 5.2), (-0.3 + 0.6 * ease, 0, 1.64), 11, 0.32, 8100, "c7e2ff")
        area((1.5 + 2.1 * t, -3, 2.72), (0, 0, 1.4), (0.42, 3.8), 66, "f4faff")
        area((3.68, 1.3, 1.5), (0, 0, 1.3), (0.105, 2.8), 28, "86abff")
        area((-2.1, -1, 2.7), (0, 0, 1.3), (0.14, 2.8), 12, "a5d2ff")
        cam((0.55 - 0.65 * ease, -7.15 + 0.7 * ease, 1.63 - 0.46 * ease), (-0.21, 0, 1.38), 49)
    elif name == "perfume":
        emit(
            'env("dark_studio",strength=0,fog=0.042,fog_size=(10,3.5,6),fog_center=(0,1.18,2.9),fog_color=#ffddab,fog_anisotropy=0.52)'
        )
        cove('"plastic",color=#39251e,roughness=0.22')
        part(block(1.43, 0.82, 1.59, 0.103), (0, 0, 0.796), glass("fffbf7", 1.50))
        part(block(1.26, 0.65, 1.3, 0.064), (0, 0, 0.819), glass("ffab4a", 1.135))
        part(disc(0.20, 0.115, 0.015), (0, 0, 1.64), gold)
        part(disc(0.237, 0.058, 0.008), (0, 0, 1.714), black)
        part(disc(0.321, 0.417, 0.022), (0, 0, 1.947), dark)
        for i in range(80):
            a = math.tau * i / 80
            part(
                "cyl(0.008,0.36,segs=8)",
                (0.321 * math.cos(a), 0.321 * math.sin(a), 1.947),
                metal("504038", 0.27),
            )
        for z in (1.754, 2.14):
            part(ring(0.319, 0.006), (0, 0, z), gold)
        part(disc(0.268, 0.008), (0, 0, 2.157), gold)
        part(block(0.81, 0.012, 0.646, 0.005), (0, -0.414, 0.894), gold)
        part(block(0.786, 0.009, 0.622, 0.004), (0, -0.422, 0.894), '"plastic",color=#120d0b,roughness=0.54')
        # Hand-built gold foil wordmark L U M E.
        glyphs = [
            [(0, 1), (0, 0), (1, 0)],
            [(0, 1), (0, 0.19), (0.18, 0), (0.82, 0), (1, 0.19), (1, 1)],
            [(0, 0), (0, 1), (0.5, 0.4), (1, 1), (1, 0)],
            [(1, 1), (0, 1), (0, 0), (1, 0)],
        ]
        for i, points in enumerate(glyphs):
            for (x, z), (u, v) in zip(points, points[1:]):
                dx, dz = 0.099 * (u - x), 0.142 * (v - z)
                part(
                    block(0.012, 0.003, math.hypot(dx, dz) + 0.005),
                    ((i - 1.5) * 0.155 + 0.0495 * (x + u - 1), -0.428, 0.844 + 0.071 * (z + v)),
                    gold,
                    (0, math.degrees(math.atan2(dx, dz)), 0),
                )
        part(block(0.076, 0.003, 0.009), (0.221, -0.428, 0.915), gold)
        part(block(0.207, 0.003, 0.006), (0, -0.428, 0.746), gold)
        part(ring(0.041, 0.004), (0, -0.428, 1.102), gold, front)
        area((-0.075 * (1.84 - 2.92 * ease), 0.64, 0.86), (0, -1, 0.86), (1.05, 1.29), 7.4, "ffae51")
        area((-2.95, 1.16, 1.68), (0, 0, 0.89), (0.11, 2.54), 56, "ffe3a2")
        area((2.95, 1.16, 1.68), (0, 0, 0.89), (0.12, 2.54), 56, "ffdc96")
        area((-2.3, -0.75, 1.8), (0, 0, 0.93), (0.31, 2.8), 46, "ffe8ca")
        area((2.8, -0.55, 1.54), (0, 0, 0.9), (0.24, 2.8), 58, "fff4e0")
        area((0.04, -3.5, 1.05), (0, 0, 0.9), (2.75, 1.75), 32, "fff6e5")
        spot((-3.2, 1.84, 4.26), (0.57, 0.63, 0.3), 27, 0.64, 2500, "ffd8a5")
        cam((1.84 - 2.92 * ease, -6.85 + 0.46 * ease, 1.68 - 0.37 * ease), (0, 0, 1.07), 48.5)
    elif name == "stage":
        emit(
            f'env("dark_studio",strength=0,fog=0.29,fog_size=(9,3.8,4.6),fog_center=(0,.97,1.67),smoke_scale=3.1,smoke_phase={.1+1.6*t},fog_color=#f7e6fc,fog_anisotropy=0.42)'
        )
        cove('"plastic",color=#15111e,roughness=0.34')
        part(disc(1.35, 0.192, 0.035), (0, 0, 0.096), metal("322937", 0.3))
        part(ring(1.343, 0.006), (0, 0, 0.123), silver)
        part(block(1.42, 0.85, 1.97, 0.13), (0, 0, 1.18), metal("3d3740", 0.31))
        part(
            slab(1.31, 1.843, 0.115, 0.021),
            (0, -0.426, 1.18),
            '"plastic",color=#221b27,roughness=0.48',
            front,
        )
        for i in range(20):
            x = 0.706
            part(block(0.016, 0.017, 1.615), (x, (i - 9.5) * 0.028, 1.18), dark)
        for z, r in [(0.867, 0.553), (1.72, 0.224)]:
            part(disc(r, 0.055, 0.017), (0, -0.45, z), dark, front)
            for rad, wire, mat in [
                (0.968, 0.008, silver),
                (0.909, 0.024, black),
                (0.81, 0.071, satin("211e28", 0.41)),
                (0.702, 0.008, dark),
                (0.359, 0.007, metal("837578", 0.22)),
            ]:
                part(ring(rad * r, wire * r), (0, -0.48, z), mat, front)
            part(disc(0.696 * r, 0.02), (0, -0.481, z), metal("463c4b", 0.39), front)
            for i in range(10):
                part(ring((0.389 + 0.028 * i) * r, 0.005 * r), (0, -0.493, z), dark, front)
            part(f"sphere({.34*r},segs=64) | scale(1,.5,1)", (0, -0.495, z), metal("8b7c74", 0.3))
        part(block(0.214, 0.013, 0.031), (0, -0.442, 1.995), silver)
        reveal = 0.035 + 0.965 * min(1, ease * 1.35)
        spot((-2.5, 1.54, 4.04), (-1.8 + 3.35 * ease, 0.28, 0.11), 19, 0.55, 1950, "ff5729")
        spot((2.78, 1.65, 4.3), (1.8 - 3.1 * ease, 0.54, 0), 23, 0.58, 1740, "927aff")
        area((-3.32, 1.05, 1.65), (0, 0, 1), (0.34, 2.85), 126, "ff7d48")
        area((3.26, 0.77, 1.74), (0, 0, 1), (0.34, 2.84), 104, "9d7aff")
        area((-1.3, -3.3, 3.04), (0, 0, 1.15), (1.3, 2.62), 130 * reveal, "fff0de")
        cam((3 - 1.74 * ease, -7.6 + 0.8 * ease, 1.77 - 0.7 * ease), (0, 0, 1.15), 52)
    else:
        raise ValueError(name)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(shot(sys.argv[1], float(sys.argv[2])))
