"""Reproducible shots for Metal geometry scheduling and temporal line tests.

Run python3 bench/animation_detail.py DIR to write three new .nb scenes.
Angles are XYZ Euler degrees and frame indices start at zero.
"""

import argparse
from math import cos, sin, pi, radians, degrees, sqrt, tau
from pathlib import Path

from helios import build

FPS = 24
N = 32
ZERO = (0, 0, 0)


def polar(r, a, z=0):
    return r * cos(a), r * sin(a), z


class Shot:
    def __init__(self, bg, floor):
        self.mats, self.objects, self.lights = {}, [], []
        self.data = dict(
            fps=FPS, frames=N, bg=bg, materials=self.mats, objects=self.objects, lights=self.lights
        )
        self.paint("ground", floor, 0.1, 0.39)
        self.paint("alloy", (0.96, 0.59, 0.205), 0.93, 0.212, 0.19)
        self.paint("bright", (0.98, 0.806, 0.492), 0.93, 0.175, 0.23)
        self.paint("steel", (0.64, 0.767, 0.83), 0.965, 0.195, 0.18)
        self.paint("titanium", (0.083, 0.121, 0.165), 0.8, 0.25, 0.32)
        self.paint("onyx", (0.008, 0.013, 0.025), 0.48, 0.22, 0.29)
        self.add("box", (280, 280, 0.04), "ground", (0, 0, -0.02))

    def paint(self, name, color, metal=0.0, rough=0.27, coat=0.0, tr=0.0):
        self.mats[name] = dict(
            color=color,
            metallic=metal,
            roughness=rough,
            coat=coat,
            coat_roughness=0.165,
            ior=1.5,
            transmission=tr,
            emission=ZERO,
            strength=0,
        )

    def add(self, kind, args, mat, p=ZERO, rot=ZERO, group=None, **extra):
        name = f"{group or 'studio'}_{kind}_{len(self.objects):03d}"
        self.objects.append(
            dict(name=name, kind=kind, args=args, mat=mat, pos=p, rot=rot, parent=group, **extra)
        )

    def pivot(self, name, pos, fn):
        # Dense keys prevent any interpolation differences between engines.
        keys = [(i, fn(i / (N - 1))) for i in range(N)]
        self.objects.append(
            dict(name=name, kind="group", args=[], mat=None, pos=pos, rot=ZERO, parent=None, rotkeys=keys)
        )
        return name

    def ring(self, r, wire, p, mat, group=None, n=96, sides=10, rot=ZERO):
        self.add("torus", (r, wire, n, sides), mat, p, rot, group)

    def pin(self, r, h, p, mat, group=None, n=40, rot=ZERO):
        self.add("cyl", (r, h, n), mat, p, rot, group)

    def ball(self, r, p, mat, group=None, n=32):
        self.add("sphere", (r, n, n // 2), mat, p, ZERO, group)

    def rail(self, points, wire, mat, group=None, sides=8):
        self.add("tube", (points, wire, sides), mat, group=group)

    def light(self, pos, target, size, color, watts):
        self.lights.append(
            dict(
                name=f"panel_{len(self.lights)}", pos=pos, target=target, size=size, color=color, energy=watts
            )
        )

    def lens(self, mm, width, z, arc, elevation):
        self.data["lens"] = mm
        camera = []
        for i in range(N):
            t = i / (N - 1)
            distance = width * mm / 36 * (1 + 0.012 * cos(tau * t))
            angle = radians(arc[0] + t * (arc[1] - arc[0]))
            height = radians(elevation[0] + t * (elevation[1] - elevation[0]))
            eye = polar(distance * cos(height), angle, z + distance * sin(height))
            camera.append((i, eye, (0, 0, z)))
        self.data["camera"] = camera

    def save(self, path):
        assert len(set(o["name"] for o in self.objects)) == len(self.objects)
        assert all(o["mat"] in self.mats or o["kind"] == "group" for o in self.objects)
        with path.open("x", encoding="utf8") as dest:
            dest.write("# " + path.stem.upper() + " / Animation detail test\n")
            dest.write(build(self.data).split("\n", 1)[1])
        print(path, sum(o["kind"] != "group" for o in self.objects), "visible objects")


def orbit():
    """Three meshing wheels. The two pinions turn at the inverse pitch ratio."""
    s = Shot((0.045, 0.035, 0.044), (0.021, 0.011, 0.019))
    s.paint("copper", (0.868, 0.26, 0.09), 0.945, 0.246, 0.22)
    s.paint("claret", (0.213, 0.012, 0.027), 0.55, 0.23, 0.59)
    s.paint("ruby", (0.647, 0.009, 0.038), 0.23, 0.134, 0.74)
    s.paint("blue", (0.01, 0.104, 0.232), 0.59, 0.204, 0.54)
    s.lens(52, 8.43, 0.21, (-109, -82), (57, 65))
    s.light((-3.8, -3.4, 5.9), (0, 0, 0.3), (4.2, 2.1), (1, 0.757, 0.551), 460)
    s.light((3.8, 2.7, 4.3), (0, 0, 0.35), (2.9, 1.6), (0.51, 0.781, 1), 415)
    s.light((4.1, -2.7, 1.1), (1, 0, 0.23), (0.45, 3.1), (1, 0.655, 0.356), 205)
    s.light((-2.3, 3.1, 1.8), (-1, 0.3, 0), (3.1, 0.67), (1, 0.243, 0.079), 176)
    s.light((-4.6, 0.05, 1.4), (-1, 0, 0.28), (0.4, 2.2), (0.53, 0.686, 1), 113)
    for j, (count, direction, spokes, alloy, face) in enumerate(
        [(40, 0, 10, "copper", "claret"), (26, 24, 7, "steel", "blue"), (20, -29.5, 6, "alloy", "claret")]
    ):
        r = count * 0.04
        a = radians(direction)
        cx, cy = -0.97, -0.035
        if j:
            cx += (r + 1.6) * cos(a)
            cy += (r + 1.6) * sin(a)
        # The smaller wheels start with a gap on their line of centres.
        # Keep the Euler angle unwrapped to avoid interpolation across a seam.
        base = direction + 180 + (180 + direction * 40) / count

        def spin(t):
            lead = 129 * t + 5 * sin(tau * t)
            return (0, 0, (base - lead * 40 / count) if j else lead)

        wheel = s.pivot("wheel_" + str(j), (cx, cy, 0), spin)
        profile = [
            (0, 0.001),
            (r - 0.14, 0.001),
            (r - 0.085, 0.018),
            (r - 0.056, 0.056),
            (r - 0.056, 0.119),
            (r - 0.083, 0.146),
            (r - 0.154, 0.158),
            (0, 0.158),
        ]
        s.add("lathe", (profile, 112), "titanium", (cx, cy, 0))
        s.pin(r - 0.18, 0.016, (cx, cy, 0.166), face, n=112)
        for rad, wire, z, mat in [
            (r - 0.055, 0.008, 0.071, alloy),
            (r - 0.114, 0.009, 0.153, "bright"),
            (r - 0.195, 0.006, 0.177, alloy),
            (r * 0.55, 0.006, 0.176, "bright"),
        ]:
            s.ring(rad, wire, (cx, cy, z), mat, n=104, sides=8)
        s.pin(0.145 * r, 0.077, (cx, cy, 0.2125), "onyx")
        s.ring(r - 0.085, 0.044, (0, 0, 0.298), alloy, wheel, 136, 12)
        s.ring(r - 0.137, 0.012, (0, 0, 0.299), "bright", wheel, 120, 8)
        s.ring(r - 0.085, 0.007, (0, 0, 0.345), "bright", wheel, 120, 8)
        for i in range(count):
            t = tau * i / count
            s.add("box", (0.085, 0.102, 0.066), alloy, polar(r - 0.006, t, 0.298), (0, 0, degrees(t)), wheel)
        for i in range(spokes):
            t = tau * i / spokes
            for offset, wire, z, mat in [(0, 0.022, 0.289, alloy), (0.027, 0.0065, 0.315, "bright")]:
                pts = []
                for k in range(21):
                    u = k / 20
                    rad = 0.211 * r + u * (0.789 * r - 0.132)
                    bend = 0.215 * sin(pi * u) + offset / rad
                    pts.append(polar(rad, t + bend, z))
                s.rail(pts, wire, mat, wheel)
            s.pin(0.031, 0.017, polar(r - 0.11, t, 0.339), "onyx", wheel, 20)
            s.pin(0.017, 0.006, polar(r - 0.11, t, 0.3505), "bright", wheel, 16)
        s.pin(0.23 * r, 0.117, (0, 0, 0.3095), "titanium", wheel, 72)
        s.ring(0.209 * r, 0.012, (0, 0, 0.371), alloy, wheel, 64)
        s.pin(0.142 * r, 0.055, (0, 0, 0.3955), "bright", wheel, 72)
        s.ball(0.106 * r, (0, 0, 0.433), "ruby", wheel, 40)
        s.ring(0.113 * r, 0.024 * r, (0, 0, 0.433), alloy, wheel, 64)
        # An air gap separates each turn of the hairspring and the bridge below.
        spiral = []
        for i in range(201):
            u = i / 200
            spiral.append(polar(0.14 * r + u * (0.86 * r - 0.091), u * 4.75 * tau, 0.398))
        s.rail(spiral, 0.007, "bright" if j != 1 else "alloy", wheel)
        s.pin(0.021, 0.069, polar(r - 0.091, 4.75 * tau, 0.372), "titanium", wheel, 24)
    return s


def wave():
    """Nine phase-offset pendulums. Parallel swing planes keep the bobs clear."""
    s = Shot((0.102, 0.158, 0.19), (0.138, 0.211, 0.239))
    s.paint("lacquer", (0.007, 0.064, 0.103), 0.49, 0.176, 0.65)
    s.paint("jade", (0.045, 0.297, 0.337), 0.49, 0.187, 0.52)
    s.lens(48, 9.08, 1.302, (-114, -97), (13, 15))
    s.light((-3.8, -4.1, 5.8), (0, 0, 1.2), (4.5, 2.1), (1, 0.903, 0.81), 475)
    s.light((2.2, 2.5, 3.8), (0, 0, 0.84), (4, 0.91), (0.447, 0.851, 1), 530)
    s.light((4.25, -1, 2.1), (1.5, 0, 1.29), (0.6, 2.8), (1, 0.597, 0.317), 237)
    s.light((-4.45, 1.39, 2.5), (-1.7, 0, 0.79), (0.8, 2.5), (1, 0.736, 0.469), 182)
    s.light((0.3, 3.2, 3.2), (0.4, 4.5, 0), (4.7, 1.9), (0.369, 0.898, 1), 331)
    z = 3.275
    # Deep blue columns with a solid crossbar carrying nine split bearings.
    s.pin(0.074, 6.73, (0, 0, z), "lacquer", n=48, rot=(0, 90, 0))
    for side in (-1, 1):
        x = 3.218 * side
        s.add("box", (0.268, 2.96, 0.083), "lacquer", (x, 0, 0.0415))
        s.add("box", (0.24, 2.914, 0.013), "alloy", (x, 0, 0.0895))
        s.add("box", (0.223, 2.87, 0.066), "lacquer", (x, 0, 0.129))
        s.pin(0.086, 3.026, (x, 0, 1.675), "lacquer", n=48)
        s.pin(0.129, 0.197, (x, 0, 0.2605), "alloy")
        s.pin(0.105, 0.218, (x, 0, 3.154), "alloy")
        s.pin(0.153, 0.21, (x, 0, z), "jade", rot=(0, 90, 0))
        s.pin(0.085, 0.028, (3.376 * side, 0, z), "bright", rot=(0, 90, 0))
        for offset in (-1, 1):
            s.rail([(x, 1.213 * offset, 0.177), (x, 0.061 * offset, 2.692)], 0.022, "bright")
            s.pin(0.072, 0.078, (x, 1.213 * offset, 0.201), "alloy")
            s.ring(0.149, 0.01, (x + offset * 0.072, 0, z), "bright", n=48, sides=8, rot=(0, 90, 0))
        for level in (0.436, 2.652, 2.72, 3.015):
            s.ring(0.087, 0.009, (x, 0, level), "bright", n=40, sides=8)
    colors = [
        (0.849, 0.164, 0.089),
        (0.954, 0.352, 0.077),
        (0.973, 0.628, 0.129),
        (0.766, 0.842, 0.194),
        (0.237, 0.845, 0.455),
        (0.051, 0.738, 0.625),
        (0.037, 0.628, 0.879),
        (0.127, 0.362, 0.856),
        (0.366, 0.235, 0.749),
    ]
    length, spacing = 2.483, 0.68
    for j, color in enumerate(colors):
        material = "lens_" + str(j)
        s.paint(material, color, 0.01, 0.082, 0.16, 0.91)

        def tilt(t):
            seconds = t * (N - 1) / FPS
            # A common period with delayed phase across the set.
            return 36 * sin(sqrt(9.81 / length) * seconds - j * 0.747 + 1.85), 0, 0

        arm = s.pivot(f"swing_{j}", ((j - 4) * spacing, 0, z), tilt)
        for side in (-1, 1):
            x = side * 0.212
            s.pin(0.112, 0.057, (x, 0, 0), "alloy", arm, 32, (0, 90, 0))
            s.ring(0.111, 0.008, (x, 0, 0), "bright", arm, 36, 8, (0, 90, 0))
            s.rail([(x, 0, -0.104), (side * 0.038, 0, -length + 0.373)], 0.007, "bright", arm)
        s.pin(0.059, 0.133, (0, 0, -length + 0.325), "alloy", arm, 32)
        s.pin(0.071, 0.028, (0, 0, -length + 0.348), "lacquer", arm, 32)
        s.ball(0.251, (0, 0, -length), material, arm, 56)
        for side in (-1, 1):
            s.ring(0.253, 0.005, (0, 0, -length + side * 0.046), "bright", arm, 64, 8)
            s.pin(0.091, 0.018, (0, 0, -length + side * 0.26), "alloy", arm, 48)
            # The fine outer cage clears the glass at every swing angle.
            half = [
                (0.264 * side * sin(pi * k / 28), 0, -length + 0.264 * cos(pi * k / 28)) for k in range(29)
            ]
            s.rail(half, 0.008, "bright", arm)
        s.pin(0.05, 0.058, (0, 0, -length - 0.298), "lacquer", arm, 32)
        s.ball(0.032, (0, 0, -length - 0.338), "alloy", arm, 16)
    return s


def spire():
    """Rotating architectural brise-soleil fins with paired metal guard rails."""
    s = Shot((0.087, 0.105, 0.123), (0.048, 0.064, 0.104))
    s.paint("ivory", (0.826, 0.687, 0.471), 0.146, 0.246, 0.56)
    s.paint("lapis", (0.021, 0.067, 0.346), 0.516, 0.231, 0.55)
    s.paint("copper", (0.759, 0.247, 0.104), 0.917, 0.221, 0.28)
    s.paint("pearl", (0.653, 0.817, 0.867), 0.22, 0.205, 0.59)
    s.lens(51, 8.81, 1.651, (-113, -70), (18, 10))
    s.light((-3.48, -3.9, 5.77), (0, 0, 1.61), (2.51, 3.42), (1, 0.884, 0.77), 401)
    s.light((3.51, -0.95, 5.12), (1.7, 0, 1.64), (0.85, 3.6), (0.61, 0.802, 1), 242)
    s.light((1.74, 3.47, 3.56), (0.09, 0, 1.8), (3.6, 1.24), (1, 0.645, 0.412), 404)
    s.light((-4.48, 1.27, 2.51), (-1.62, 0.23, 1.14), (1.19, 2.4), (0.371, 0.617, 1), 250)
    s.light((0, 4.65, 3.83), (0, 5.12, 0), (6.95, 2.3), (0.208, 0.433, 1), 495)
    for j, (x, y, levels, length, az, sign, mat, trim) in enumerate(
        [
            (-2.14, 0.272, 15, 0.838, -46, -1, "pearl", "steel"),
            (0, -0.114, 22, 0.996, 22, 1, "ivory", "alloy"),
            (2.14, 0.272, 17, 0.838, 69, -1, "lapis", "copper"),
        ]
    ):
        pitch = 0.15
        top = 0.308 + pitch * (levels - 1)
        # An unbroken central shaft and stepped plinth support the stack.
        profile = [
            (0, 0.001),
            (0.728, 0.001),
            (0.771, 0.039),
            (0.771, 0.116),
            (0.722, 0.141),
            (0.26, 0.141),
            (0.146, 0.197),
            (0, 0.197),
        ]
        s.add("lathe", (profile, 88), "titanium", (x, y, 0))
        s.ring(0.766, 0.011, (x, y, 0.098), trim)
        s.ring(0.6, 0.006, (x, y, 0.144), "bright")
        s.pin(0.107, top - 0.197 + 0.132, (x, y, (top + 0.132 + 0.197) / 2), "onyx")
        s.pin(0.131, 0.034, (x, y, top + 0.149), trim)
        s.pin(0.102, 0.012, (x, y, top + 0.172), mat)
        for k in range(levels):
            u = k / (levels - 1)

            def twist(t):
                wave = 24 * sin(tau * (0.68 * t - 0.78 * u + j * 0.23))
                return 0, 0, az + sign * (103 * t + 154 * u + wave)

            group = s.pivot(f"fin_{j}_{k:02d}", (x, y, 0.308 + pitch * k), twist)
            r = length * (0.89 + 0.105 * cos(1.72 * pi * u + 0.42 * j))
            end = r - 0.184
            s.add("box", (2 * end, 0.304, 0.06), mat, group=group)
            s.pin(0.129, 0.046, (0, 0, 0.053), trim, group, 32)
            # A post at each return carries the light upper filament. The
            # heavier lower rail meets the deck along its two straight sides.
            for direction in (-1, 1):
                s.pin(0.024, 0.091, (r * direction, 0, 0.0415), trim, group, 16)
            # Capsule outline begins and ends in the two sides of the same
            # metal post. Leave out the duplicate endpoint to keep the
            # end-cap triangles separated in the tube mesh.
            path = [(end + 0.184 * cos(i * pi / 18), 0.169 * sin(i * pi / 18)) for i in range(10)]
            path += [(-end + 0.184 * cos(i * pi / 18), 0.169 * sin(i * pi / 18)) for i in range(9, 28)]
            path += [(end + 0.184 * cos(i * pi / 18), 0.169 * sin(i * pi / 18)) for i in range(27, 36)]
            path[0] = (r, 0.008)
            path.append((r, -0.008))
            for z, wire, metal in [(-0.002, 0.018, trim), (0.074, 0.006, "bright")]:
                s.rail([(a, b, z) for a, b in path], wire, metal, group)
    return s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    for builder in (orbit, wave, spire):
        builder().save(output / f"{builder.__name__}.nb")


if __name__ == "__main__":
    main()
