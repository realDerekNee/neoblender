"""Write the shared CPU comparison scene and its 4K Radiance map in cwd."""
import math
from pathlib import Path

WIDTH, HEIGHT = 4096, 2048

# Equirectangular rectangles in left-to-right order. The warm softbox
# sits above camera left, and a slim cool panel rims the right edge.
# The remainder is dark but nonzero, like the walls of a photo studio.
PANELS = (
    (1440, 1480, 548, 788, (15, 25, 43)),
    (3588, 3708, 466, 562, (179, 154, 124)),
)

SCENE = """# The only illumination comes from synthetic.hdr.
units("m")
env("solid", color=#000000, strength=1, hdri="synthetic.hdr")
floor = plane(64,64) | mat("matte_white",base_color=#597b91,roughness=.86)
base = cyl(.806,.18,segs=96) | bevel(.026,segs=3) | move(-.40,.08,.09) | mat("matte_white",base_color=#24626e,roughness=.49)
band = torus(.801,.011,segs=96,minor_segs=10) | move(-.40,.08,.065) | mat("gold",roughness=.30)
ring = torus(.530,.194,segs=112,minor_segs=48) | rot(90,0,-19) | move(-.40,.08,.904) | mat("glossy_ceramic",base_color=#f4ecdc,roughness=.38)
coral = sphere(.440,segs=80,rings=44) | move(.801,.072,.440) | mat("glossy_ceramic",base_color=#e15537,roughness=.40)
bead = sphere(.158,segs=52,rings=30) | move(.208,-.727,.158) | mat("gold",roughness=.30)
cam("still",pos=(.12,-5,2.08),target=(.02,0,.775),lens=55)
"""


def rgbe(rgb):
    exponent = math.frexp(max(rgb))[1]
    return tuple(int(math.ldexp(c, 8 - exponent)) for c in rgb) + (128 + exponent,)


def write_map(path):
    with path.open("wb") as out:
        out.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
        out.write(f"-Y {HEIGHT} +X {WIDTH}\n".encode("ascii"))
        for y in range(HEIGHT):
            sky = max(0.0, math.cos(math.pi * (y + .5) / HEIGHT))
            dark = rgbe((.009 + .008 * sky, .014 + .013 * sky, .024 + .020 * sky))
            spans = []
            x = 0
            for left, right, top, bottom, rgb in PANELS:
                if top <= y < bottom:
                    spans.extend(((left - x, dark), (right - left, rgbe(rgb))))
                    x = right
            spans.append((WIDTH - x, dark))
            # Radiance's new-style scanlines use planar R,G,B,E channels.
            row = bytearray((2, 2, WIDTH >> 8, WIDTH & 255))
            for channel in range(4):
                for length, pixel in spans:
                    runs, tail = divmod(length, 127)
                    row.extend(bytes((255, pixel[channel])) * runs)
                    if tail:
                        row.extend((128 + tail, pixel[channel]))
            out.write(row)


if __name__ == "__main__":
    write_map(Path("synthetic.hdr"))
    Path("hdr.nb").write_text(SCENE, encoding="ascii")
