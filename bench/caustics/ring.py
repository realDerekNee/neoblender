"""Generate an original faceted brilliant-cut solitaire with a tapered four-claw basket."""

from math import cos, pi, sin
from pathlib import Path


def points(r, z, offset=0, alternate=0):
    return [
        (
            round(r * cos((j + offset) * pi / 8), 6),
            round(r * sin((j + offset) * pi / 8), 6),
            round(z + alternate * (j % 2), 6),
        )
        for j in range(16)
    ]


rings = [
    points(0.006, 1.90),
    points(0.38, 2.207, 0.5),
    points(0.38, 2.221, 0.5),
    points(0.305, 2.269, 0, 0.029),
    points(0.206, 2.35, 0.5),
]
scene = f"""# Original rose-gold solitaire on a slate ground.
units("m")
shank = torus(0.96,0.094,segs=128,minor_segs=28) | rot(90,0,0) | move(0,0,1.054) | material("gold",base_color=#f8b28b,roughness=0.145)
basket = torus(0.277,0.032,segs=64,minor_segs=16) | move(0,0,2.082) | material("gold",base_color=#ffd2b4,roughness=0.11)
stone = loft(rings={rings}) | material("clear_glass", alpha=1,base_color=#fafdff,transmission_weight=1,ior=2.417,roughness=0.008)
"""
for i in range(4):
    a = (i + 0.5) * pi / 2
    path = [
        (round(r * cos(a), 6), round(r * sin(a), 6), z)
        for r, z in ((0.136, 1.983), (0.26, 2.05), (0.362, 2.178), (0.367, 2.236), (0.348, 2.259))
    ]
    scene += (
        f'claw{i} = tube(path={path},r=0.032,segs=16) | material("gold",base_color=#ffd2b4,roughness=0.12)\n'
    )
    scene += f'tip{i} = sphere(0.032,segs=16) | move{path[-1]} | material("gold",base_color=#ffd2b4,roughness=0.12)\n'
scene += """slate = plane(100,100) | material("matte_black",base_color=#182239,roughness=0.31,ior=1.34)
env("solid",color=#b7cbe5,strength=0.42)
light_area("main",pos=(-2.9,-2.1,4.4),target=(0,0,1.4),size=(1.66,3.8),energy=183,color=#fff2dc)
light_area("edge",pos=(1,2.3,2.9),target=(0,0,1.5),size=(0.52,3.4),energy=134,color=#b6dfff)
light_area("top",pos=(1.52,-0.3,4.9),target=(0,0,2.22),size=(0.61,0.62),energy=71,color=#fffaff)
light_area("strip",pos=(3.4,-2.7,1.04),target=(0,0,1.8),size=(0.39,2.44),energy=80,color=#ffc89d)
cam("hero",pos=(4.51,-5.12,4.57),target=(0,0,1.2),lens=53)
"""
Path(__file__).with_suffix(".nb").write_text(scene)
