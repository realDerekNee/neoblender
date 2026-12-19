"""Two deterministic held-out animation fixtures. No assets or prior renders."""
import math
from pathlib import Path
import sys

out = Path(sys.argv[1])
out.mkdir(exist_ok=True, parents=True)
fast = '''# Cinnabar. High-speed crossing, secondary reflections, reveal behind rails.
timeline(fps=24, frames=24)
env("dark_studio",strength=0.16)
deck = box(18,9,0.08) | move(0,0,-0.04) | mat("matte_black", color=#161f28,roughness=0.32)
ball = sphere(0.34,segs=96,rings=48) | move(-1.47,0,0.345) | mat("car_paint",color=#da321c,roughness=0.19)
anim(ball, 0..24, move=(2.94,0,0), ease="ease_in_out")
back = box(9,0.15,5) | move(0,1.4,2.4) | mat("matte_black",color=#172836)
'''
for i in range(3):
    x = (i - 1) * .77
    fast += f'rail_{i} = cyl(0.045,2.6,segs=48) | move({x},-0.48,1.3) | mat("brushed_steel",roughness=0.19)\n'
fast += '''light_area("key",pos=(-1.8,-1.0,2.3),target=(0,0,0.3),size=(2.6,0.7),energy=120,color=#fff4df)
light_area("rim",pos=(1.7,1.1,1.85),target=(0,0,0.35),size=(2,0.15),energy=145,color=#9dceff)
light_area("strip",pos=(1.8,-1.9,1),target=(0,0,0.3),size=(0.15,1.8),energy=32,color=#ffe6db)
cam("run",pos=(0,-5.5,1.25),target=(0,0,0.41),lens=50)
'''
detail = '''# Iris. Brushed bronze bezel and concentric machined grooves on a fine pitch.
timeline(fps=24,frames=24)
env("dark_studio",strength=0.28)
deck = box(12,12,0.1) | move(0,0,-0.05) | mat("matte_black",color=#161615)
plate = cyl(0.87,0.13,segs=192) | bevel(0.015,sel="all",segs=4) | move(0,0,0.066) | mat("brushed_steel",color=#665f58,roughness=0.28)
edge = torus(0.825,0.012,segs=192,minor_segs=12) | move(0,0,0.137) | mat("gold",roughness=0.21)
hub = cyl(0.266,0.15,segs=160) | bevel(0.01,sel="all",segs=4) | move(0,0,0.089) | mat("brushed_steel",color=#34444a,roughness=0.32)
inlay = torus(0.246,0.003,segs=160,minor_segs=10) | move(0,0,0.165) | mat("gold",roughness=0.17)
'''
for i in range(40):
    detail += f'groove_{i} = torus({.297+i*.011:.5f},0.0017,segs=144,minor_segs=8) | move(0,0,0.132) | mat("brushed_steel",roughness=0.23)\n'
for i in range(72):
    a = i * math.pi / 36
    detail += f'mark_{i} = box(0.004,{.052 if i % 6 == 0 else .023},0.002) | rot(0,0,{i*5}) | move({-math.sin(a)*.771:.6f},{math.cos(a)*.771:.6f},0.132) | mat("gold",roughness=0.22)\n'
detail += '''light_area("ribbon",pos=(-1.5,0.7,1.75),target=(0,0,0.14),size=(0.28,2.6),energy=75,color=#fff0cd)
light_area("skystrip",pos=(1.1,1.3,1.0),target=(0,0,0.12),size=(0.125,1.9),energy=65,color=#d7ebff)
light_area("fill",pos=(1.2,-1,2),target=(0,0,0.12),size=(1.9,2),energy=33,color=#ffdeba)
cam("face",pos=(0.5,-2.5,2.35),target=(0,0,0.14),lens=58)
dolly_cam("face", from=(0.5,-2.5,2.35),to=(0.34,-2.38,2.24),target=(0,0,0.14),0..24,ease="ease_in_out")
'''
for k, src in [('fast',fast),('detail',detail)]:
    (out / (k+'.nb')).write_text(src)
