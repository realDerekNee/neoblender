# Showcase 1: Precision Mechanical Flange Assembly (CSG + Multi-segment Bevel + O(V) Instancing)
units("m")
env("studio_softbox", strength=1.1)

floor = plane(6, 6) | mat("checker", scale=1.2)
flange = box(1.2, 0.72, 0.14)
  | bevel(0.025, sel="all", segs=2)
  | cut(cyl(0.20, 0.4, segs=32))
  | cut(cyl(0.06, 0.4, segs=20), at=[(-0.42,-0.20,0), (-0.42,0.20,0), (0.42,-0.20,0), (0.42,0.20,0)])
  | ground()
  | mat("brushed_steel")

collar = cyl(0.28, 0.16, segs=36)
  | bevel(0.02, sel="top_rim", segs=2)
  | cut(cyl(0.20, 0.4, segs=32))
  | on(flange)
  | mat("brushed_aluminum")

_bolt = prism(6, 0.055, 0.05) | bevel(0.008, sel="top_rim", segs=1) | mat("gold")
inst(_bolt, at=[(-0.42,-0.20,0.14), (-0.42,0.20,0.14), (0.42,-0.20,0.14), (0.42,0.20,0.14)], prefix="bolt")

light_area("key", pos=(2.5, -2.5, 3.5), target=(0, 0, 0.15), size=(1.8, 1.8), energy=160, color=#fff7ec)
light_area("rim", pos=(-2.2, 2.5, 2.5), target=(0, 0, 0.15), size=(1.5, 1.5), energy=90, color=#cfe4ff)
cam("hero", frame="all", angle=(40, 28), fill=0.72, lens=55)
