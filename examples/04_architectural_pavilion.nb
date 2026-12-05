# Showcase 4: Architectural Pavilion with O(V) Instanced Columns & Sunset Lighting
units("m")
timeline(fps=30, frames=60)
env("sunset", strength=1.2)

ground_slab = plane(16, 16) | mat("concrete", scale=4.0)
plaza = box(6.0, 4.4, 0.24) | bevel(0.03, sel="top_rim", segs=2) | ground() | mat("marble", scale=2.0)

_col = cyl(0.18, 2.6, segs=24) | bevel(0.02, sel="top_rim", segs=2) | mat("matte_white")
inst(_col, at=[
  (-2.4, -1.6, 0.24), (-0.8, -1.6, 0.24), (0.8, -1.6, 0.24), (2.4, -1.6, 0.24),
  (-2.4,  1.6, 0.24), (-0.8,  1.6, 0.24), (0.8,  1.6, 0.24), (2.4,  1.6, 0.24)
], prefix="col")

roof = box(6.6, 5.0, 0.26)
  | bevel(0.04, sel="all", segs=2)
  | move(0, 0, 2.97)
  | mat("walnut")

sculpture = torus(0.65, 0.16, segs=36, minor_segs=18)
  | rot(65, 0, 25)
  | move(0, 0, 1.25)
  | mat("gold", roughness=0.14)

light_sun("sun", dir=(-0.7, -0.5, -0.45), energy=4.2, color=#ffd8a8)
cam("hero", pos=(6.2, -5.8, 2.4), target=(0, 0, 1.3), lens=35)
dolly_cam("hero", from=(6.8, -6.2, 2.6), to=(4.2, -4.4, 1.7), target=(0, 0, 1.3), 0..60, ease="cubic_in_out")
turntable(sculpture, 0..60, deg=180, ease="cubic_in_out")
