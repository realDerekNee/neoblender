# Showcase 2: Luxury Studio Product Turntable (Glass Refraction + Clearcoat + Neon + Marble + Animation)
units("m")
timeline(fps=30, frames=60)
env("dark_studio", strength=0.85)

floor = plane(10, 10) | mat("marble", scale=2.5)
plinth = cyl(0.95, 0.22, segs=48)
  | bevel(0.03, sel="top_rim", segs=3)
  | ground()
  | mat("walnut")

neon_ring = torus(0.86, 0.018, segs=48, minor_segs=14)
  | move(0, 0, 0.238)
  | mat("emissive_cyan", emission_strength=8.0)

vessel = revolve(profile=[(0.0, 0.0), (0.36, 0.0), (0.46, 0.25), (0.40, 0.62), (0.20, 0.85), (0.24, 0.96), (0.0, 0.96)], segs=40)
  | shell(0.025, open="top")
  | on(plinth)
  | mat("clear_glass", color=#eef8ff, ior=1.48, roughness=0.02, transmission=0.98)

core_orb = sphere(0.18, segs=32, rings=20)
  | move(0, 0, 0.62)
  | mat("gold", roughness=0.12)

accent_a = capsule(0.08, 0.55) | move(0.62, 0.0, 0.50) | mat("car_paint", color=#d81c28)
accent_b = box(0.24, 0.24, 0.36) | bevel(0.03, sel="all", segs=3) | move(-0.62, 0.15, 0.40) | mat("chrome")

light_area("key", pos=(3.2, -2.8, 3.8), target=(0, 0, 0.6), size=(2.2, 2.2), energy=220, color=#fff4e4)
light_area("fill", pos=(-3.5, -2.0, 2.4), target=(0, 0, 0.5), size=(2.6, 2.6), energy=95, color=#a8d0ff)
light_area("rim", pos=(0.5, 3.8, 3.2), target=(0, 0, 0.6), size=(2.0, 1.5), energy=150, color=#ffeedd)
cam("hero", pos=(2.4, -2.6, 1.65), target=(0, 0, 0.58), lens=50, dof_fstop=2.8, dof_focus=3.6)

oscillate(core_orb, axis="z", amp=0.08, freq=1.0, 0..60)
turntable(accent_b, 0..60, deg=180, ease="cubic_in_out")
orbit_cam("hero", target=(0, 0, 0.58), 0..60, deg=120, elev=22, radius=3.4, start_angle=-50, ease="cubic_in_out")
