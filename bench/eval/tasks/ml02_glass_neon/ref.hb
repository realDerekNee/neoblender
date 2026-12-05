orb = sphere(0.3, segs=48) | ground() | mat("clear_glass", transmission=1.0, ior=1.45, roughness=0.02)
ring = torus(0.6, 0.03, segs=64, minor_segs=16) | ground() | mat("emissive_cyan", emission=#00e5ff, emission_strength=10)
