plinth = cyl(0.5, 0.3, segs=64) | ground() | mat("matte_black", color=#111111, metallic=0, roughness=0.7)
ball = sphere(0.3, segs=48) | on(plinth) | mat("gold", roughness=0.15)
light_area("key", pos=(2, -2, 3), target=(0, 0, 0.6), energy=300)
cam("hero", pos=(2.5, -2.5, 1.6), target=(0, 0, 0.6), lens=85)
