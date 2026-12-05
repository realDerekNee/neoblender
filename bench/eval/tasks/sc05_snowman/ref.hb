base = sphere(0.5, segs=48) | ground() | mat("matte_white")
middle = sphere(0.35, segs=48) | on(base) | mat("matte_white")
head = sphere(0.22, segs=48) | on(middle) | mat("matte_white")
# cone apex is +Z; rot(90,0,0) turns it to -Y; base center lands on the head's front surface
nose = cone(0.05, 0, 0.25, segs=24) | rot(90, 0, 0) | move(0, -0.345, 1.92) | mat("matte_plastic", color=#ff7a00)
