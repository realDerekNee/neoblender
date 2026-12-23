"""Procedural local emitters along a gallery. No downloaded assets."""

print("""env("dark_studio", strength=0.018)
floor = plane(24,24) | mat("ceramic", color=#455268, roughness=0.48)
cam("gallery", pos=(1.2,-8.1,2.15), target=(0.0,0.15,0.65), lens=40)
back = box(20,0.1,8) | move(0,5,4) | mat("matte_white",color=#37364f)
""")
for j in range(5):
    for i in range(13):
        x, y = (i - 6) * 1.42 + (j % 2) * 0.71, (j - 2) * 1.95
        z = 0.45 + ((5 * i + 2 * j) % 7) / 8
        color = ["#ff8548", "#ffbd80", "#61aaff", "#92d4ff"][(i + j * 2) % 4]
        ident = f"{j}_{i}"
        print(
            f'post_{ident} = cyl(0.24,{z},segs=32) | bevel(0.02,sel="all",segs=2) | move({x},{y},{z / 2}) | mat("aluminum",color=#606574,roughness=0.32)'
        )
        print(
            f'cap_{ident} = sphere(0.14,segs=24,rings=12) | move({x},{y},{z + 0.16}) | mat("chrome",roughness=0.16)'
        )
        print(
            f'light_point("l{ident}",pos=({x - 0.325},{y - 0.17},{z + 0.2}),radius=0.032,energy=8,color={color})'
        )
