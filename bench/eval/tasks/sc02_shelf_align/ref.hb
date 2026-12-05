board = box(1.2, 0.3, 0.04) | move(0, 0, 1.02) | mat("walnut")
red_cube = cube(0.2) | on(board) | align(board, x="min", y="min") | mat("matte_plastic", color=#d62828)
jar = cyl(0.08, 0.25, segs=32) | on(board) | mat("glossy_ceramic")
tall_box = box(0.15, 0.15, 0.3) | on(board) | align(board, x="max", y="max") | mat("matte_plastic", color=#1d3557)
