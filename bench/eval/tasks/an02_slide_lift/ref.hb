timeline(fps=30, frames=60)
block = cube(0.3) | ground() | move(-1, 0, 0) | mat("car_paint")
# anim(move=...) is relative to the rest position, so the second leg uses explicit from_pos/to_pos
# (object position = bottom-center pivot)
anim(block, 0..40, move=(2, 0, 0), ease="linear")
anim(block, 40..60, from_pos=(1, 0, 0), to_pos=(1, 0, 0.5), ease="linear")
