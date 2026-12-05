timeline(fps=30, frames=120)
stand = cyl(0.3, 0.1, segs=48) | ground() | mat("rubber")
ball = sphere(0.15, segs=32) | move(0, 0, 1.0) | mat("chrome")
# freq = number of full cycles over the frame range
oscillate(ball, axis="z", amp=0.25, freq=2, 0..120)
