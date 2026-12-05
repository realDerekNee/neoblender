timeline(fps=30, frames=120)
piece = box(1.0, 0.3, 0.2) | ground() | merge(cyl(0.1, 0.4, segs=32) | move(0.4, 0, 0.4)) | mat("car_paint")
turntable(piece, 0..120, deg=360, ease="linear")
