rails = box(0.08, 0.08, 2.0) | ground() | move(0.3, 0, 0) | mirror(axis="x") | mat("oak_wood")
rungs = cyl(0.03, 0.6, segs=24) | rot(0, 90, 0) | move(0, 0, 0.25) | array_linear(7, offset=(0, 0, 0.25)) | mat("oak_wood")
