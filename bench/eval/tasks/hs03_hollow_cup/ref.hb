# shell(0.03, open="top") is the idiomatic call, but hb's shell miter makes the wall 0.045 m thick at the
# bottom rim, and cutting a 64-segment cavity out of the 64-segment cylinder leaves an open mesh
# (49 boundary edges); a 48-segment cavity cuts cleanly. See README "Findings".
cup = cyl(0.4, 0.8, segs=64)
  | cut(cyl(0.37, 0.8, segs=48) | move(0, 0, 0.03))
  | ground()
  | mat("glossy_ceramic")
