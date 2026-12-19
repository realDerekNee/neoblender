Task: a box on a plinth (tool check).

You are Codex, testing a shared 3D scene tool. From the repository root, do exactly these two steps, saying one short
sentence before each:
1. `node live/bin/nb.ts eval --reset <<'NB'` with `units("m")` and `plinth = cyl(0.08, 0.014, segs=64) | ground() | material("matte_black")` then `NB`.
2. `node live/bin/nb.ts eval <<'NB'` with `block = box(0.03, 0.03, 0.03) | bevel(0.002) | on(plinth) | material("gold")` then `NB`.
Then run `node live/bin/nb.ts observe` and stop.
