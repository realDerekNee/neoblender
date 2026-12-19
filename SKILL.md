---
name: neoblender
description: Ultra-fast, token-efficient headless 3D modeling, animation, and PBR rendering engine for AI agents with native .blend compatibility.
---

# NeoBlender Agent Skill (`neoblender`)

Prefer the compact DSL for fast native iteration. Existing trusted `import bpy` scripts can use `neoblender bpy script.py --out scene.glb`; pass `--native-only` to require native execution or `--blender-only` to force real Blender. NeoBlender compiles compact declarative DSL into watertight meshes, articulated FK/IK animations, 3ms studio previews, built-in PBR path-traced renders, `.glb`/`.usda`/`.3mf`/`.stl`/`.obj`, AND 100% native `.blend` scenes.

## CLI quick reference (no MCP setup required)

From the repository root, put `target/release` on PATH after the README build.
Use a heredoc to create a scene; use `--lint --json` to validate and inspect
`summary.objects`, `wt` (watertight), material names, bounds and animation
tracks. `lint.report.parts[].stats` gives closed-mesh Euler characteristic,
genus, boundary/non-manifold edges and volume. A single connected closed
plate with four nonintersecting through-holes has genus 4; do not interpret
genus this way for disconnected or open meshes. Inspect a top view as well.
`lint.report.framing` gives projected coverage and clipping for the picture size
being rendered (`-W`/`-H`, default 800x600; MCP 512x512). Do not infer
success from a script alone: check the real artifacts.

```bash
mkdir -p out
cat > out/quick.nb <<'NB'
units("m")
base = box(1.4, 0.8, 0.12) | bevel(0.02) | ground() | material("walnut")
part = box(0.7, 0.5, 0.12) | cut(cyl(0.09, 0.4, segs=32), at=[(-0.2,0,0),(0.2,0,0)]) | bevel(0.008) | on(base) | material("brushed_steel")
glass = sphere(0.16) | on(part) | material("clear_glass")
env("studio_softbox", strength=1.2)
cam("hero", frame="all", angle=(38,25), fill=0.8)
timeline(fps=12, frames=12)
turntable(part, 0..12, deg=180)
NB
neoblender eval out/quick.nb --lint --json --out out/model.glb --render out/preview.png --view cam -W 320 -H 240
neoblender eval out/quick.nb --json --pathtrace out/render.png -W 320 -H 240 -s 4
neoblender eval out/quick.nb --json --mp4 out/animation.mp4 --mp4-pathtrace -W 320 -H 240 -s 4
```

The `frames=` endpoint is **inclusive**: frames=12 gives frames 0..12 (13
frames). `--mp4` without `--mp4-pathtrace` uses studio preview, not a path
traced movie. Validate the decoded frame count with
`ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=width,height,nb_read_frames -of json out/animation.mp4`.
`cam(..., frame="all", fill=0.8)` frames all visible objects;
large floors/background objects can make the subject small. Use explicit
camera position/target or a named subject for tighter framing. Inspect the
`--lint --json` projected coverage and iterate the camera or lens rather than
assuming fill is a screen-width percentage.

## Finished pictures in one line: `shot(...)`

Model the subject, then let a designed set light and frame it. Do not hand-place lights,
floors or cameras for product, packshot or hero stills: `shot` brings a backdrop (seamless
sweep or endless floor), studio lights sized and placed for the subject as the camera sees it
(large scrims for gradients on flat faces, tall strips for edge highlights, a top light), a
long-lens camera, world, lens look and colour grade, all scaled to the subject.

```bash
cat > out/shot.nb <<'NB'
units("m")
body = box(0.07, 0.008, 0.15) | bevel(0.004, sel="all", segs=4) | ground() | material("satin_titanium")
shot("hero_dark", subject=body)
NB
neoblender eval out/shot.nb --shots out/looks.png -W 960 -H 540
neoblender eval out/shot.nb --pathtrace out/draft.png -W 960 -H 540 --quality draft
neoblender eval out/shot.nb --pathtrace out/final.png -W 1920 -H 1080 --quality final
```

1. `--shots sheet.png` (MCP `nb_render` `mode: "shots"`) renders the subject under every preset
   in one call (about 0.2 s for five 480x270 drafts) and names them left to right: pick one.
2. Edit with `--quality draft` (4 spp, denoised), deliver with `--quality final` (128 spp,
   adaptive). MCP: `nb_render` `quality`.
3. Presets: `hero_dark` (product on black, glossy black floor, scrim gradients on faces,
   strip-lit edges), `hero_light` (white seamless sweep, top light with a soft contact shadow,
   true colour), `float_light` (subject floating over its soft shadow), `glass_dark` (glass and
   liquids on black velvet: back strips outline every edge, a panel behind lights the liquid),
   `cinematic` (warm hard key, cold rim, a pool of light behind, film look).
4. Adjust instead of re-lighting: `angle=(az, elev)`, `lens=` mm, `fill=` (how much of the
   frame the subject's outline spans: 1 = edge to edge, above 1 crops like a product hero),
   `aspect="4:5"` (frame for that picture shape; default 16:9), `side="left"`,
   `key=` stops on every light, `color=#rrggbb` backdrop, `backdrop="cyc"|"floor"|"none"`,
   `fstop=` or `dof=` (pixels of blur allowed on the subject; small real products stay sharp,
   so depth of field is usually off), `look="cinema"|"none"`, `bloom=`, `view=`, `exposure=`,
   `cam="mine"` to keep your own camera. Call `shot` again to switch presets; a later `env(...)`,
   `look(...)` or `light_*` with a shot light's id (`shot_key`, `shot_strip_l`, ...) overrides that part.
5. A flat floor of your own under the subject is hidden (a warning says so); `backdrop="none"`
   keeps your set. A white or pale subject on `hero_light` / `float_light` gets a light grey sweep
   so it does not vanish into the background (`color=` overrides). `subject=` may be a list; without it every visible object except floors is framed.
6. The grade travels with the scene: `view` `agx-punchy` (contrast for dark sets) or `neutral`
   (Khronos PBR Neutral, true colour for white sets). `--look` / `--exposure` override it.
7. Studio materials (measured metal reflectance): `anodized_aluminum` (any `color=`),
   `space_black`, `polished_aluminum`, `stainless_steel`, `satin_titanium`, `polished_gold`,
   `rose_gold`, `polished_silver`, `sapphire`, `optical_glass`, `matte_glass` (etched phone back,
   any `color=`), `black_glass` (screen off, piano black), `white_ceramic`, `soft_touch`,
   `gloss_plastic`, `silicone`, `knit_fabric`, `leather`.

To iterate on one part of a still, add `--region x,y,w,h` (pixels, or fractions
like `0.25,0.2,0.5,0.4`) to the same `--pathtrace` command: only that rectangle
is traced again and laid into the last render at that path (or `--over last.png`);
nothing outside it changes. Keep -W/-H/-s/--look/--exposure and the camera, or it
is refused. Light the edit throws elsewhere appears only in a full render.
`--revert` puts the replaced pixels back. MCP: `nb_render` `mode: "pathtrace"`
with `out` and `region: [x, y, w, h]`.

- Blender: `neoblender blender ping --json`, then
  `neoblender eval out/quick.nb --blend out/scene.blend --json`,
  `neoblender inspect out/scene.blend --json` and
  `neoblender blender shutdown`. Choose Blender with
  `NEOBLENDER_BLENDER` or compatible bpy Python with `NEOBLENDER_BPY_PYTHON`;
  use a short distinct `NEOBLENDER_BLENDER_SOCKET` for concurrent sessions.
- three.js: install helper dependencies as in README, then
  `neoblender three import 'interop/three/fixtures/index.html?case=product&variant=0' --out out/three.json --frames 3 --fps 30 --width 320 --height 240 --json`;
  `neoblender render out/three.json --pathtrace out/three.png --out out/three.glb -s 4 --json`.
- `--json` returns one stdout document; `ok:false` and a nonzero exit
  include an error code, exact message and repair hint. Successfully written
  outputs appear under `artifacts` even if a later stage fails. Rendering in
  a sandbox can fall back to CPU; inspect the artifact's `details.device`
  rather than advertising a GPU render based on platform or requested device.
- Many renders in one session: run `neoblender daemon start` once, then keep
  using the same commands. Files, `--json` and exit status are identical; only
  GPU start-up disappears. `neoblender daemon stop` when finished
  (`neoblender daemon status --json` shows it). `NEOBLENDER_DAEMON=0` forces
  in-process. If the sandbox forbids the socket or a background process, or
  `NB_*`/`HB_*` settings differ from the daemon's, commands simply run
  in-process; there is nothing to fix.
- `.blend` export/inspect need a working Blender. If its resident daemon
  can't start (sandbox without local sockets), each command runs its own
  Blender process automatically (`blender ping --json` shows
  `"bridge_mode": "oneshot"`); results are the same, just slower.
- If Blender itself crashes at startup, the command starts it once and stops
  with `error.details` (`kind: blender_startup_crash`, signal, log, crash
  report). `cause: metal_gpu_probe` means Blender 5.2.x crashed because the
  sandbox blocks the GPU; Blender 5.3+ (`NEOBLENDER_BLENDER`) starts there.
- If Blender itself exits early or local three.js capture reports a loopback/Chrome
  launch permission error, request the normal execution permission for the
  specific local command. Don't bypass the execution sandbox. If it is still
  denied, report the real error and continue the independent tasks.

## Reliable native bpy, animation and editable export

Start authored scripts with `bpy.ops.wm.read_factory_settings(use_empty=True)`.
Otherwise the factory Cube/Camera/Light are retained and native-only correctly
rejects the scene. For existing projects, prefer full Blender fallback rather
than deleting their contents. This complete native scene is ready to run:

```bash
cat > out/native.py <<'PYTHON'
import bpy
from mathutils import Vector
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, 13
scene.render.fps = 12
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, .5))
obj = bpy.context.object
mat = bpy.data.materials.new("Blue")
mat.use_nodes = True
mat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (.04, .25, .8, 1)
obj.data.materials.append(mat)
obj.keyframe_insert(data_path="location", frame=1)
obj.location.x = 1
obj.keyframe_insert(data_path="location", frame=13)
bpy.ops.object.camera_add(location=(4, -5, 3))
cam = bpy.context.object
cam.rotation_euler = (Vector((.5, 0, .5)) - cam.location).to_track_quat("-Z", "Y").to_euler()
scene.camera = cam
scene.frame_set(1)
PYTHON
neoblender bpy out/native.py --native-only --out out/native.glb --pathtrace out/native.png -W 320 -H 240 -s 4 --json
```

An animated GLB contains glTF `animations[].channels`; verify it, not just
the file extension. The editable DSL export can create both outputs in one
invocation after a successful bridge preflight:

```bash
neoblender blender ping --json
neoblender eval out/quick.nb --out out/anim.glb --blend out/anim.blend --json
neoblender inspect out/anim.blend --json
```

The product fixture moves with time. Sample a full 13-frame sequence at 12 fps
and generate a genuinely path-traced animation:

```bash
neoblender three import 'interop/three/fixtures/index.html?case=product&variant=0' --out out/three13.json --frames 13 --fps 12 --width 320 --height 240 --json
neoblender render out/three13.json --mp4 out/three13.mp4 --mp4-pathtrace -W 320 -H 240 -s 4 --json
ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=width,height,nb_read_frames -of json out/three13.mp4
ffmpeg -v error -i out/three13.mp4 -f framemd5 -
```

**Recovery:** if a local runtime preflight or capture fails, do not run its
dependent inspect/render/export commands until the failing command succeeds.
Request permission for that specific command and retry it once; reuse the same
working Blender socket throughout the session. If a combined export partially
succeeds, see `artifacts` in its JSON and retry only the missing artifact.
For a typo in a DSL script, `error.code = "DSL"` indicates a syntax/evaluation issue, not an invalid CLI flag. Check this document and read the exact error before changing geometry;
`neoblender eval out/quick.nb --lint --json` validates without rendering.
For `.blend` inspection, each action includes `fcurves` with `data_path` and `array_index` as well as `fcurve_count`.

## MCP Token-Saving Workflow
1. **One-Shot Build + Verify + Export**: Call `nb_eval` once with your full DSL script, `lint: true`, `preview: "quad"` (or `"filmstrip"` for animation; add `wireframe: true` to see edges), and `out: ["model.glb", "scene.blend"]`.
2. **Never Guess Coordinates**: Use relational placement `| ground()`, `| on(base)`, `| align(base, x=center, y=center)`, `| beside(base, dir="+x", gap=0.1)`, and `cam("hero", frame="all", angle=(38, 25), fill=0.72)`.
3. **Never Guess Vertex Indices**: Use semantic selectors in `bevel`/`solidify`: `"all"`, `"sharp"`, `"top"`, `"bottom"`, `"sides"`, `"vertical"`, `"horizontal"`, `"top_rim"`, `"bottom_rim"`, `"outer_rim"`.
4. **Iterate Incrementally**: Keep `reset: false` in `nb_eval` to modify only changed parts; a failing `nb_eval` changes nothing, so fix and resend that whole script; use `nb_tx` (`snapshot` / `rollback`) to go back further.
5. **Fast Preview First, Path-Trace/Cycles Last**: Validate geometry with `quad` (~3ms) and motion with `filmstrip` (~25ms), then render final stills/MP4 with built-in `pathtrace` or GPU `cycles`.
6. **Check Before Export, Measure Instead of Guessing**: before writing `.stl`/`.3mf` for printing call `nb_observe` with `mode: "check", profile: "print"` (open or non-manifold edges and inside-out shells are ERRORs; size in mm, volume in cm3, thinnest wall); before a game `.glb` use `profile: "game"` (100k tris per object, UVs under image textures, mirrored or non-uniform object scale); `"general"` (default) checks flipped/inside-out shells, open/non-manifold edges, degenerate tris and duplicate vertices. A clean check is one line. For clearances and fits use `mode: "measure"`: `a` + `b` gives the exact closest distance and points, or INTERSECTING / touching / `a INSIDE b`; `a` alone gives world bounds; `ray_origin` (+ `ray_dir`, default straight down) gives the first hit. CLI: `neoblender check scene.nb --profile print --json`, `neoblender measure scene.nb --between a b --ray 0,0,5 0,0,-1 --bounds a --json` (also `.json` scenes and `.glb`/`.obj`/`.stl` files with `--units mm`). For a target device add `device: "web"` / `"mobile"` / `"pc"` (CLI `--device mobile`, your own budgets with `--device-profile my.json`): the `.glb`'s triangles, vertices, draw calls, GPU texture memory, largest texture, bones, influences and file size against that device's budgets (failing rows, then one summary line). Every `.glb`/`.obj`/`.stl` you export is read back and compared with the scene: nothing is printed when it matches, else one `READBACK[file]` line per difference (missing object, triangle count, bounds, units, up-axis, material, texture; parts that a rig or animation poses but the file holds at rest share one line per rig).
7. **Match a Reference Picture by Numbers, Not by Eye**: when the brief comes with a photo or drawing, compare the model's silhouette with it instead of judging two pictures: `nb_observe` `{"mode": "compare", "reference": "photo.png", "view": "cam"}` (CLI `neoblender compare scene.nb --ref photo.png --view cam --out cmp.png --json`) returns overlap (IoU, passes at 0.90), edge distances in pixels and scene units, and up to six `GAP`s, each naming the object, the 3D surface point and the move that closes it (`OUT`: the picture reaches past the model, grow it there; `IN`: the model reaches past the picture), plus a picture with both outlines. Put a `cam(...)` at the picture's viewpoint (the comparison takes the picture's aspect). For orthographic drawings use `view: "front"|"right"|"top"`: there the drawing is scaled onto the model (`align: "fit"`), so only shape and proportion count. The reference must be a cut-out PNG (transparent background) or the subject on a plain background; floors and backdrops are left out unless named in `targets`. It measures outline only, not colour, material or light.

## Declared Expectations (`expect`)
Lint knows nothing about your brief (a bolt hanging 4 mm over its hole is lint-clean). State fits, clearances, sizes and framing from the brief as `expect(kind, ...)` lines: they are checked after the whole script is built (they may name objects defined later), at the timeline start or `frame=`. A failure is reported with what was measured, e.g. `EXPECT FAIL[bolt_*~flange] L26 touch: bolt_1_2~flange: 4.34 mm apart (want touch within 0.10 mm); 4 of 4 fail`; by default this does not stop the build or change the exit status (`--json`: `expect.failed`, `expect.results[].measured`). Only what you declare is checked.

For delivery, pass `--require-expect` to native CLI `eval` or `require_expect: true` to MCP `nb_eval`. At least one check must exist and all must pass. Failure skips all requested outputs and returns CLI error code `EXPECT` or an MCP tool error. The rejected MCP edit rolls back, including on reset. Lint and post-export read-back are separate diagnostics. Inspect `artifacts[].readback.clean` and `findings` too.
- Two objects: `expect("touch", a, b)` (gap and overlap <= `tol`) · `expect("gap", a, b, min=0.002, max=0.01)` (`min` defaults to 0; negative allows overlap) · `expect("apart", a, b)` · `expect("inside", a, b)` (in b's solid, or within its bounds without crossing it: cavity, container)
- One object: `expect("size", a, x=1.2, z=0.14)` (world bounds) · `expect("pos", a, z=0, anchor="bottom")` (`center` default, `bottom`, `top`) · `expect("watertight", a)` · `expect("check", a, profile="print")` (no ERROR; without `a`: whole scene) · `expect("in_frame", a, cam="hero")` (every vertex; active camera, `aspect=16/9` by default) · `expect("material", a, "gold")`
- Scene: `expect("count", 4, "bolt_*", tag="hw")` (visible objects)
- Objects: variables, ids (`"bolt_1_0"`) or `*` patterns (`"bolt_*"`, all must pass); `_helpers` are not objects; a misspelled name is a DSL error. Lengths in scene units, `tol=` default 0.1 mm, `frame=` on every kind. MCP: `nb_eval` appends failing ones after every call (they persist across incremental calls until `reset`); `nb_observe` `mode: "expect"` lists all (`frame` moves those without their own).

## Compact DSL Cheatsheet

### Primitives
`box(w, d, h)` · `cube(s)` · `cyl(r, h, segs=32)` · `cone(r1, r2, h, segs=32)` · `prism(sides, r, h)` · `sphere(r, segs=32)` · `torus(major, minor, segs=32, minor_segs=16)` · `capsule(r, h)` · `plane(w, d)` · `extrude(pts=[(x,y),...], h=1)` · `revolve(profile=[(r,z),...], segs=36)` · `tube(path=[(x,y,z),...], r=0.1, segs=16)` · `loft(rings=[[...],...])` · `load("asset.glb"|"asset.gltf"|"a.obj"|"a.stl")`
- `load()` keeps glTF materials and textures (PNG/JPEG; base color, metallic-roughness, normal, emissive, alpha, `KHR_texture_transform`, `TEXCOORD_1`, transmission/IOR/clearcoat/volume). Materials are named `<file>/<material>` (reuse or tweak them: `mat("DamagedHelmet/Material_MR", roughness=0.3)`); `| mat(...)` replaces them. A multi-material asset becomes one object per part: `x` plus children `x_<part>` that follow `x` (move, animate, `hide(x)`). What was not imported (WebP/KTX2 textures, skins, animations, vertex colors, unknown extensions) is listed in `warnings`; Draco/meshopt-compressed files are an error (re-export uncompressed).
- Primitives are centered on the origin (z from -h/2 to h/2, `extrude` too), except `revolve`, which keeps the profile's z. Add `| ground()` to stand them on z=0.
- `from_pos=`/`to_pos=` place an object's bottom-center (the summary's `pos` is its box center): after `| ground() | move(1,0,0)` it sits at (1,0,0).

### Pipe Operators (`|`)
- Modeling: `bevel(amt, sel="all", segs=2)` · `solidify(thick, open="top")` · `subsurf(levels=2)` · `decimate(ratio=0.5)`
- Booleans: `cut(tool, at=[...])` · `union(tool, at=[...])` · `intersect(tool)` · `merge(other)` (keep cutter `segs` ≤ 96)
  - Eligible Boolean operations export live Blender modifiers with hidden, parented cutters. The bridge verifies the evaluated mesh or keeps the baked result. Inspect `details.editable_booleans` and `details.boolean_fallbacks`. Later topology edits such as bevel bake earlier steps. Use `editable=false` on a Boolean for a baked result.
  - Every `name = <mesh>` stays a visible object after use: `b = a | merge(c)` leaves `a` and `c` in the scene too. Pass helpers inline (`plate | cut(cyl(0.05, 0.3), at=[(0.4,0.2,0)])`), name them `_c` (hidden), or `hide(c)`.
- Arrays: `mirror(axis="x", merge=true)` · `array_linear(count, offset=(x,y,z))` · `array_radial(count, axis="z", angle=360)`
- Placement: `move(x,y,z)` · `rot(rx,ry,rz)` · `scale(s)` · `fit(size, by="height")` · `ground()` · `on(target, gap=0, center=true, follow=true)` · `align(target, x="center", y="center")` · `beside(target, dir="+x", gap=0)`
  - In a live session, moving or resizing a named support moves the stack on it by the change in its top center, including explicit offsets and translation keys. `center=false` follows Z alone. `follow=false` places once. This works for unparented, unrigged parts during edits. Use parenting for motion during playback. `nb_observe` with `mode: "part"` lists the support.
- Material: `material(preset, base_color=#rrggbb, metallic=0..1, roughness=0..1, ior=1.5, transmission_weight=0..1, coat_weight=0..1, emission_color=#rrggbb, emission_strength=5, tex="noise"|"checker"|"wood"|"marble"|"brushed", scale=4)`
- Presets: `studio_clay`, `brushed_aluminum`, `brushed_steel`, `titanium`, `chrome`, `gold`, `copper`, `matte_black`, `matte_white`, `matte_plastic`, `glossy_ceramic`, `car_paint`, `rubber`, `oak_wood`, `walnut`, `marble`, `concrete`, `checker`, `clear_glass`, `frosted_glass`, `emissive_cyan`, `emissive_warm`, `emissive_magenta`, `fabric`
- Instancing: `inst(proto, at=[(x,y,z),...], rot=[...], scale=[...], mat="gold", prefix="bolt")` (prefix helper prototypes with `_proto = ...` to keep them hidden!). Each `at` is a copy's bottom-center, like `from_pos`: `at=[(x,y,0)]` stands it on the ground.
- Give copies stable names and an explicit pivot with `inst(_bolt, names=["left","right"], at=[(-1,0,0),(1,0,0)], pivot="origin")`. Each name must be unique and unused. The default pivot is `"bottom"`. Use `"center"` for the bounding box center or `"origin"` to retain the prototype coordinate system. Copies can be referenced by name for animation and edits.
- Use `rig = empty(pos=(0,0,1))` and `arm = box(1,0.2,0.2) | parent(rig)` for a transform-only parent. `pivot()` is an alias. Static measurements include parent transforms and use vertex bounds on rotation.
- In a persistent session, `set_material(left, "gold", roughness=0.18)` rebinds just one object, preserving geometry, parent, visibility and animation. The material arguments follow `mat()`. Plain repeated primitives with matching literal parameters and compatible placement operations share mesh storage automatically. Rotations baked with `| rot(...)` keep separate geometry. Use named instances to share those meshes too.

### Lighting, Environment & Camera
- `env("studio_softbox"|"overcast"|"sunset"|"night_neon"|"dark_studio"|"solid"|"sky", strength=1.2)`
- HDRI world: `env("studio_softbox", hdri="studio.hdr", strength=1.0, rotation=90)`: an equirectangular Radiance `.hdr` lights the scene and is the background (the preset is ignored); `rotation=` turns it about Z in degrees (Blender Mapping node `Rotation Z`). A missing or non-`.hdr` file (e.g. `.exr`) is an error: convert it to `.hdr`.
- `light_area("key", pos=(3,-3,4), target=(0,0,0.5), size=(2,2), energy=200, color=#fff7ec)`
- `light_sun("sun", dir=(-0.6,-0.5,-1), energy=3.5)` · `light_point(...)` · `light_spot(...)`; a light declared again under its id replaces it, as an object does
- Real sun for a place and time: `light_sun("sun", lat=29.9792, lon=31.1342, date="2026-12-21", time="16:40", utc=2)` (NOAA solar position; scene +X is east, +Y north; `north=30` if geographic north is turned 30° counter-clockwise from +Y). Colour and energy come from the air unless you give them: a high sun ≈ 4.5 W/m², near sunset deep orange and 2-4 stops darker (expose for it: `--exposure` about -0.5 into the sun, +1..+2 for a lit subject). Without `utc=` the time is local mean solar time (warning); a sun below the horizon is an error that names that day's sunrise and sunset.
- Physical sky: `env("sky", turbidity=1.2, ground=#8a7a66)` follows the scene's sun light (`sun="id"` if there are several), Rayleigh + Mie + ozone with multiple scattering (matches Blender's Multiple Scattering Sky Texture), baked into the world map for every engine; `turbidity` 1.2 very clean (default, ≈ Blender's `aerosol_density=1`) .. 2 clear .. 3 light haze .. 10 very hazy (more aerosol: bigger, brighter glow and a redder, dimmer sun); `strength=` scales sky and auto sun together. The sun disc shows to the camera (added after the trace; the sun light does all the sun's lighting).
- Haze: `visibility=12000` (metres to 2 % contrast) fades distant surfaces into the horizon colour; `env("sky")` brings its own air's haze (`visibility=0`: none). `ground_fog=40, fog_height=4` adds low fog (visibility at the ground, height in m). Any `env(...)`, still renders; `fog=` is the slower path-traced volume.
- **Prefer `light_rig(subject)` to guessing positions and watts** for product / studio shots: `light_rig(vase, roles="key,fill,rim", side="right", type="area", key=3, temp=5600)` places role lights around the subject as the camera sees it (key 40° to camera-right and 35° up; fill and rim on the other side; `roles="all"` adds back and top) at `dist=3` subject radii, power from `key=` irradiance in W/m² (3 ≈ Blender's Sun at strength 3), softness from fixed angular sizes. It resolves after the whole script (final subject size, auto-framed camera), so it follows scale and camera changes; lights are `rig_key`, `rig_fill`, ...; calling it again replaces them (`id="other"` for a second rig). Metal subjects usually want `roles="all"` (the top light).
- Place one light by what it does (resolved after the script, from the camera): `light_area("spec", highlight=ball, dist=2, irradiance=6)` puts the highlight where the camera's ray toward `ball` hits it (or on a point `(x,y,z)` as the camera sees it); `direct=obj` sits on the surface normal; `light_spot("s", shadow=(x,y,0), caster=ball)` drops the caster's shadow on the point. `irradiance=` sets the power from the distance; errors name the line (no camera, ray misses, light blocked by another object).
- Units (as Cycles): area `energy` is watts from one face, irradiance on its axis `E = P/(π d²)` while small against `d` (`irradiance=` / `key=` use the exact rectangle formula); point/spot `E = P/(4π d²)`; sun `energy` is W/m². Area lights are invisible to camera rays (seen only in reflections).
- Lens and film look on path-traced stills and MP4: `look()` (restrained: a little vignetting, halation and grain) or `look("cinema", vignette=0.35, chromatic=0.3, halation=0.5, grain=0.3)` (each 0..1, 0 = off; `look("none")` turns it off). Lens first (chromatic aberration, vignetting), then film (warm halation around highlights, fine mid-tone grain that changes every frame); applied to the finished picture, so every renderer gives the same result. Studio previews, `--cycles` / `--eevee` and `.blend` don't carry it.
- `cam("hero", frame="all", angle=(38, 25), fill=0.72, lens=50, dof_fstop=2.8)` · exact placement: `cam("hero", pos=(4,-4,2), target=(0,0,0.5), lens=35)` (`target=` also takes an object: its box center); with no `cam(...)` at all the scene is shot as `cam("main", frame="all")`

### Animation & Articulated Rigs (FK + IK)
- `timeline(fps=30, frames=90)`
- `anim(obj, 0..60, move=(0,0,1), rot=(0,0,180), scale=(1.2,1.2,1.2), ease="cubic_in_out")`
  - `move=` / `rot=` are offsets from the object's **rest** transform, not from the end of an earlier `anim`; `scale=` is the end scale.
  - To chain moves, give each leg absolute positions:
    `anim(b, 0..40, to_pos=(1,0,0), ease="linear")` then `anim(b, 40..60, from_pos=(1,0,0), to_pos=(1,0,0.5), ease="linear")` (also `from_rot=`, `from_scale=`).
- Easing: `linear`, `ease_in`, `ease_out`, `ease_in_out`, `cubic_in_out`, `spring`, `bounce`, `step`
  - Defaults: `anim`, `ik`, `dolly_cam` and `follow_path` use `cubic_in_out`; `turntable` and `orbit_cam` use `linear`.
  - Pass `ease="linear"` for constant speed.
- Verbs: `turntable(obj, 0..90, deg=360)` · `orbit_cam("hero", target=obj, 0..90, deg=180, elev=25, radius=3.0, start_angle=-45)` (azimuth in degrees from +x) · `dolly_cam("hero", from=(...), to=(...), target=(...), 0..90)` · `follow_path(obj, points=[...], 0..90)` · `oscillate(obj, axis="z", amp=0.15, freq=2, 0..90)` (sine, `freq` = cycles over the range)
- Rigs & IK:
```hb
rig("arm") {
  bone("base", head=(0,0,0), tail=(0,0,0.4))
  bone("upper", parent="base", tail=(0,0,1.2))
  bone("forearm", parent="upper", tail=(0,0.7,1.2))
}
upper_mesh = capsule(0.08, 0.8) | move(0,0,0.8) | attach("arm.upper") | mat("car_paint")
ik("arm", tip="forearm", 0..60, from=(0,0.7,1.2), to=(0.5,0.6,0.9), ease="cubic_in_out", chain=2)
```
- `ik(..., chain=N)` rotates only the last `N` bones up to `tip` (Blender `chain_count`), so `chain=2` keeps `base` upright; default `0` = whole chain (the base tilts too). Set once per tip. `.blend` gets the same IK chain; `.glb` from native DSL (CLI, MCP, WASM) bakes the motion into joint rotations. The GLB holds no solver. CLI and MCP check exported channels, times and authored or baked key values. In CLI JSON look for `artifacts[].readback.animation`. Explicit bpy exports keep Blender’s baking policy.
- The IK solve is Blender's default (Standard) IK solver, so poses match Blender's own IK constraint. `pole=(x,y,z)` turns the chain's rest bend toward the pole (exported as pole target + pole angle). Like Blender, a perfectly straight chain cannot bend toward a target on its own axis: give the rest pose a slight bend.
- Existing `.blend` projects: `load_blend("scene.blend")` or call `nb_blend` (`action: "inspect"`) first!

## Blender vocabulary
Use `solidify`, `material`, `base_color`, `transmission_weight`, `coat_weight`, `emission_color`, `track_to`, `copy_location`, `copy_rotation`, `limit_location`, and `limit_rotation`. For animation use `interpolation="LINEAR"`, `"CONSTANT"` or `"BEZIER"` (auto smooth handles). Previous names and `ease=` remain accepted. The native subdivision modifier uses Loop subdivision, not Catmull–Clark.
