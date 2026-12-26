---
name: neoblender
description: Ultra-fast, token-efficient headless 3D modeling, animation, and PBR rendering engine for AI agents with native .blend compatibility.
---

# NeoBlender Agent Skill (`neoblender`)

Prefer the compact DSL. Trusted `import bpy` scripts: `neoblender bpy script.py --out scene.glb` (`--native-only` / `--blender-only`). The DSL compiles to watertight meshes, FK/IK animation, previews, path-traced renders, `.glb`/`.usda`/`.3mf`/`.stl`/`.obj` and native `.blend`.

## First picture

Before building, choose a time of day, the lightest and darkest shapes, and
one important joint. Sketch the light path and the walking or motion path.
Keep the hero well lit. Give the shadow side a different value and hue.
Build identifying details into the first picture. Keep them through edits.

Use metres, +Z up, +X right, front faces toward −Y. Name parts. Place simple
primitives by their centres. Rotate before placing. For a floor at Z=0,
`plinth = box(2,1,.4) | bevel(.02) | move(0,0,.2) | mat("oak")`
puts the top at .4. Leave a few pixels at delivery size for latches,
joints and small features. Turn the camera until the viewer can see how
things fit, including both the approach and the receiving face.

### Choose the light from the brief

For an exterior use one line from this table. Each call provides both the
sky and one key. Use a manual `cam` with it. Omit `env`, `shot` and extra suns
when using this rig. Preserve local practical lights such as shop windows.

| Scene | One complete starting rig | Design cue |
| --- | --- | --- |
| First light | `weather("dawn")` | Apricot horizon, cool sky, long warm side shadows. Leave room for sky or water reflections. |
| Clear day | `weather("noon")` | Blue dome, bright ground and crisp short shadows. Give the eaves real depth. |
| Cloud cover | `weather("overcast")` | Layered cloud, broad shadows. Separate materials with differences in value and keep a dark anchor. |
| Night | `weather("night")` | Cool moonlight. Add warm area lights at the actual lit openings and lamps. Show their pools on the ground. |

`azimuth=` steers the key in degrees (0 in front at −Y, 90 on the right at
+X). Turn it across the surface to reveal relief. `strength=` sets the sky
fill, `energy=` sets the key, both absolute. If shadows wash out, reduce
fill first. For instance `weather("noon", azimuth=55, strength=.5)`.
Repeated weather calls replace the world and the light named `weather_key`.
For a physical sun position use the separate geographic sky workflow below.

For products, characters and explanations let the brief choose the palette.
A warm subject reads against a petrol-blue field, a cool subject against
ochre or peach. Use colour in broad surfaces. Keep the subject bright and
pick at least one genuinely dark accent. Check the silhouette against the
local background in greyscale. A pure white packshot is a specific request.

**Mark every feature the brief asks to see.** End its mesh definition with
`| tag("must_see")` to use the object name. For a multi-part feature put
`| tag("must_see:front rack")` on each piece to measure their combined outline.
Give a small but important part like the latch its own label. A large visible
frame can mask a hidden latch in a group score. Tag the actual meshes.
Keep to 24 labels per check. Split larger lists into batches.

Save one example below as `scene.nb` and run
`neoblender eval scene.nb --device cpu --lint --json --pathtrace draft.png -W 768 -H 768 -s 8`.
Read `warnings`, `lint.report.framing` (including `hint`) and `lint.report.composition` when present.

- In `composition.subjects` check each `label` at the frame of interest.
  `visible_fraction` is the visible share of its **in-frame** silhouette.
  Also check `visible_pixels`, `clipped` and `behind_camera`. A tiny sliver
  at the edge can score 1. Counts use `composition.sample_size`. High
  transmission and low alpha do not block this estimate. Read `notes` for
  skipped checks on large scenes.
- Read `blockers` before changing the model. When offered, compare
  `composition.camera.predicted` against the current view. Try appending
  `composition.camera.command` for a still, then re-render and check every
  subject. For a fixed view, shift the offending prop or open up the gap.
  For motion, verify one camera across the full travel. A moving `main` track
  overrides added stills, so adjust its keys directly. If changing the view
  would break the brief, preserve it and reposition the occluder instead.
- Check `edges` where ground or scenery meets empty space. Each `at` is a
  fraction from the top left. Extend the set. Use `| tag("cover")` to check
  a custom backdrop, especially curved scenery, and `| tag("edge_ok")` for an intentional edge. Fix
  `missing_material` and inspect `default_clay` for forgotten finishes.
  Use `| tag("clay_ok")` if the clay finish is intentional.
- **Open the PNG.** Check the silhouette, glass, contrast, contact shadows
  and small details. Geometry alone cannot tell if an object reads clearly.

**Check the relationships, too.** Pick a real reference part. Add the
appropriate lines to your scene, substituting your own names and clearances.
`expect` measures the finished scene. Pass `--require-expect` to CLI
`eval` to block export on failed or missing checks. Read
`expect.results[].frame`, `observed`, `measured` and `hint` in JSON.

```text
expect("offset", desk, doorway, axis="y", min=2)
expect("offset", seat, deck, axis="z", anchor="top", reference="top", min=.3, max=.5)
expect("supported", foot, deck, tol=.002)
expect("connected", arm, axle, frame=0, through=24, tol=.002)
expect("straight", pin, joint, tip, plane="xy", frame=0, through=24, tol=.002)
expect("offset", upper, lower, axis="z", anchor="origin", reference="origin", min=.005, frame=0, through=24)
```

- `offset` measures first minus second on a signed world axis. Choose
  `x`, `y` or `z` and set min, max or both. Each point defaults to
  `center`. Use `bottom` or `top` on the world bounds, or `origin` for
  the transformed local zero of a pivot, including an `empty`. A positive Y
  offset places the first object deeper if the entrance faces −Y.
- `supported` checks surface contact, overlapping footprints and bottom
  height against a horizontal support top. Use `touch` for sloping faces.
  `connected` allows parts to interpenetrate. `straight` tests the middle
  point against the segment between the outer two in 3D or the given plane.
- For these checks and `touch`, `gap`, `apart`, `inside`, add
  `frame=0, through=24` to test **every integer frame** inclusive,
  up to 256 per interval. Declare only the interval when a joint should
  remain connected. Also verify attachment order and clearance. Open
  intermediate frames to check the motion between poses.

### Finish the design after the first correct picture

1. Start with the parts that give the object its identity. Give large surfaces
   thickness and believable transitions. Offset trim and inlays to prevent
   flicker. Space highlights, shadows and one strong accent across the frame.
2. **After the first correct render, do a separate detail pass.** Inspect the
   largest plain area, an exposed edge and a connection. Add the few real
   features you'd see there at this distance. A dial needs ticks and a pointer,
   a closure needs both halves of its catch, a roof needs fascia and a soffit.
   Follow forces through a mechanism. Show where an arm pivots, what guides
   it and which surfaces actually grip. Leave quiet space around the detail.
3. Re-run lint and open the entire frame at delivery size. Trace all four
   edges. Check for a cropped foreground leg, a strip of empty world or
   a post crossing the focal point. Verify each requested feature by name.
   Keep the original finish and layout on targeted edits. Compare start,
   middle and end again after adding moving details. Also check two poses
   inside each interval. Keep decorations on their parent. Preserve the
   order along a track or stem and show both ends of a hinge.

### Objects, characters and assemblies

```nb
units("m")
base = cyl(0.085,0.025,segs=64) | bevel(0.004,segs=4) | ground() | mat("walnut")
body = sphere(0.065,segs=64) | scale(1,1,1.25) | on(base) | mat("white_ceramic")
band = torus(0.065,0.003) | move(0,0,0.106) | mat("polished_gold") | tag("must_see")
shot("hero_light", subject="all", angle=(24,16), fill=0.84, color=#25747a)
```

- Use one `shot` for the whole group. Include handles, feet, outlying hardware
  and shadows. `subject=body` frames only that object. Use `subject="all"` or
  list every important part. Let `shot` match the output. Use explicit
  `aspect` on older binaries (they assume 16:9). CLI shots default to the evaluation size,
  HTTP to the eval size and MCP to square. A later render keeps that camera.
- Aim for 70–85% coverage on the limiting axis, with breathing room on all
  sides. Start near frontal for faces, 20–30° across for depth, 35–60° up for
  holes or layered parts. Separate the layers in screen space. For cutaways
  expose a section of the shell so the internals can actually be seen.
- `shot("hero_light", color=#25747a)` picks a coloured sweep.
  A bare `shot()` gives a neutral studio with an automatic sweep.
  Check for washed-out
  edges and a visible contact shadow. For a required pure white field
  use `packshot`, a slightly darker off-white body and distinct edge bevels.
  On dark subjects keep a readable lit edge. For colored glass use a thin
  wall with a visible interior, a dark edge reflection and a tinted insert.
  A thick second shell over the moving parts can hide the whole explanation.
- For characters use soft shapes (`sphere(0.1) | scale(1.25,0.8,1)`), a readable
  pose and a few contrasting features. Separate limbs from the body in
  silhouette. For hard surfaces bevel before rotating or placing. Vary
  roughness between parts.
- Wood runs along mesh X. To turn a board and its grain together, define
  `_board = box(2,0.54,0.04) | mat("oak")` and then use
  `inst(_board, at=[(0,0,0)], rot=[(0,0,90)])`. A direct pipe
  `| rot(0,0,90)` bakes the turn into the vertices and leaves grain along X.
  For fine grain try `mat("oak")`. On a two-color preset like
  `mat("knit_fabric",color=#f4edd8)`, the second tone follows the tint.
  Set `color2=` to pick it yourself. Use `amount=0.15` to soften wood,
  marble, noise or checker color contrast. Older builds ignore this control
  so specify nearby colors with explicit `tex=` for portability.
- For "warmer" change only `balance="warm"` on the same shot. For a lower
  view reduce only the second angle. Preserve materials, names, positions and
  lens unless requested. For recoloring use `set_material` on the named part.
  Compare both images and make sure visible details survived the edit.

### Rooms and buildings

1. **Walk in.** Draw one continuous route from the foreground to a landing
   at the threshold. Leave room to walk under beams and turn past furniture.
   Mark the floor height at each destination. Can a visitor actually step
   onto it, reach the seat or turn at the bottom of the stairs? Keep an
   object described as 'at the back' there even when a nearer spot scores
   better. Use `expect("pos", ...)` for depth and support height.
   Decide what the visitor sees through the opening. Build that destination,
   the doorway and the supports first. Leave a real gap between the jambs.
2. **Frame the view through the door.** Start near eye level. Trace the line
   from the lens to the destination through the opening. Slide sideways until
   the posts separate from the interior details. Show where the feature
   meets its support. Check the opening behind it for competing lines
   and make sure the contact reads at thumbnail size. For a high view, check that
   the canopy clears the destination. For a plan, cut away the roof, keep
   wall thickness and door reveals, and clear a route between rooms.
3. **Build out from the route.** Carry details around the visible corners.
   Check roof slopes in profile. Add sills, soffits, railings, caps, return
   walls and a few courses of offset masonry with recessed joints. Cluster
   low planting beside the approach. Layer quieter trees and hills behind
   the building. Keep branches off the entrance and the roof silhouette clear.

Here the walk meets a tiled court at z=0.07 m. Look through the gate to
the turquoise vessel. Adjust the camera before adding the planting.

```nb
units("m")
walk = path([(-1.4,-10),(-1.4,-5),(0,-2),(0,0)],w=1.4,curb=0.1)
court = paving(6.4,5,tile=(0.8,0.4),gap=0.012) | move(0,2.5,0)
west = box(1.9,0.7,2.65) | move(-2.25,0.35,1.395) | mat("concrete",color=#eed4ad)
east = box(1.9,0.7,2.65) | move(2.25,0.35,1.395) | mat("concrete",color=#eed4ad)
lintel = box(6.4,0.7,0.3) | move(0,0.35,2.87) | mat("walnut") | tag("must_see")
cap = box(6.8,1.42,0.12) | bevel(0.012) | move(0,0.35,3.08) | mat("matte_plastic",color=#36464a)
plinth = box(1,1,0.6) | bevel(0.015) | move(-0.6,3.7,0.37) | mat("concrete")
urn = revolve([(0.25,0),(0.52,0.6),(0.46,0.95),(0.23,1.22),(0.3,1.27),(0.26,1.27),(0.19,1.21),(0.2,1.05)]) | on(plinth) | mat("glossy_ceramic",color=#138582) | tag("must_see")
expect("offset", plinth, lintel, axis="y", min=3)
expect("pos", plinth, z=0.07, anchor="bottom", tol=0.005)
expect("pos", lintel, z=2.72, anchor="bottom", tol=0.005)
expect("supported", urn, plinth, tol=0.002)
cam("gate",pos=(2.4,-9.8,2.05),target=(0.15,0.75,1.4),lens=46)
weather("noon",azimuth=48)
land = box(150,150,0.1) | move(0,0,-0.05) | mat("matte_plastic",color=#a8a879) | tag("floor")
hedge = shrub(0.85,w=1.6,detail=2) | move(-2.05,-0.85,0)
ash = tree(5.2,w=3.8,seed=8,fade=0.17) | move(4.4,6,0)
hills = ridge(120,12,depth=18,layers=3,seed=9,fade=0.3) | move(0,42,0)
```

- Match the setting to the route. These meshes span X, run through Y and rest at z=0. Rotate about Z before placing. Keep their built-in finishes.
- `cut = tunnel(4,4.8,10,span=18,rise=9,stone=#cfb28b)` bores a real passage through a planted hillside. The first three lengths give clear width, crown height and total depth. Allow for the arch at the top corners. Carry the track through both portals. `span` and `rise` size the hill, `color` tints its slope.
- `front = masonry(7,3.5,.36,opening=(-1,0,1.6,2.5),tile=(.5,.22))` lays staggered blocks on both faces with a through opening at (center X, sill Z, width, height). Raise the sill for a window. Show what lies beyond it. Continue returns, trim and furniture around the opening.
- `bank = grove(15,6,4,kind="bamboo",count=14,layers=2,seed=8,fade=.15)` gives jointed stems and narrow leaf sprays. Omit `kind` for woodland. `count` is per layer. Place bands behind gaps, with distant `ridge` silhouettes beyond. Keep foreground rocks and foliage off steps, seats and openings.
- Look through each gap to the next layer. Give the far wall a return,
  a reveal and traces of use appropriate to the room. When the brief calls
  for a library, workshop or shop, carry its contents up to any occupied
  mezzanine. Keep the feet of foreground objects outside the walking route.
- Site meshes start at z=0. `path` and `road` take an XY centerline.
  Use gentle bends and run the path out of view. For gravel, embed small
  stones in a continuous bed with a defined edge. `w` excludes curbs on
  paths and roads. `road([(-12,-4),(12,-4)],w=5.6)` adds curbs on both
  sides. On `paving` the border is inside the footprint. Use `curb=0` to
  omit it. A separate `curb(8,w=0.16,h=0.14)` runs along X.
- Keep the built-in materials. Use `color=` for the main tint, `edge=` for
  paving or path borders, `bark=` for trees. Vary `seed` and height across
  clusters. Keep branches clear of walls. Use a trunk setback of at least half the canopy width. For nearby joints and foliage use `detail=2`, for middle distance
  use 1, for distant context use 0 and raise `fade` toward 1 for paler tones.
  Ridges span X and rise in layers toward +Y. Turn them to face the view.
- If eaves go black, raise sky fill. For washed-out stone, reduce the fill
  or angle the sun across the facade. Check the horizon and all four corners
  after moving the camera. Continue the ground beyond the farthest backdrop.

For a room, arrange furniture around the walk. Frame the destination
between foreground pieces. If a table intrudes, move it fully into view
or back it out of the way. Leave the camera side open and extend the floor
and walls beyond the view, including reflections. Tag only deliberate
scenery with `tag("backdrop")` so lint can isolate the subject. Try this
lighting setup for a metre-scale interior.

```nb
floor = box(9,9,0.08) | move(0,0,-0.04) | mat("concrete",color=#dfd6c9)
wall = box(9,0.1,5) | move(0,1.5,2.5) | mat("matte_plastic",color=#f5f3ee) | tag("backdrop")
plinth = box(1.4,0.75,0.6) | bevel(0.025,segs=3) | ground() | mat("walnut")
vase = sphere(0.3) | scale(1,1,1.4) | on(plinth) | mat("glossy_ceramic",color=#227472) | tag("must_see")
env("studio_softbox", strength=0.85)
light_area("window",pos=(-2,-2,3),target=(0,0,0.8),size=(2,2.2),energy=145,color=#fff7ef)
light_area("fill",pos=(2,-2.5,2),target=(0,0,0.8),size=(1.7,1.7),energy=50,color=#f1f7ff)
cam("hero",pos=(1.3,-3.7,1.55),target=(0,0,0.8),lens=53)
```

For a light with `pos=` use `energy=` in watts. Reserve `irradiance=` for
effect placement. Doubling the entire set's dimensions, light sizes and
distances needs four times the watts. Check whites under a neutral fill first.
When a wall looks dingy, bring broad light into the room from the camera
side or open the side away from view. Keep directional shadows under ledges.
For night keep a cool ambient fill and a warmer pool of light near each
fixture. Pair a visible emissive surface with an actual light.

### Motion and inclined parts

Light the moving parts across a field that contrasts with them.
Extend a matte floor and back wall well outside the frame and light both.
Keep junctions away from moving edges. Give the active parts a color accent
against a quieter base, with contrasting pins, washers and end stops.

Build the moving parts relative to a pivot, with static supports outside its
hierarchy. Transform order matters. Rotate first, then translate. A bar along
+X rises toward +Z with **negative** Y rotation. Check each end numerically
before repeating a slope. Translation keys use bottom-center, not mesh center.

```nb
timeline(fps=24,frames=24)
hinge = empty(pos=(-0.5,0,0.2))
beam = box(1,0.12,0.1) | bevel(0.012) | move(0.5,0,0) | mat("car_paint",color=#d05729) | parent(hinge) | tag("must_see")
pin = cyl(0.09,0.2) | rot(90,0,0) | move(-0.5,0,0.2) | mat("brushed_steel") | tag("must_see")
anim(hinge,0..24,from_rot=(0,0,0),to_rot=(0,-90,0),ease="smooth")
env("studio_softbox",strength=0.65)
light_area("key",pos=(-1,-2,2),target=(0,0,0.7),size=(1,1),energy=55)
cam("hero",pos=(0.65,-3,1.2),target=(0,0,0.7),lens=65)
```

Choose an angle where the travel crosses the picture, with a clear gap
between moving and fixed parts. Build the mechanism before the decoration.
Show the axis with a pin, bearing or guide, give the support a foot, and
place an asymmetric detail on the moving part so its rotation reads.
Design the halfway pose too. Check the fixed contact, the moving tip and
each clearance there. Close any accidental gap at the stop. For staged
motion key separate time intervals with a visible hold between actions.

Check the sequence side by side. Match each moving detail to the same
attachment in every pose, including its order along the parent. Preserve
a shared axis through the entire turn. Keep adjacent pieces together as
they unfold. A joint can be easy to spot yet disconnected. Check contact
with `expect("touch", a, b, frame=12, tol=0.002)` where appropriate.
Tag and inspect the junction itself if its silhouette matters.
Keep the camera fixed on the entire travel envelope. For a 36 mm sensor,
distance ≈ lens_mm × max(projected width, projected height × aspect) /
(36 × desired fill), plus depth clearance. Check the start, maximum excursion
and end with separate `--frame` renders (here 0, 12, 24). A moving part can
leave the picture halfway even when both endpoints fit. Check that each
attached detail moves with it and that stationary references stay still.

## Studio shot options

For a preset comparison add `--shots looks.png`. For a finished still use
`--quality final` instead of the draft sample count. Keep the same aspect.

1. One call gives lint, a sheet of every preset on your model (`--shots`, about 0.3 s; MCP
   `nb_render` `mode: "shots"`) and a draft of your shot. Look once, change the preset name or an
   argument, then render the final (128 spp; MCP `quality: "final"`). Do the detail pass before final delivery.
   MCP relight without re-tracing: `nb_render` `mode: "relight"`, `gains` = light id (shot_key, world,
   emissive, ...) to a non-negative multiplier or [r, g, b]. Use `device: "cpu"` for the CPU.
   The same session can change gains, `look` and `exposure` on a captured frame. Up to eight active
   groups plus world and emissive fit. Combine lights with `aliases` (light ID to group name).
   For a cutout PNG use `--pathtrace out.png --device cpu --transparent`. Remove any visible
   floor. The world still appears in glass and reflections. Keep the same flag on region edits.
   Skip LightMix, volumes, haze and bloom for this shot.
   For ambient contact on transparent film, add `--contact-shadow 0,0.49,0.9`.
   Set the first number to the bottom Z of the product, then choose the occlusion
   radius in world units and the opacity from 0 to 1. Keep all three for patches.
   Native MCP and HTTP use `contact_shadow: {"z":0,"radius":0.49,"opacity":0.9}`.
   In MCP use `nb_render` with `mode: "pathtrace"` and `transparent: true`. HTTP `/render`
   accepts the same options, including `device`, `quality`, `look` and `exposure`.
   For visible glass on CPU try `-s 12 --glass-samples 24` with `--pathtrace`, `--lightmix` or
   `--mp4-pathtrace`. MCP pathtrace and relight take `samples: 12, glass_samples: 24`. The second
   number is the total for directly visible transmissive surfaces. Keep the base high enough for
   fine texture elsewhere. See the [CPU guide](docs/CPU_RENDERING.md#more-samples-on-visible-glass).
   For more stable CPU path-traced movies, try `--seed 42` to repeat the pixel sample pattern
   across frames. Check for stationary noise. Omit it to retain the four-phase sampler.
   For a denoised CPU movie at zero shutter, `--temporal-filter` checks the previous frame
   against the current camera, object and depth before blending. For offline rendering, use
   `--temporal-filter=centered` instead to check both adjacent frames. A cut may trace one
   extra frame on each side. Both options support a fixed seed.
   Use the same seed on both the original still and any region edits.
   MCP `nb_render` modes `pathtrace` and `relight` accept `seed` from 0 through 4294967295.
   Keep that value fixed while relighting a capture.
   To reproduce a table-based AgX display, use `--agx-lut ./AgX_Base_sRGB.cube` with the traced
   PNG or `relight`. Compare `environment.agx_profile` from `doctor --agx-lut <file> --json` with
   the output's `details.agx_profile`. The [CPU guide](docs/CPU_RENDERING.md#choosing-an-agx-display-table)
   covers the environment fallback and local table requirements.
   Save one capture with `--lightmix shot.exr` alongside the optional `--pathtrace original.png`.
   Add `--exr-compression zip` for lossless storage, or keep the raw default for older readers.
   Repack a saved frame via `neoblender relight shot.exr --out new.exr --exr-compression zip`.
   Reopen it without the scene via `neoblender relight shot.exr --out lit.png --gains '{"world":0.5}'`.
   Apply your final choices to the lights in the script. CLI `--lights sheet.png` shows these balances:
   `as_lit`, `low_key` (side-lit, mostly black), `edges` (rim-lit outline), `top` (falls off top to
   bottom), `warm`, `cool`. Keep one by adding `balance="top"` to the shot.
2. Presets: `hero_dark` (black, glossy floor, gradients, edge strips), `closeup` (product-page close-up on
   black: long lens, the body overfills the frame and is cut at the bottom on purpose, as product pages
   do; frame on the body, e.g. a watch case; do not lower its fill to show the whole product),
   `hero_light` (white sweep, soft contact shadow; pale subjects get a light grey sweep), `packshot`
   (catalogue: pure white, one clean directional shadow), `float_light` (floating over its shadow),
   `glass_dark` (glass and liquids: black velvet, edges drawn white, liquid backlit), `lineup`
   (`copies=4, colors=[#1d1d1f, #e3e4e5, #9bb5ce]`: a colour row seen from above, cropped at the
   bottom; colors go on the copies' main material), `cinematic` (warm key, cold rim, film look).
3. Arguments: `angle=(az, elev)` (az 0 = camera in front on -y, positive swings it toward +x: model the
   product facing -y; raise elev to look into open products), `fill=` (subject size in the
   frame; above 1 crops the bottom), `aspect="4:5"`, `lens=`, `side="left"`, `key=` (stops),
   `color=` (backdrop), `backdrop="cyc"|"floor"|"none"`, `fstop=`, `look="cinema"|"none"`, `view=`,
   `exposure=`, `cam="mine"`, `subject=[a, b]`, `balance=` (see `--lights`).
4. Studio materials (measured metals): `anodized_aluminum`, `space_gray_aluminum` (matte, bead-blasted),
   `space_black`, `polished_aluminum`,
   `stainless_steel`, `satin_titanium`, `polished_gold`, `rose_gold`, `polished_silver`, `sapphire`,
   `optical_glass`, `matte_glass` (etched phone back, opaque), `opal_glass` (frosted white bottle),
   `black_glass` (screen, piano black), `white_ceramic`, `soft_touch`, `gloss_plastic`, `silicone`,
   `knit_fabric`, `leather`; any takes `color=`.
   Pictures: `material(..., image="art.svg")` (SVG text and shapes, or PNG/JPEG) lights up on an
   emitting material, else is printed. UVs follow the part: thin parts flat across the face (upright as
   seen from -y), round parts around z centred on -y (`project="flat"|"wrap"`).
   - PBR maps on `mat` or `set_material` take `base_color_map="ink.png"`, `emission_map=`,
     `normal_map=`, `alpha_map=` (green, `alpha_cutoff=0.5` for a cutout), `orm_map=` (occlusion R,
     roughness G, metallic B) or separate `ao_map=`, `roughness_map=`, `metallic_map=`. Use
     `project="uv"` to keep imported UVs. See docs/CPU_RENDERING.md for factors and wrap modes.
   - Screen, watch face: `glass | material("black_glass", image="face.svg", emission_color=#ffffff,
     emission_strength=2.5)`, the SVG shaped like the glass on black. Products sell with the screen on.
   - Label: a 0.15 mm tube just outside the bottle (`revolve` a thin rectangle) `| material("paper",
     color=#ffffff, roughness=0.6, image="label.svg")`; art as wide as the circumference, centred.
   - Knurled crown, ribbed cap: a dark core (`space_black`) with 36 ribs standing 0.2 mm proud
     `| array_radial(36, axis="x")` in `stainless_steel`; the end face matte (the case metal), never a
     polished disc.
   - Premium reads thin: glass nearly to the body's edge (a lip of 0.5 mm at most, then the rounded
     side), screen art edge to edge (black border under 1 mm), every edge bevelled. A watch strap
     enters the case: its ends sit 1 mm inside the case's top and bottom faces, nearly the case's
     width, flush with the back. Thick rims, gaps and straps behind the case read as a toy.
5. Check `details.device`. `--device cpu` is a supported path for previews
   and final renders. Respect the host's device and resource limits.

## CLI quick reference (no MCP setup required)

From the repository root, put `target/release` on PATH after the README build.
Use a heredoc to create a scene; use `--lint --json` to validate and inspect
`summary.objects`, `wt` (watertight), material names, bounds and animation
tracks. `lint.report.parts[].stats` gives closed-mesh Euler characteristic,
genus, boundary/non-manifold edges and volume. A single connected closed
plate with four nonintersecting through-holes has genus 4; do not interpret
genus this way for disconnected or open meshes. Inspect a top view as well.
For contact, inspect `lint.report.contacts` (up to 2.5 mm) and `NEAR_GAP` (up to 25 mm).
An `INSIDE` warning reports sampled enclosure with separated surfaces. Verify
intentional nesting and clearances with `neoblender measure scene.nb --between a b --json`.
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

For smoother Studio stills and filmstrips add `--studio-samples 4` or set
`studio_samples` on an MCP preview. Keep 1 (default) for fast edits. Use
16 for fine detail. Path tracing has a separate `--samples` setting.
Studio keeps procedural presets in object space as parts move. It filters
subpixel noise and approximates relief from adjacent samples on the same
face. Check the final lighting and highlights with `--pathtrace`.

For a single pose, use `eval --frame 10 --require-expect` or pass `frame: 10`
to `nb_eval`. It sets bounds, spatial lint, checks without an explicit frame,
stills and native OBJ/STL/3MF export for this call. Checks with their own
`frame=` keep that frame. GLB and USDA keep the animation.

The `frames=` endpoint is **inclusive**: frames=12 gives frames 0..12 (13
frames). `--mp4` without `--mp4-pathtrace` uses studio preview, not a path
traced movie. Validate the decoded frame count with
`ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=width,height,nb_read_frames -of json out/animation.mp4`.
`cam(..., frame="all", fill=0.8)` frames all visible objects;
large floors/background objects can make the subject small. Use explicit
camera position/target or a named subject for tighter framing. Inspect the
`--lint --json` projected coverage and iterate the camera or lens rather than
assuming fill is a screen-width percentage.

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
2. **Never Guess Coordinates**: Use relational placement `| ground()`, `| on(base)`, `| align(base, x="center", y="center")`, `| beside(base, dir="+x", gap=0.1)`, and `cam("hero", frame="all", angle=(38, 25), fill=0.72)`.
3. **Never Guess Vertex Indices**: Use semantic selectors in `bevel`/`solidify`: `"all"`, `"sharp"`, `"top"`, `"bottom"`, `"sides"`, `"vertical"`, `"horizontal"`, `"top_rim"`, `"bottom_rim"`, `"outer_rim"`.
4. **Iterate Incrementally**: Keep `reset: false` in `nb_eval` to modify only changed parts; a failing `nb_eval` changes nothing, so fix and resend that whole script; use `nb_tx` (`snapshot` / `rollback`) to go back further. Release unused snapshots with `nb_tx` and `{"action":"drop","name":"v1"}`.
5. **Fast Preview First, Path-Trace/Cycles Last**: Validate geometry with `quad` (~3ms) and motion with `filmstrip` (~25ms), then render final stills/MP4 with built-in `pathtrace` or GPU `cycles`.
6. **Check Before Export, Measure Instead of Guessing**: `nb_observe` `mode: "check"` with `profile: "print"` before `.stl`/`.3mf` (open/non-manifold edges and inside-out shells are ERRORs; size in mm, volume in cm3, thinnest wall), `profile: "game"` before a game `.glb` (100k tris per object, UVs under image textures, mirrored or non-uniform scale), `"general"` (default: flipped shells, open edges, degenerate tris, duplicate vertices); a clean check is one line. Fits: `mode: "measure"` with `a` + `b` (closest distance and points, or INTERSECTING / touching / `a INSIDE b`), `a` alone (world bounds), `ray_origin` (+ `ray_dir`, default down; first hit). CLI: `neoblender check scene.nb --profile print --json`, `neoblender measure scene.nb --between a b --ray 0,0,5 0,0,-1 --bounds a --json` (also `.json`, `.glb`/`.obj`/`.stl` with `--units mm`). Device budgets: `device: "web"|"mobile"|"pc"` (CLI `--device mobile`, `--device-profile my.json`) checks the `.glb`'s triangles, draw calls, texture memory, bones and size. Native exports report `READBACK[file]` differences for GLB, OBJ, STL and 3MF. The 3MF check includes physical units, mesh data, material bindings and build placements. It accepts NeoBlender's own output layout only.
7. **Match a Reference Picture by Numbers, Not by Eye**: `nb_observe` `{"mode": "compare", "reference": "photo.png", "view": "cam"}` (CLI `neoblender compare scene.nb --ref photo.png --view cam --out cmp.png --json`) gives the silhouette overlap (IoU, passes at 0.90), edge distances and up to six `GAP`s naming the object, the 3D point and the move that closes it (`OUT`: grow there; `IN`: the model reaches past the picture), plus a picture with both outlines. Put a `cam(...)` at the picture's viewpoint; for orthographic drawings use `view: "front"|"right"|"top"` (scaled onto the model, `align: "fit"`). The reference must be a cut-out PNG or the subject on a plain background; floors and backdrops are left out unless named in `targets`. Outline only, not colour or light.

## Live view (letting people watch)

When the person you work for wants to watch you build, set `NEOBLENDER_LIVE=share` on the process that runs NeoBlender (the MCP server, `neoblender serve`, or your CLI calls). It opens a room on neoblender.flowith.io and prints `NeoBlender live: anyone with this link can watch: https://neoblender.flowith.io/r/…` on stderr; over MCP your first tool answer also carries the link, and `serve` reports it in `GET /health`. Give them that link. CLI calls from the same folder reuse their room for 12 hours, so one link follows the task. Anyone with the link can watch (nobody can edit), also after you have finished: a room keeps the session for 30 days after its last call. Every call, the scene, the previews you are shown and the stills you render (path trace, Cycles, EEVEE, also when saved to a file) are sent there, so only turn it on when they want it. Your tool answers are unchanged. Big scenes stream fine (meshes travel once); a single mesh of about 10 M triangles or more is shown to watchers as its outline, and a room keeps the first 384 MB of a session: if NeoBlender prints either, tell the user and offer an export (`--out scene.glb`) for the full model.

## Declared Expectations (`expect`)
Visibility tags check sight lines. State fits, sizes and framing as `expect(kind, ...)` lines, checked after the whole script (at the timeline start or `frame=`); a failure reports what was measured, e.g. `EXPECT FAIL[bolt_*~flange] L26 touch: bolt_1_2~flange: 4.34 mm apart (want touch within 0.10 mm)`, without stopping the build (`--json`: `expect.failed`, `expect.results[].measured`).

For delivery, pass `--require-expect` to native CLI `eval` or `require_expect: true` to MCP `nb_eval`. At least one check must exist and all must pass. Failure skips all requested outputs and returns CLI error code `EXPECT` or an MCP tool error. The rejected MCP edit rolls back, including on reset. Lint and post-export read-back are separate diagnostics. Inspect `artifacts[].readback.clean` and `findings` too.
- Two objects: `expect("touch", a, b)` (gap and overlap <= `tol`) · `expect("gap", a, b, min=0.002, max=0.01)` (`min` defaults to 0; negative allows overlap) · `expect("apart", a, b)` · `expect("inside", a, b)` (in b's solid, or within its bounds without crossing it: cavity, container)
- One object: `expect("size", a, x=1.2, z=0.14)` (world bounds) · `expect("pos", a, z=0, anchor="bottom")` (`center` default, `bottom`, `top`) · `expect("watertight", a)` · `expect("check", a, profile="print")` (no ERROR; without `a`: whole scene) · `expect("in_frame", a, cam="hero")` (every vertex; active camera, default aspect at declaration follows shot sizing, 16/9 without a host size) · `expect("material", a, "gold")`
- Scene: `expect("count", 4, "bolt_*", tag="hw")` (visible objects)
- Objects: variables, ids (`"bolt_1_0"`) or `*` patterns (`"bolt_*"`, all must pass); `_helpers` are not objects; a misspelled name is a DSL error. Lengths in scene units, `tol=` default 0.1 mm, `frame=` on every kind. MCP: `nb_eval` appends failing ones after every call (they persist across incremental calls until `reset`); `nb_observe` `mode: "expect"` lists all (`frame` moves those without their own).

## Compact DSL Cheatsheet

### Primitives
`box(w, d, h)` · `cube(s)` · `cyl(r, h, segs=32)` · `cone(r1, r2, h, segs=32)` · `prism(sides, r, h)` · `sphere(r, segs=32)` · `torus(major, minor, segs=32, minor_segs=16)` · `capsule(r, h)` · `plane(w, d)` · `extrude(pts=[(x,y),...], h=1)` · `revolve(profile=[(r,z),...], segs=36, closed=false)` · `tube(path=[(x,y,z),...], r=0.1, segs=16)` · `loft(rings=[[...],...])` · `load("asset.glb"|"asset.gltf"|"a.obj"|"a.stl")`
- Native GLB export and `load()` preserve a DSL `tex=` recipe, bump strength and its local coordinates in `extras.neoblender`. Other viewers get the standard PBR factors. Anisotropy strength also uses `KHR_materials_anisotropy`.
- For other viewers, `neoblender eval in.nb --out portable.glb --bake-materials 512` embeds standard PNG maps. In MCP, pass `bake_materials: 512` to `nb_eval` with a GLB in `out`.
- In JavaScript, use `scene.glb({ bakeMaterials: 512 })`. Use 64–2048 pixels per side. Start at 512 and inspect fine details at 1024. The export copy trades editable procedures for larger textures. Separate a procedure from existing image maps before baking.
- `load()` keeps glTF materials and PNG/JPEG textures (PBR maps, `KHR_texture_transform`, `TEXCOORD_1`, transmission/IOR/clearcoat/volume), named `<file>/<material>` (tweak: `mat("DamagedHelmet/Material_MR", roughness=0.3)`; `| mat(...)` replaces). A multi-material asset becomes `x` plus children `x_<part>` that follow `x`. What was not imported (WebP/KTX2, skins, animations, vertex colors) is listed in `warnings`; Draco/meshopt files are an error.
- Basic solids like `box`, `cyl` and `extrude` run from z=-h/2 to h/2. Add `| ground()` to stand them on z=0. `revolve` keeps the profile's z. Site meshes start at z=0.
- For a washer or bezel use `revolve([(.6,0),(1,0),(1,.2),(.6,.2)],closed=true)`. Draw a simple section of at least three points entirely off the axis. Repeating the first off-axis point also closes the section. Open profiles cap each free end across to the axis.
- Give `loft` at least two rings with the same number of points, three or more per ring. Use `closed=true` with at least three rings to join the last ring to the first. Use positive whole numbers for segments, sides and array counts.
- `from_pos=`/`to_pos=` place an object's bottom-center (the summary's `pos` is its box center): after `| ground() | move(1,0,0)` it sits at (1,0,0).

### Pipe Operators (`|`)
- Modeling: `bevel(amt, sel="all", segs=2)` · `solidify(thick, open="top")` · `subsurf(levels=2)` · `decimate(ratio=0.5)`
- Booleans: `cut(tool, at=[...])` · `union(tool, at=[...])` · `intersect(tool)` · `merge(other)` (keep cutter `segs` ≤ 96)
  - Eligible Boolean operations export live Blender modifiers with hidden, parented cutters. The bridge verifies the evaluated mesh or keeps the baked result. Inspect `details.editable_booleans` and `details.boolean_fallbacks`. Later topology edits such as bevel bake earlier steps. Use `editable=false` on a Boolean for a baked result.
  - Every `name = <mesh>` stays a visible object after use: `b = a | merge(c)` leaves `a` and `c` in the scene too. Pass helpers inline (`plate | cut(cyl(0.05, 0.3), at=[(0.4,0.2,0)])`), name them `_c` (hidden), or `hide(c)`.
- `mirror(axis="x", merge=true)`, `array_linear(count, offset=(x,y,z))` and `array_radial(count, axis="z", angle=360)` keep imported material parts and both UV sets.
- Placement: `move(x,y,z)` · `rot(rx,ry,rz)` · `scale(s)` or `scale(sx,sy,sz)` · `fit(size, by="height")` · `ground()` · `on(target, gap=0, center=true, follow=true)` · `align(target, x="center", y="center")` · `beside(target, dir="+x", gap=0)`
  - In a live session, moving or resizing a named support moves the stack on it by the change in its top center, including explicit offsets and translation keys. `center=false` follows Z alone. `follow=false` places once. This works for unparented, unrigged parts during edits. Use parenting for motion during playback. `nb_observe` with `mode: "part"` lists the support.
- Material: `material(preset, base_color=#rrggbb, metallic=0..1, roughness=0..1, anisotropy=0..1, ior=1.5, transmission_weight=0..1, coat_weight=0..1, emission_color=#rrggbb, emission_strength=5, tex="noise"|"checker"|"wood"|"marble"|"brushed"|"grain", scale=4, image="art.svg", project="auto")`; frosted glass: `tex="grain", scale=3000, amount=0.03` (keep it subtle; the soft sheen comes from roughness); `bump=0` drops a texture's bump
- Use six-digit sRGB hex for portability. Current builds also accept `mat(#3af)` as `mat("matte_plastic", color=#33aaff)`. Check session warnings for dropped material keywords or texture names.
- Presets: `studio_clay`, `brushed_aluminum`, `brushed_steel`, `titanium`, `chrome`, `gold`, `copper`, `matte_black`, `matte_white`, `matte_plastic`, `glossy_ceramic`, `car_paint`, `rubber`, `oak_wood`, `walnut`, `marble`, `concrete`, `checker`, `clear_glass`, `frosted_glass`, `emissive_cyan`, `emissive_warm`, `emissive_magenta`, `fabric`
- Instancing: `inst(proto, at=[(x,y,z),...], rot=[...], scale=[...], mat="gold", prefix="bolt")` (prefix helper prototypes with `_proto = ...` to keep them hidden!). Each `at` is a copy's bottom-center, like `from_pos`: `at=[(x,y,0)]` stands it on the ground.
- Use `inst(_asset, at=[(0,0,0),(1,0,0)])` to keep all imported materials and share one mesh per part. An explicit `mat="gold"` replaces all parts with a single material. Choose an unused prefix or give each root a unique name.
- Give copies stable names and an explicit pivot with `inst(_bolt, names=["left","right"], at=[(-1,0,0),(1,0,0)], pivot="origin")`. Each name must be unique and unused. The default pivot is `"bottom"`. Use `"center"` for the bounding box center or `"origin"` to retain the prototype coordinate system. Copies can be referenced by name for animation and edits.
- Use `rig = empty(pos=(0,0,1))` and `arm = box(1,0.2,0.2) | parent(rig)` for a transform-only parent. `pivot()` is an alias. Static measurements include parent transforms and use vertex bounds on rotation.
- `delete(left)` or `delete([left, right])` frees those names and removes their imported parts, object animation and constraints. Ordinary children keep their local transform and become roots. Reassign `left = ...` to keep links and animation. Expectations and lighting targets still check for missing subjects.
- `set_material(left, "gold", roughness=0.18)` rebinds one object (arguments as `mat()`), keeping geometry, parent and animation. Repeated identical primitives share mesh storage; `| rot(...)` bakes separate geometry (use named instances to share).

### Lighting, Environment & Camera
- `env("studio_softbox"|"overcast"|"sunset"|"night_neon"|"dark_studio"|"solid"|"sky", strength=1.2)`
- HDRI world: `env("studio_softbox", hdri="studio.hdr", strength=1.0, rotation=90)`: an equirectangular Radiance `.hdr` lights the scene and is the background (the preset is ignored); `rotation=` turns it about Z in degrees (Blender Mapping node `Rotation Z`). A missing or non-`.hdr` file (e.g. `.exr`) is an error: convert it to `.hdr`.
- `light_area("key", pos=(3,-3,4), target=(0,0,0.5), size=(2,2), energy=200, color=#fff7ec)`
- `light_sun("sun", dir=(-0.6,-0.5,-1), energy=3.5)` · `light_point(...)` · `light_spot(...)`; a light declared again under its id replaces it, as an object does
- Real sun: `light_sun("sun", lat=29.9792, lon=31.1342, date="2026-12-21", time="16:40", utc=2)` (NOAA position; +X east, +Y north, `north=` turns it); colour and energy follow the air unless given (sunset: orange, 2-4 stops darker; expose with `--exposure`); a sun below the horizon is an error naming sunrise and sunset.
- Physical sky: `env("sky", turbidity=1.2, ground=#8a7a66)` follows the sun light (`sun="id"` if several), matches Blender's Multiple Scattering Sky; `turbidity` 1.2 clean .. 3 light haze .. 10 very hazy; `strength=` scales sky and sun.
- Haze: `visibility=12000` (metres to 2 % contrast) fades distance; `ground_fog=40, fog_height=4` adds low fog; `fog=` is the slower path-traced volume.
- Outside `shot`, prefer `light_rig(subject, roles="key,fill,rim", side="right", key=3, temp=5600)` to guessing positions and watts: role lights around the subject as the camera sees it (`roles="all"` adds back and top, good for metal), `dist=3` radii, `key=` irradiance in W/m²; resolved after the script; lights `rig_key`, ...; calling it again replaces them.
- Place one light by what it does: `light_area("spec", highlight=ball, dist=2, irradiance=6)` puts the highlight where the camera sees `ball` (or a point); `direct=obj` on the surface normal; `light_spot("s", shadow=(x,y,0), caster=ball)` drops the shadow there.
- Units (as Cycles): area `energy` is watts from one face, irradiance on its axis `E = P/(π d²)` while small against `d` (`irradiance=` / `key=` use the exact rectangle formula); point/spot `E = P/(4π d²)`; sun `energy` is W/m². Area lights are invisible to camera rays (seen only in reflections).
- Ray visibility (Cycles' Object > Visibility): `ray_visibility("strip", "glossy")` = only reflections see it (a sweep line that lights nothing, casts no shadow); `ray_visibility("fill", glossy=false)` lights without a highlight; types `camera diffuse glossy transmission shadow`, objects and lights; exported to `.blend`.
- Pin the integrator for a film: `render_settings(clamp_indirect=30, filter_glossy=1)` (NeoBlender and the `.blend` use the same values).
- One line-up copy differs: `restyle("back__shot1", coat_roughness=0.03, color=#2a2b2e)` (any `material()` keyword; applied after the shot makes its copies `part__shotN`).
- Lens and film look on path-traced stills and MP4: `look()` (restrained) or `look("cinema", vignette=0.35, chromatic=0.3, halation=0.5, grain=0.3)` (each 0..1; `look("none")` off); applied to the finished picture; not in studio previews, `--cycles` or `.blend`.
- `cam("hero", frame="all", angle=(38, 25), fill=0.72, lens=50, dof_fstop=2.8)` · exact placement: `cam("hero", pos=(4,-4,2), target=(0,0,0.5), lens=35)` (`target=` also takes an object: its box center); with no `cam(...)` at all the scene is shot as `cam("main", frame="all")`

### Animation & Articulated Rigs (FK + IK)
- `timeline(fps=30, frames=90)`
  - Frame numbers are inclusive. To export only the middle of an animation,
    write the tracks first and then `timeline(fps=24, start=120, end=168)`.
    GLB puts the object, bone and camera channels on the same 0–2 second
    clock and samples the original curves at the cuts. Later animation
    commands can extend the end frame again.
  - FPS must be positive. Give whole nonnegative playback bounds with start ≤ end.
    Keyframes can fall between frames. An edit ending at 4.75 extends playback through frame 5.
    Use `anim(b, frame=12, to_pos=(1,0,0))` for a single target value.
    Editing a span replaces its interior keys on that channel. Adjacent legs
    share the previous endpoint. Other channels keep their keys.
- `anim_cam("hero",0..48,lens=(35,60),focus=(2,4),fstop=(1.4,2.8),ease="smooth")`
  - Define the camera first. Use any subset of these channels. Give a positive number or a pair of absolute endpoints. A single key takes one number, e.g. `anim_cam("hero",frame=20.5,lens=48)`.
  - Lens is in mm, focus in scene units along the viewing axis, fstop at least 0.1. For focus, enable depth of field with `cam(...,dof_fstop=...)` or an animated `fstop`. With no focus value the target distance is used.
  - Combine with camera motion. Keys hold outside their span. Use `linear`, `smooth`, `cubic_in_out` (default) or `step`. Studio shows zoom. Use path tracing to see blur. See [Relay](examples/09_relay.nb).
- `anim(obj, 0..60, move=(0,0,1), rot=(0,0,180), scale=(1.2,1.2,1.2), ease="cubic_in_out")`
  - `move=` and `rot=` are offsets from the object's **rest** transform or the explicit `from_pos=` and `from_rot=`. Use `to_pos=`, `to_rot=` (Euler degrees) and `to_scale=` for absolute endpoints. `scale=` also sets the end scale. Choose one endpoint per channel.
  - For a continuous turn followed by a stop, use `anim(b,0..24,from_rot=(0,0,30),to_rot=(0,0,390),ease="linear")`. A single key such as `anim(b,frame=24,to_scale=0)` can collapse the part. Define the object before using `anim`. Misspelled channels, missing endpoints and conflicting options are errors.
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
- Use `attach("arm.upper")` for rigid motion, or `skin("arm")` to blend up to four joints. Both preserve imported parts and materials. Declare parents first and use unique bone names. Inspect `RIG` lint warnings for missing targets. Measurements and `expect(...,frame=...)` use the rendered pose, including fractional frames.
- `ik(..., chain=N)` rotates only the last `N` bones up to `tip` (Blender `chain_count`), so `chain=2` keeps `base` upright; default `0` = whole chain (the base tilts too). Set once per tip. `.blend` gets the same IK chain; `.glb` from native DSL (CLI, MCP, WASM) bakes the motion into joint rotations. The GLB holds no solver. Its joint nodes show the pose at the timeline start even with playback paused. CLI and MCP check exported channels, times and authored or baked key values. In CLI JSON look for `artifacts[].readback.animation`. Explicit bpy exports keep Blender’s baking policy.
- A dense GLB IK bake accepts up to 1,048,576 bone samples. Count the inclusive frames times the total bones in rigs with IK. Several tips on one rig count that rig once. To export a shorter cut, put `timeline(start=30, end=90)` after the animation commands.
- The IK solve is Blender's default (Standard) IK solver, so poses match Blender's own IK constraint. `pole=(x,y,z)` turns the chain's rest bend toward the pole (exported as pole target + pole angle). Like Blender, a perfectly straight chain cannot bend toward a target on its own axis: give the rest pose a slight bend.
- Existing `.blend` projects: `load_blend("scene.blend")` or call `nb_blend` (`action: "inspect"`) first!

## Blender vocabulary
Use `solidify`, `material`, `base_color`, `transmission_weight`, `coat_weight`, `emission_color`, `track_to`, `copy_location`, `copy_rotation`, `limit_location`, and `limit_rotation`. For animation use `interpolation="LINEAR"`, `"CONSTANT"` or `"BEZIER"` (auto smooth handles). Previous names and `ease=` remain accepted. The native subdivision modifier uses Loop subdivision, not Catmull–Clark.
