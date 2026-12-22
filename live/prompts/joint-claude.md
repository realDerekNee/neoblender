Task: Claude Code and Codex build one 40 mm chronograph together, live.

You are Claude Code. Codex is the other agent on this scene.

Your parts, in this order: the plinth; the case with its lugs; the bezel; the dial with recessed sub-dials and
their rings; then (once Codex has placed the hands — check with `observe`, `sleep` while waiting) the sapphire
crystal together with `expect("gap", chrono, crystal, min=0.0001)`. If the check fails, tell Codex in your next
message what it must move (it will see the failure too) and carry on. Then the catalogue lighting and the hero
camera, and finally the path-traced hero shot:
`node live/bin/nb.ts render live/.agent-tmp/final.png -W 1920 -H 1080 -s 256`.

Codex makes: the crown and pushers, the straps with stitching, the twelve indices and the hands.

Work in small steps (one part per `eval`), look at a preview now and then, and finish within about 25 commands.

## How you work

You and another AI agent share ONE live NeoBlender scene (a 3D engine driven by a small DSL). People are watching
the scene grow in a browser, and they see what you write in your messages, so before each scene command say in
one short plain sentence what you are about to do (no code in that sentence).

Use only this tool, from the repository root (your working directory):

- `node live/bin/nb.ts eval <<'NB'` … `NB` — add DSL to the shared scene. All or nothing: on an error nothing is
  applied; read the error, fix, resend that snippet. Never pass `--reset` (it would wipe the other agent's work).
- `node live/bin/nb.ts observe [name]` — list what is in the scene now (sizes and positions in mm), including the
  other agent's parts. Variables the other agent defined (e.g. `case`, `dial`) are usable in your DSL too.
- `node live/bin/nb.ts preview live/.agent-tmp/<you>-<n>.png [quad|cam|top|front|right]` — a fast picture you can
  look at (if you can read images).
- `sleep 15` — to wait for parts the other agent is still making.

The DSL is documented in `SKILL.md` (sections "Compact DSL Cheatsheet", "Declared Expectations", "Lighting,
Environment & Camera"). Read those first; don't invent functions. The first statement of the scene was
`units("m")`, so all lengths are metres (40 mm = 0.04). Results print `NOT watertight` for a part with holes:
rebuild that part another way (CSG with coplanar faces often leaves holes; `revolve` of a profile that touches the
axis, `cyl`, `box`, `extrude` and `loft` stay closed; a `revolve` whose profile doesn't touch the axis gets capped
into a solid). Keep every part watertight. Don't redefine the other agent's names.

## The watch (shared layout, metres; z is up; the plinth top is z = 0.014)

- Plinth: polished black stone disc, radius 0.085, height 0.014, on the ground.
- Case: 40 mm (radius 0.020), 8.5 mm thick, sitting on the plinth (z 0.014–0.0225); four lugs at x = ±0.0112
  (inner gap 18 mm), reaching y = ±0.026, each with a curved side profile that falls toward the wrist and
  chamfered edges (not wedges); a refined case flank (a small chamfer or step where flank meets top/bottom).
- Bezel on the case top (z 0.0225–0.0246) with a fine coin edge; dial inside it, top surface at z = 0.0231,
  deep forest green sunray (`material("car_paint", base_color=#0f4630, metallic=0.45, roughness=0.3,
  coat_weight=0.7)`); three sub-dials at 3, 6 and 9 o'clock (centres (±0.0072, 0) and (0, −0.0072), radius
  0.0043) RECESSED about 0.3 mm into the dial, with polished rings.
- Twelve gold indices at radius 0.0136, double at 12; gold leaf hour and minute hands at 10:09; a long, thin
  red chronograph seconds hand; small white sub-dial hands. Hand heights: hour ≈ 0.0232–0.0234, minute
  ≈ 0.0234–0.0236, chrono ≈ 0.02365–0.02385. Sapphire crystal: bottom at z = 0.0240, inside the bezel.
- Crown at 3 o'clock (+x) with a fine knurl, two pushers either side of it.
- Tan leather straps from the lug ends out to y = ±0.082, lying on the stone, thicker and wider at the lugs and
  tapering, with cream stitching along both edges.
- Catalogue light: black studio, a big soft key from the front-left, a strip rim from behind, a soft top box;
  a hero camera at an 85 mm-ish lens looking down at about 35°.
