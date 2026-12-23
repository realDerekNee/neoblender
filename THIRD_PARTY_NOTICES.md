# Third-party notices

## rust-blender-mcp

The export checks and measurements (`neoblender check` / `neoblender measure`, MCP `nb_observe` modes `check`
and `measure`; `crates/neoblender-kernel/src/check.rs` and `crates/neoblender-kernel/src/measure.rs`) follow the
design of the `check` and `measure` tools of rust-blender-mcp: the general / game / print profiles and the list
of checks and measurements. NeoBlender's implementation is its own, written on NeoBlender's mesh and BVH types; no
source code was copied.

rust-blender-mcp is Copyright EL4CTEO and licensed under the Apache License, Version 2.0
(<http://www.apache.org/licenses/LICENSE-2.0>).

## angelo

The reference comparison (`neoblender compare`, MCP `nb_observe` mode `compare`;
`crates/neoblender-render/src/outline.rs` and `crates/neoblender-cli/src/compare.rs`) follows the design of the
outline comparison in angelo (its `angelo_view` compare and goal-mode reference check): the subject of the reference
taken from its transparency or a plain background, both outlines normalised alike (thin gaps closed, specks dropped,
holes filled unless the reference is a cut-out), overlap and edge distances measured both ways, and up to six farthest
gaps, each with the 3D surface point it shows and the move in the view plane that closes it. Only the design was
borrowed, from angelo's public design documents (`doc/angelo/agent_execution.rst`, `doc/angelo/goal_mode.rst`);
NeoBlender's implementation is its own, and no angelo source code or text was copied.

Declared expectations (`expect(...)` in the DSL; `neoblender eval` / `neoblender check` EXPECT lines and the
`expect` JSON field, MCP `nb_eval` and `nb_observe` mode `expect`; `crates/neoblender-ir/src/expect.rs`,
`crates/neoblender-kernel/src/expect.rs` and `record_expect` in `crates/neoblender-dsl/src/eval.rs`) follow the
design of angelo's declared expected checks (`angelo_scene_verify`): the agent states typed checks next to its edit,
the host verifies them, a failed check reports what it observed instead of a bare false, and only checks that were
stated certify intent. Only the design was borrowed, from angelo's public design documents; no angelo source code
was copied or translated. NeoBlender's check kinds and measurements are its own, built on its existing
`measure`, `check` and lint code.

Lighting by role and by effect (DSL `light_rig(...)`, and `light_area` / `light_spot` / `light_point` / `light_sun`
with `highlight=`, `direct=` or `shadow=` + `caster=`; `crates/neoblender-kernel/src/light_rig.rs`) follows the
design of the "Light Rig" and "Place Light" tools of angelo: role lights placed around the subject as the camera
sees it, at azimuths and elevations from the camera's side, at three subject radii, with power in photographic stops
from a target irradiance and size from angular softness, including the role table values (key, fill, rim, back,
top); and single lights placed so their highlight, direct light or shadow lands on a chosen point. Only the design
was borrowed, from angelo's public design description; no angelo source code was read or copied. NeoBlender's
implementation is its own, written on NeoBlender's scene, BVH and kinematics types.

The doc-drift tests (`crates/neoblender-cli/tests/doc_drift.rs`, with `bench/schema_tokens.py`) follow the idea of
angelo's prompt audit and its coverage-document tests: check what the agent-facing text tells a model against what
the code accepts (DSL names, listed values, MCP arguments and enum values, the stated schema token figure), so a change
on either side fails a test. Only the idea was borrowed, from angelo's public design documents
(`doc/angelo/prompt_audit.rst`, `doc/angelo/native_coverage.rst`); no angelo source code or text was copied.

The export read-back (`neoblender eval --out` / MCP `nb_eval` `out` with `.glb`, `.obj` or `.stl`;
`crates/neoblender-cli/src/readback.rs`) follows the design of angelo's engine preflight re-import comparison:
describe the objects before export, import the written file, describe what arrived the same way and compare (objects
missing or extra, arriving as another kind, world bounds within 1 % of the largest side and 1 mm, a uniform factor
reported as units and swapped axes as up-axis, materials, texture references), with an unreadable file reported as a
finding rather than a failed export. Device budgets (`neoblender check --device`, MCP `nb_observe` `device`;
`crates/neoblender-cli/src/device.rs`, `profiles/devices/`) follow the design of angelo's device budget: a `.glb`
measured against a device profile kept as data (triangles, vertices, draw calls, GPU texture memory per image in its
role's GPU format with the full mip chain, bones, influences, morph targets, file size), one row per set budget, a
later profile replacing one with the same id, and no verdict without a budget. Only the design was borrowed; no
angelo source code was looked at or copied. NeoBlender's implementation, formats and the shipped budgets are its own.

The safe download step (`neoblender fetch`; `crates/neoblender-cli/src/fetch/`) follows the design of angelo's file
download tool, which only saves a file and never opens, runs or imports it: https only with no user name or password,
the host resolved once and every answer required to be a public address (loopback, private, link-local, shared,
multicast, reserved and unique-local ranges refused, including IPv4 carried in IPv6), the connection pinned to the
checked address, redirects re-checked the same way and limited in number and port, a size cap and time limits, the
file type sniffed from the bytes and checked against the kind the caller asked for (executables, scripts and HTML
pages always refused), and the file written under a hidden temporary name, then placed under a cleaned name that
never overwrites, with nothing left behind on failure. Only the design was borrowed; no angelo source code was read
or copied. NeoBlender's implementation is its own and drives the system `curl` for the transfer.

Region renders (`neoblender eval --pathtrace out.png --region x,y,w,h` and `--revert`, MCP `nb_render` `region`;
`crates/neoblender-render/src/region.rs` and the pixel windows of the CPU, Metal and NVIDIA tracers in
`pathtracer.rs`, `metal_pt.rs` / `metal_pt.metal`, `cuda_pt.rs` and `cuda/`) follow the design of angelo's "Render a
region over the last render": only the region is rendered again, every pass changes only inside it while the image
outside stays bit-identical, the last render stays as it was when the region render fails or is cancelled, and the
region's previous pixels are kept so it can be reverted. Only the idea was borrowed; no angelo source code was looked
at or copied. NeoBlender's implementation is its own: camera rays and per-pixel samples addressed by frame
coordinates, a margin covering the denoiser's receptive field and adaptive sampling's neighbour rule, the full frame's
denoiser input scale taken from a record of the last render, and writes through temporary files.

The sun for a place and time, the physical sky and the haze (DSL `light_sun(lat=, lon=, date=, time=, utc=, north=)`,
`env("sky", turbidity=, ground=, sun=)` and `env(..., visibility=, ground_fog=, fog_height=)`;
`crates/neoblender-ir/src/sky.rs`, `crates/neoblender-render/src/haze.rs`, the `env("sky")` bake in
`crates/neoblender-render/src/envmap.rs` and `settle_sun_and_sky` in `crates/neoblender-dsl/src/eval.rs`) follow the
design of angelo's "Sky and Sun": the sun where it really is for a place, a date and a time, a physical
multiple-scattering sky that matches it, and haze or fog over the ground, lighting every engine alike. Only the idea
was borrowed; no angelo source code was looked at or copied. NeoBlender's implementation is its own, built from
published work: NOAA's solar position equations (after Meeus, *Astronomical Algorithms*), Preetham et al.'s turbidity
with the Angstrom aerosol relation, Bruneton's transmittance parameterisation, Hillaire's (EGSR 2020) isotropic
multiple-scattering approximation, Wyman, Sloan and Shirley's analytic fit of the CIE 1931 colour matching functions,
and Koschmieder's visibility law.

The lens and film look (`look(...)` in the DSL; `crates/neoblender-render/src/look.rs`) follows the idea of angelo's
Camera Look: lens and film stages chained in physical order, lens first (chromatic aberration, vignetting), then film
(halation, grain), working the same with every renderer. Only the idea was borrowed, from angelo's public design
document (`doc/angelo/camera_look.rst`); the stages, their maths and the presets are NeoBlender's own, and no angelo
source code or text was copied.

angelo (<https://github.com/call-me-sensei-app/angelo>) is Copyright Hyperbond Studio Pte. Ltd. (Call Me Sensei)
and, as a whole, licensed under the GNU General Public License, version 3 or later.

## Rattle ordinary-scene checker

Copyright 2026 Anthropic PBC, Apache License 2.0 (https://github.com/anthropics/rattle).
Lint's `Z_FIGHT` (flush, same-facing faces of two objects with different materials) and `CAMERA_INSIDE` (the camera
inside a closed solid) in `crates/neoblender-kernel/src/lint.rs` follow the design of the conditions Rattle's verified
ray tracer requires of an "ordinary" scene (`rattle/examples/ray_tracer/equation/specs/Ordinary.antt` and the checker
in `rattle/examples/ray_tracer/ordinary/src/lib.rt`): shapes that share an exposed face must have one material, and
the camera must be outside every shape. Only the design was borrowed; NeoBlender's implementation is its own, built on
its existing BVH, winding-number and contact-graph code, and no Rattle source code was copied or translated.
## Rattle ray tracer

Copyright 2026 Anthropic PBC. This product includes software developed at Anthropic PBC.
Licensed under the [Apache License, Version 2.0](docs/licenses/rattle/LICENSE).
[Original NOTICE](docs/licenses/rattle/NOTICE).
The optional parallel BVH builder in `crates/neoblender-render/src/bvh.rs` adapts
the split, bounded recursion and fork/join planning strategy in
[fast/src/plan.rt](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/examples/ray_tracer/fast/src/plan.rt)
to Rust, Rayon, full-precision triangles and NeoBlender's binned SAH. The traversal
retains NeoBlender's BVH4 layout. Rattle proofs do not apply to the modified code.

The optional Rust BVH4 traversal in `crates/neoblender-render/src/bvh4.rs`
specializes the two-entry distance ordering from
[fast/src/lone.rt](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/examples/ray_tracer/fast/src/lone.rt)
to sibling nodes, preserving stable ties. Its four-lane Apple Silicon box test
uses AArch64 NEON intrinsics. The same Apache license and NOTICE above apply.
