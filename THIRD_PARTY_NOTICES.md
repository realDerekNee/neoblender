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

Lighting by role and by effect (DSL `light_rig(...)`, and `light_area` / `light_spot` / `light_point` / `light_sun`
with `highlight=`, `direct=` or `shadow=` + `caster=`; `crates/neoblender-kernel/src/light_rig.rs`) follows the
design of the "Light Rig" and "Place Light" tools of angelo: role lights placed around the subject as the camera
sees it, at azimuths and elevations from the camera's side, at three subject radii, with power in photographic stops
from a target irradiance and size from angular softness, including the role table values (key, fill, rim, back,
top); and single lights placed so their highlight, direct light or shadow lands on a chosen point. Only the design
was borrowed, from angelo's public design description; no angelo source code was read or copied. NeoBlender's
implementation is its own, written on NeoBlender's scene, BVH and kinematics types.

angelo (<https://github.com/call-me-sensei-app/angelo>) is Copyright Hyperbond Studio Pte. Ltd. (Call Me Sensei)
and, as a whole, licensed under the GNU General Public License, version 3 or later.
