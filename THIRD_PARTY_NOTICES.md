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

Lighting by role and by effect (DSL `light_rig(...)`, and `light_area` / `light_spot` / `light_point` / `light_sun`
with `highlight=`, `direct=` or `shadow=` + `caster=`; `crates/neoblender-kernel/src/light_rig.rs`) follows the
design of the "Light Rig" and "Place Light" tools of angelo: role lights placed around the subject as the camera
sees it, at azimuths and elevations from the camera's side, at three subject radii, with power in photographic stops
from a target irradiance and size from angular softness, including the role table values (key, fill, rim, back,
top); and single lights placed so their highlight, direct light or shadow lands on a chosen point. Only the design
was borrowed, from angelo's public design description; no angelo source code was read or copied. NeoBlender's
implementation is its own, written on NeoBlender's scene, BVH and kinematics types.

angelo is Copyright Call Me Sensei / Hyperbond Studio Pte. Ltd. and is licensed, as a whole, under the GNU General
Public License, version 3 or later (<https://www.gnu.org/licenses/gpl-3.0.html>).
