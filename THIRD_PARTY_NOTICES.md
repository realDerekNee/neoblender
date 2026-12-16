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

Declared expectations (`expect(...)` in the DSL; `neoblender eval` / `neoblender check` EXPECT lines and the
`expect` JSON field, MCP `nb_eval` and `nb_observe` mode `expect`; `crates/neoblender-ir/src/expect.rs`,
`crates/neoblender-kernel/src/expect.rs` and `record_expect` in `crates/neoblender-dsl/src/eval.rs`) follow the
design of angelo's declared expected checks (`angelo_scene_verify`): the agent states typed checks next to its edit,
the host verifies them, a failed check reports what it observed instead of a bare false, and only checks that were
stated certify intent. Only the design was borrowed, from angelo's public design documents; no angelo source code
was copied or translated. NeoBlender's check kinds and measurements are its own, built on its existing
`measure`, `check` and lint code.

angelo is Copyright Call Me Sensei / Hyperbond Studio Pte. Ltd. and, as a whole, licensed under the GNU General
Public License, version 3 or later (GPL-3.0-or-later).
