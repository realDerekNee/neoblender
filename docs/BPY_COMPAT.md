# bpy compatibility

`neoblender bpy script.py` uses the Python standard library and a strict bpy capture adapter, then builds the same Rust scene IR as the DSL. It is not a Blender Python replacement or a sandbox. Only run trusted scripts. Python 3 is required for capture; Blender is optional for native-only use and required for fallback or native `.blend` export.

```sh
cargo build --release -p neoblender-cli --bin neoblender
./target/release/neoblender bpy examples/05_bpy_compat.py --native-only --ir scene.json --out scene.glb
./target/release/neoblender render scene.json --pathtrace preview.png -W 640 -H 480 -s 12
```

- Native core: mesh primitives (cube, cylinder, cone, UV sphere, torus, plane), `from_pydata` planar meshes, simple BMesh vertex/face construction, object transforms, uniform polygon shading, Principled inputs, common array/bevel/solidify/decimate/closed-mesh boolean modifiers, location/rotation/scale keyframes (including constant unkeyed components and the single-object Blender action-slot channel bag accessor), perspective cameras, analytic lights, uniform world and basic render settings.
- Native geometry modifiers are NeoBlender's algorithms, not Blender's exact topology; smooth/flat and material conventions are mapped, and automatic Bezier handles are approximated. Use `--blender-only` to require real Blender semantics.
- The adapter captures terminal exports and render requests, then performs them after the complete script is accepted. It rejects scene-changing operations after a deferred export. Arbitrary file I/O, advanced mesh editing, custom node graphs, complex parenting, skeletal animation, unsupported modifiers and non-mapped render settings route the whole script to the persistent Blender bridge. `--native-only` reports the reason without fallback. No partial native scene is published. `--ir` requires native compatibility. `--check-native` parses and evaluates a native scene without performing any deferred exports.
- `--out .glb` or `.blend`, `--blend`, `--pathtrace`, and `--mp4` work through the native CLI; the latter two use Cycles when the script falls back. `--blender-only` is also useful for same-machine comparison.

Unsupported operations are deliberately not silently emulated. The historical corpus contains substantial uses of BMesh editing, Blender action slots, parenting and arbitrary nodes; native *script* coverage is lower than the coverage of common bpy call names.

For isolated local Blender sessions, set `NEOBLENDER_BLENDER_SOCKET=/tmp/neoblender-example.sock`. Unix-domain socket paths have a small platform-specific maximum length; the bridge rejects overlong paths before launching a daemon and reaps a newly launched daemon if startup fails.
