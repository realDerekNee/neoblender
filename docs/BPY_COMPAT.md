# bpy compatibility

`neoblender bpy script.py` uses the Python standard library and a strict bpy capture adapter, then builds the same Rust scene IR as the DSL. It is not a Blender Python replacement or a sandbox. Only run trusted scripts. Python 3 is required for capture; Blender is optional for native-only use and required for fallback or native `.blend` export.

```sh
cargo build --release -p neoblender-cli --bin neoblender
./target/release/neoblender bpy examples/05_bpy_compat.py --native-only --ir scene.json --out scene.glb
./target/release/neoblender render scene.json --pathtrace preview.png -W 640 -H 480 -s 12
```

- Native core: mesh primitives (cube, cylinder, cone, UV sphere, torus, plane), `from_pydata` polygon meshes (including non-planar quads with deterministic tessellation), BMesh vertex/edge/face construction and mesh round trips, object transforms, Principled inputs, common array/bevel/solidify/decimate/closed-mesh boolean modifiers, perspective cameras, analytic lights, uniform world and basic render settings.
- Native modeling subset: affine `mathutils.Matrix`, XYZ `Euler`, static `Quaternion`, vector tracking and rotation differences, BMesh cube/cone construction, rotate/scale/translate through matrices, isolated full-face-region extrusion, full edge-profile spin, merge-by-distance, short-edge quad triangulation, normals and sharp-edge shading. A limited full-box, all-edge bevel is deferred to the Rust modifier; arbitrary edits against its newly created topology are not supported.
- Native scene subset: compatible single-material static joins, evaluated dependency-graph matrix snapshots, static evaluated modifier snapshots, active-object context override, static linked mesh-to-mesh parenting with parent-inverse TRS (shear and animated parenting fall back), location/Euler rotation/scale keyframes, action-slot channel bag access, frame evaluation at exact keys or through linear/constant interpolation (not arbitrary Blender Bezier handles), and path assembly using only `os.getcwd` and `os.path.join`.
- Camera animation: dense integer-frame camera location and XYZ Euler or quaternion keys are sampled to camera position/target tracks when a constant world up represents the pose; arbitrary animated roll, pole singularities, ambiguous interpolation and animated parent/scale fall back. The restricted full-influence world-space `TRACK_TO` camera/light constraint with static unparented target is baked to orientation (non-rendering target empties are retained as editable empty nodes). Explicit `export_cameras=True` keeps camera animation and source landscape projection/clip metadata in GLB. Parented cameras in the validated uniform-scale TRACK_TO chain are baked at integer frames, with roll-preserving world pose. glTF `export_lights=True` is accepted for area-only lanes (Blender’s glTF does not export area lights); arbitrary punctual-light export still falls back. Native clipping is not the same as Blender.
- Native shading: polygon normals and vertex lists, smooth/flat assignment, mixed per-face smooth fans with sharp edges and angle-weighted normals; mixed smoothing combined with topology-changing modifiers is not accepted. Whole-mesh uniform smooth/flat assignment may be lowered directly to native geometry, including after an applied modifier.
- R13 additional native patterns: `bpy.context.preferences.edit.keyframe_new_interpolation_type`, action registry removal with user accounting, empties, cursor placement and `origin_set(type="ORIGIN_CURSOR")` for static single-user meshes, angle-based smoothing, linear FCurve extrapolation only with keys covering the timeline, and closed-operand `MANIFOLD` Boolean through the validated watertight native kernel. One capped 3D POLY curve with circular bevel, minimum twist, cardinal horizontal initial tangent, unit weights and zero tilt converts to mesh; other curve types or twist modes fall back.
- Native geometry modifiers are NeoBlender's algorithms, not Blender's exact topology; smooth/flat and material conventions are mapped, and automatic Bezier handles are approximated. Use `--blender-only` to require real Blender semantics.
- The adapter captures terminal exports and render requests, then performs them after the complete script is accepted. It rejects scene-changing operations after a deferred export. Arbitrary file I/O, advanced mesh editing, custom node graphs, complex parenting, skeletal animation, unsupported modifiers and non-mapped render settings route the whole script to the persistent Blender bridge. `--native-only` reports the reason without fallback. No partial native scene is published. `--ir` requires native compatibility. `--check-native` parses and evaluates a native scene without performing any deferred exports.
- `--out .glb` or `.blend`, `--blend`, `--pathtrace`, and `--mp4` work through the native CLI; the latter two use Cycles when the script falls back. `--blender-only` is also useful for same-machine comparison.

Unsupported operations are deliberately not silently emulated. The historical corpus contains substantial uses of armatures, advanced constraints/parenting, arbitrary camera motion, custom node graphs and deprecated Blender operators; native *script* coverage is lower than the coverage of common bpy call names. Run the offline inventory in `bench/bpy_compat_bench.py --inventory-only --out /path/to/results`. Its kernel pass count comes from actual `--check-native` runs, not just Python capture. `bench/bpy_followup_geometry.py` compares newly accepted fixture families against the resident Blender path.

For isolated local Blender sessions, set `NEOBLENDER_BLENDER_SOCKET=/tmp/neoblender-example.sock`. Unix-domain socket paths have a small platform-specific maximum length; the bridge rejects overlong paths before launching a daemon and reaps a newly launched daemon if startup fails.

### Zoom and focus pulls

[The dolly example](../examples/10_bpy_focus_pull.py) moves the camera closer while
shifting focus between two subjects. Try frames 1, 25 and 49.

```sh
neoblender bpy examples/10_bpy_focus_pull.py --native-only --ir pull.json
neoblender render pull.json --frame 25 --pathtrace middle.png -W 640 -H 360 -s 16
```

Key the camera **object** for motion and its **data** for optics. The capture
keeps fractional keys and copies shared data curves to each linked camera.

```python
import bpy
data = bpy.context.scene.camera.data
data.dof.use_dof = True
for frame, mm, distance, fstop in [(1, 35, 2, 2.8), (49, 70, 5, 4)]:
    data.lens = mm
    data.dof.focus_distance = distance
    data.dof.aperture_fstop = fstop
    for path in ("lens", "dof.focus_distance", "dof.aperture_fstop"):
        data.keyframe_insert(data_path=path, frame=frame)
```

Focus distance uses scene units. New cameras start at 50 mm with depth of field
off. Enabling it defaults to a focus distance of 10 and f/2.8. A direct
`data.dof.keyframe_insert(data_path="focus_distance", frame=1)` also works.
Omit `frame` to use the current scene frame. For three or more keys, set
`bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"`
before inserting keys, or edit the data action's channel bag. Linear and
constant segments and two-key auto-clamped Bezier curves are supported.
Object-based focus, animated DOF switches, DOF keys with DOF disabled,
nonconstant extrapolation and unsupported handle shapes require Blender.

The default bpy GLB export omits cameras. To include them, end the script with
`bpy.ops.export_scene.gltf(filepath="pull.glb", export_cameras=True)`.
Viewers supporting `KHR_animation_pointer` can animate the vertical field
of view. Other viewers see the initial projection. Focus and aperture keys
are preserved in `camera.extras.neoblenderOptics` and in the native scene IR.

### Compatibility benchmark

Corpus provenance: `bench/bpy_compat_bench.py` collects `bench/eval/results/*/responses/*/*/bpy/*.md`. Of the 889 files, 687 are bpy answers by four Claude models (Fable 5.2, Opus 5.5, Sonnet 5.5, Haiku 5.5) to the project's own 24 eval tasks (runs `sub_pilot_v1`, `sub_v2`, `sub_v3`; the bpy replies repeat across the last two) and 202 are replay files from `make_replay.py` (reference, near and deliberately broken variants). No script comes from outside the project and there is no held-out set, and native support was developed against this corpus: coverage numbers measure in-distribution agent output, not bpy in general.

R13 offline inventory (889 files, 875 parseable, 363 unique scripts): 322 native kernel passes (88.71%), up from 304 (83.75%). 18 additional scripts received real resident-Blender geometry checks. Remaining largest blocker: armatures/IK (14 distinct scripts). Deprecated/nonexistent operators and invalid scripts remain rejected; do not change the denominator or claim their compatibility.

### R15 explicit armature weights

The native bridge accepts static armature-bound meshes with one ARMATURE modifier
and 1–4 positive deform-bone weights per vertex. Blender-style normalization is
preserved; explicit joints/weights survive polygon triangulation and smooth fan
splits. Authored vertex-index geometry and Blender-indexed cubes/planes are
supported. Unweighted vertices, >4 influences, topology-changing modifier chains,
and other indexed primitives still require Blender. Rigid single-bone fast path
remains unchanged. Python capture skips site initialization (`-I -S`) because the
bridge and supported modules are stdlib-only.

### R16 Blender 5.3 fidelity audit and new native families

Count: **346/363** native kernel passes (R15 335; 342 at the R16 merge, 343 with baked IK exports, 346 with
IK in the capture). The 363 denominator is unchanged. Of the 21 failures at the merge,
15 also fail in real Blender 5.3 (removed operators, the 4.0 `Specular` socket, `Action.fcurves`, invalid
API use) and must keep failing. A full native-vs-Blender GLB audit of every pass (geometry, materials,
corner normals, animation channels) found R15 passes that did not match Blender. They are now fixed or
rejected:

- An EXACT/MANIFOLD Boolean applied to a target without materials gives an empty slot 0, and the
  operand's slots are appended. Native rendering uses slot 0, so a material appended afterwards is unused,
  as in Blender.
- In 5.x, `Material/World.use_nodes` does nothing. `Action.fcurves` no longer exists. The Principled BSDF
  socket list is complete, so names, identifiers and indices match. Non-default unmapped inputs fall back.
- An unsupported call that the script catches in `try/except` still sends the script to Blender.
- The factory startup scene is modelled: the `Collection` collection with Cube/"Material", Camera and
  Light, and the world. After `read_factory_settings(use_empty=True)`, `scene.world` is `None`.
  Collection link/unlink, `batch_remove` and `user_clear` work, and removing an ID cascades as in Blender.
  The default engine is EEVEE, so a render from inside a script needs `CYCLES`.
- `shade_auto_smooth` adds a Smooth by Angle modifier. The default glTF export writes the smooth base mesh.
  Renders and `export_apply=True` split edges by angle. A glTF export without `export_apply` falls back if
  it would have to drop unapplied modifiers.
- IK targets are exported as animated empties. The default glTF export does not bake IK. Kernel and capture
  share Blender's legacy IK solver (`ik.rs`; the capture runs a pure-Python port of it), so baked IK exports
  and IK renders are native, and scripts may read the evaluated pose mid-script (`pose.bones[n].matrix`,
  `evaluated_get(depsgraph)`, `convert_space` POSE→LOCAL) after `frame_set`/an update; a read after changing
  an input without an update falls back. Pose bone keys (quaternions) are native only when Blender's sampled
  export, IK on top of the keyed pose at every frame, equals the native IK-from-rest bake (checked, < 1e-6),
  e.g. manual IK bakes. Static poses, unsampled exports and `.blend` saves of keyed poses fall back.
- Cylinders, cones and UV spheres use Blender's vertex layout: start at +Y, run clockwise, n-gon caps.

New native families:
- Rolled or straight-down animated cameras, such as a camera parented to a spinning empty. The camera up
  is sampled per frame into `Camera.up_keys`. glTF camera export and `.blend` fall back for these cameras.
- Principled `Anisotropic`, with the default tangent and no rotation, renders on the CPU path tracer only.
  It is written to glTF as `KHR_materials_anisotropy`.
- Noise node graphs: TexCoord.Object → Mapping → Noise (3D fBM) → [Map Range] → Roughness, and/or
  → Bump → Normal. These are evaluated with the Cycles node math on the CPU only. In the GLB the
  roughness factor is left at 1.0, which is what Blender's exporter writes.
- Default `Collection` handling, the retained factory scene, `__import__` of the supported modules, and
  iteration over `view_layer.objects`.

Approximations (logged in the R16 notes): a 4-segment box bevel has 1.6 % more area and different
rounded normals. Flat non-planar polygons are shaded per triangle, while Blender uses one polygon normal.
Smooth-shaded CSG seams are welded differently, which changes normals only. Bump uses the existing
filter-width × pixel-footprint finite difference.
