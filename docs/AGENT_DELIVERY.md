# Editing a scene and verifying the result

## Keep a stack together

```python
units("m")
plate = box(0.16,0.09,0.008) | cut(cyl(0.004,0.02,segs=32), at=[(-0.065,-0.03,0),(-0.065,0.03,0),(0.065,-0.03,0),(0.065,0.03,0)]) | ground()
knob = cyl(0.018,0.016,segs=48) | on(plate)
expect("touch", knob, plate)
expect("watertight", plate)
```

Save this as `plate.nb` and run `neoblender eval plate.nb --require-expect --out plate.glb --json`.
To keep editing, send the same code to MCP `nb_eval` with `reset: true`. Try these subsequent
calls in order, each with `require_expect: true` and no reset.

| Code | What to check |
| --- | --- |
| `plate = plate \| scale(1,1,2)` | The knob bottom moves from 8 mm to 16 mm. |
| `knob = knob \| move(0,0,0.002)` | A 2 mm gap violates the contact check. The edit rolls back and leaves existing outputs alone. |
| `plate = plate \| move(0.02,0,0)` | Both parts move 20 mm in X. The knob is still touching the plate. |

Use `nb_observe` with `{"mode":"part","part":"knob"}` to see the support and axes.
`on` and `stack` follow changes to the top center of a named support's world bounds.
This preserves gaps, explicit displacements and translation key offsets through nested stacks.
Setting `center=false` tracks Z only. Setting `follow=false` places once. Cycles reject the edit.
Grounding a part detaches it. Deleting a support releases direct children.

Links live in the DSL session and its snapshots. They apply to unparented, unrigged parts.
Re-evaluate the source to reconstruct links. Exported meshes contain the resolved transforms.
For motion during animation playback, use parenting or animation tracks. Sloped surfaces,
overhangs and holes can make a bounding-box placement miss the intended contact. Check it with
`expect("touch", ...)` or a specific clearance check.

### Check the space between parts

`lint.report.contacts` uses the surface gap at the selected frame (default timeline start).
Gaps up to 2.5 mm count as contact. A larger gap up to 25 mm appears as `NEAR_GAP`.
A loose ring around an axle can have overlapping bounds and no contact. All JSON
fields ending in `_m` use meters regardless of the modeling units.

A part buried inside an outward-facing solid can have no crossing faces. An
`INSIDE[inner -> outer]` warning indicates that the sampled face centers lie inside
and the two surfaces are separated beyond contact tolerance. Check the design
before moving an intentionally enclosed part. The reported clearance uses scene
units. Lint samples up to eight centers for enclosure. It can miss isolated pieces
of a disconnected mesh. Penetration checks also sample features, and `depth_m`
is an axis-aligned box overlap estimate. For a particular fit use
`neoblender measure scene.nb --between inner outer --json` to obtain closest
points, surface distance and the pair relation. Declare a corresponding
`expect(...)` to guard delivery.

## Guard outputs

| Interface | Require successful checks |
| --- | --- |
| Native or Node CLI | `eval --require-expect` |
| MCP | `nb_eval` with `require_expect: true` |
| HTTP | `POST /eval` with `"require_expect": true` |
| JavaScript | `scene.eval(code, {reset: false, requireExpect: true})` or `evaluate(code, {requireExpect: true})` |

By default, failed checks are diagnostic. With the guard, missing or failing expectations
reject the script before export or rendering. Native CLI JSON reports `error.code = "EXPECT"`.
MCP, HTTP and JavaScript sessions restore the previous state even when the call requested a reset.
HTTP and JavaScript replace the scene by default. Send `"reset": false` to HTTP
for an incremental edit. MCP defaults to incremental edits. HTTP accepts a JSON
object with an explicit string `code` and a Content-Length up to 16 MiB. A
malformed body or a failed guard returns HTTP 400, and an oversized body
returns 413. An explicit empty script with reset enabled clears the scene.
Use `GET /observe` to check the current scene. `POST /render` accepts a
boolean `denoise` for path tracing.
Checks default to the timeline start. The guard covers only declared
expectations. Lint, later I/O errors and post-export read-back are separate. Check the exit
status, artifact list and `artifacts[].readback.clean` in native CLI JSON.

### Choose distinct paths

Keep the scene file and each output at different paths. The native and
Node CLIs check these paths before writing the first artifact. Existing
Unix files are compared by device and inode, including hard links. New
paths are resolved relative to the closest existing directory. On macOS
and Windows, avoid names that differ only in letter case.

Use a file name for each output. A directory in a file slot (even the
last PNG in a batch) or a file required as another output's parent is a
conflict. For example, `--out product.glb --render product.glb/shot.png`
cannot produce both files. Sibling outputs can share a new folder.

The native CLI also checks the OBJ material library, region backup,
explicit JSON scene and native bpy paths, and the files in a relight
batch. A collision returns `error.code = "OUTPUT_CONFLICT"` in both
CLIs with `--json`. Each run can still update a previous result in place. For a
region edit, `--pathtrace` can still name the base image.

These checks apply to the named inputs and effective outputs of the
command. They do not inspect writes inside third-party scripts, protect
every texture dependency, lock paths against concurrent changes or roll
back earlier files if a later write fails.

### Deliver a specific pose

In this [hinge example](../crates/neoblender-cli/tests/fixtures/hinge.nb) a pin
swings into a stop at frame 10. The first check always tests clearance at frame
0. The other two checks test contact and camera framing at the requested frame.

```sh
neoblender eval crates/neoblender-cli/tests/fixtures/hinge.nb --frame 10 \
  --require-expect --lint --out closed.stl --render closed.png --view cam --json
```

Frame 10 passes all three checks. Using `--frame 0` rejects the command before
either file changes. Pass a finite number, including fractional frames, as
`frame` to MCP `nb_eval`, HTTP `POST /eval`, JavaScript `evaluate` or
`Scene.eval`. Pass it again on separate lint and rendering calls. It applies
to that request only. The returned bounds, spatial lint, still preview and
unqualified checks use that pose. An explicit `expect(..., frame=...)` always
wins. Temporal lint still samples the timeline.

At a selected frame, object size, position, `measure --bounds`, spatial
checks and automatic framing use the extrema of the posed vertices.
This matters for a round part under rotation or a child of a scaled parent.
A rotating cylinder no longer grows to fill the corners of its local box.
Rigid animation can reuse projected bounds for translated copies. Repeated
orientations of large meshes use a vertex index scoped to the scene or
frame sampler. Deformed parts always use their skinned vertices.

For native CLI and MCP deliveries, `--frame` or `frame` also poses static
OBJ, binary STL and 3MF geometry, including skinning. The live viewer receives
the matching geometry and camera metadata. GLB and USDA retain animation.
Filmstrips and video use the timeline. Omitting the frame preserves the
default behavior of each exporter.

### Inspect a static delivery

In CLI JSON, look for `artifacts[].readback` after writing OBJ, STL or 3MF.
MCP reports differences as `READBACK` lines. The OBJ check reads each
object's serialized positions, verifies the matching UV and normal
references, then compares referenced bounds, face count and material
factors. It does not compare UV values or shading against the original.
Binary STL joins all objects. Its check counts the actual records and
measures stored corners before welding, including very small features.

The native 3MF check reopens the written archive and verifies the ZIP
headers, member sizes, CRCs and relationship files. It compares units,
base colors, vertex coordinates, triangle indices and winding, resource
bindings and every build transform. Counts include all placements of
shared meshes. The first discrepancy produces a finding. This check
understands the exact package layout emitted here. General third-party
3MF import and slicer compatibility testing are outside its scope.
Use the print profile separately to inspect wall thickness and topology.

For a selected static pose, `readback.frame` gives the actual frame,
including fractional values. With no frame request, 3MF checks the rest
build and reports `null`. OBJ and STL compare with the timeline start,
which can flag differences from a rest export. GLB checks the animation
and its starting pose.

OBJ and 3MF format coordinates with six decimal places and buffer rows
in 128 KiB batches. Large 3MF packages use ordered 256 KiB compression
blocks in batches of up to 2 MiB. The final archive and compressor
buffers still occupy memory. Verification streams the XML and keeps
resource references for each build item. Binary STL uses up to 8,192
buffered triangle records and a reusable array of transformed positions.
USDA and Blender artifacts have no automatic read-back.

### Load large assets

Use `part = load("model.glb")` in a native scene. OBJ, glTF and GLB assets with up to 64
parts retain part order. Larger assets group parts by material, including a group for
parts without a material if needed. Materials follow their first occurrence, and
triangles keep their original order within a group. Inspect the warnings for the part
and group counts. A group can contain several disconnected pieces.

Repeated glTF instances reuse decoded coordinates, UVs and indices within one load.
Each of the three caches holds at most 8 MiB of element data and tracks up to 4096
accessors. Node transforms, morph weights and skinning apply to separate instances.
The caches expire at the end of the import, so reloading an edited file reads new data.

### Preserve procedural materials

Native GLB writers (CLI, MCP and WASM) store the six DSL texture recipes, bump
strength and original unit scale in versioned material `extras.neoblender`.
On native `load()`, the importer restores these coordinates after changing
axes, units and pivot. A later export can also include a mesh-local matrix.
Mapped instances keep separate parts even above 64 objects so every instance
samples its own coordinates. This can increase draw calls on large assemblies.
Ordinary meshes still group by material. Rust callers constructing `TriMesh`
literals can use `..Default::default()` for an empty `texture_spaces` field.
Old JSON without the field remains valid.

Other viewers see the PBR factors. Editing software may strip extras.
`anisotropy=0..1` uses `KHR_materials_anisotropy`. Native import reads its
strength and warns about a texture or nonzero rotation. A malformed or unknown
recipe also gives a warning and leaves the standard material usable.
Native GLB read-back compares recipe parameters and anisotropy strength.
This does not reproduce arbitrary bpy node graphs.

### Bake textures for other viewers

```sh
neoblender eval scene.nb --out model.glb --bake-materials 512 --json
```

The optional size is the width and height in pixels (64–2048). Use
`bake_materials` on MCP `nb_eval` with a GLB output, or `bakeMaterials`
on JS `evaluate` or `Scene.glb`. No external images are required.
The writer creates one atlas per procedural mesh, then reuses the required
base color (sRGB), roughness (green) and normal (linear) maps across
instances of a mesh and material. The blue channel of metallic-roughness
is white so the metal factor remains editable. Unused maps are omitted.
Programmatic materials are approximated by these textures on the export copy.
Fine grain, highlights and filtered bump can differ. Native read-back checks
the prepared file against the baked scene, not visual identity. Inspect
a close-up in the destination viewer before delivery.

The UV generator projects connected patches along the dominant face axis.
It retains corner normals, weights, winding, hierarchy and animation. Existing
image maps on the same material, unlit/captured graphs mixed with a procedure,
detected overlapping folds and excessive overdraw return an error. Split
the surface or export the compact recipe. Image limits (including registered
images) are 256 maps and 128 MiB decoded. Each RGBA map uses four bytes per
pixel. A bake accepts up to 1,048,576 faces across unique procedural meshes
and 2,097,152 positions per mesh. For a lower memory budget start at 256.

### Check packed textures

A GLB shares one image between base color and opacity, and another between roughness
and metallic. For separate maps, native read-back compares the decoded packed
pixels to the expected texels once per material pair. It also reports incompatible
UVs or samplers, missing texture slots, and lost blending or alpha tests. A matching
file can still look different between texel centers after resampling. See
[image conventions](PBR_PARITY.md) for the limits.

## Deliver motion and editable geometry

### Check a posed part

Use `attach("arm.pivot")` for a rigid part and `skin("arm")` to blend up to four joints.
Both retain the separate materials of an imported asset. Declare parent bones before their
children to inherit each parent's tail as the child's head. With an explicit head, a parent
may appear later in the same rig block. Redefining the rig refreshes automatic weights.
Duplicate names, parent cycles, missing parents and inverted location or rotation limits
reject the edit. The lint report flags missing attachment and animation targets as `RIG`.

```text
units("m")
timeline(fps=24,frames=10)
rig("arm") {
  bone("pivot",head=(0,0,0),tail=(0,0,1))
}
pin = box(.2,.2,.2) | move(0,0,1) | skin("arm") | mat("gold")
stop = box(.2,.2,.2) | move(1.2,0,0) | mat("steel")
pose("arm","pivot",0..10,from=(0,0,0),to=(0,90,0),ease="linear")
cam("c",pos=(1,-3,0),target=(1,0,0),lens=120)
expect("apart",pin,stop,frame=0)
expect("touch",pin,stop,frame=10)
expect("in_frame",pin,frame=10)
```

At frame 10, `measure hinge.nb --frame 10 --between pin stop --ray 1,-3,0 0,1,0` reports
contact and the first ray hit on the pin at 2.9 m. Bounds, rays, closest points, solid
checks and framing use the same deformed vertices as the renderer. Fractional frames
are supported. The projection follows camera roll.

### Keep animation in GLB

Native DSL, MCP and WASM bake IK into glTF joint rotations on a copy for export. Static scenes
can be borrowed directly. The live session retains the original targets. Explicit bpy exports
keep Blender's action and baking conventions. Native CLI and MCP inspect animation accessors
in the written GLB. They compare targets, paths, start and end times, and the values at authored
or baked sample times, accepting equivalent quaternion signs. Extra interpolation samples are
allowed. The CLI's `readback.animation` lists channel counts, checked keys and end time.
Joint node rotations match the first sample at the clip start. A viewer that leaves playback
paused shows the initial pose of rigid attachments and skinned meshes. Rest matrices remain
unchanged for binding. The exporter also converts joint rotations into the local axes of a
rotated armature and samples linear motion where a joint reaches a rotation limit.

A dense IK export supports up to 1,048,576 bone samples across all driven rigs. Each bone is
counted once per frame even when several IK targets affect one rig. Shorten a clip with
`timeline(start=30,end=90)` after the animation commands. A rejected export leaves any
existing GLB intact. In Rust, use `neoblender_kernel::try_scene_for_glb` for diagnostics.

The Blender bridge uses this same sample cap across the rigs it bakes, including FK.
It streams each rig's world-space matrices to the worker file one frame at a time.
This bounds the writer's pose memory. The Blender worker still reads the full JSON file.

Straight, axis-aligned solids with isolated through-cuts can reuse the exact rim vertices.
Both native bpy and DSL use this path. Blind cuts, side exits, ambiguous profiles and failed
topology checks use the general 3D Boolean path. There is no polygon reduction tolerance.

With Blender 5.x available, add `--blend plate.blend`. Eligible DSL `cut`, `union` and
`intersect` steps are recorded on closed, single-material solids. The bridge creates a hidden,
parented cutter per modifier. For the example above, select the first cutter from the plate's
modifier in the Outliner and scale its local X and Y by 1.25. The hole diameter becomes 10 mm.

- Each recorded stack allows up to 64 modifiers and 16,384 stored operand triangles.
  The bridge requires an unshared, visible mesh with up to 32,768 output faces.
- Image textures, skinning, unsupported topology edits such as later bevels, or
  `editable=false` can leave a baked mesh. A later eligible Boolean can start a new stack.
- Before saving, the bridge checks manifold topology, Euler characteristic, area, volume and
  sampled surfaces in both directions. If replay fails, the native mesh is retained.
  See the artifact's `details.editable_booleans` and `details.boolean_fallbacks` for accepted stacks
  and rejected attempts. Operations never recorded have no attempt entry.
- Keep the source for procedural edits beyond these modifiers. Hidden tools are excluded
  from the inspector's visible object list and GLB proxy.

## Reproduce the comparison

```sh
cargo build --release --locked -p neoblender-cli --bin neoblender
python3 bench/agent_delivery.py --runs 15 --out /tmp/nb-delivery
```

Add `--baseline /absolute/path/to/previous/neoblender` for an alternating binary comparison.
Each case discards one warm-up, disables the daemon, and times the complete CLI process including
file I/O and read-back. The checked case adds materials, camera, four checks, lint and a 640 × 360
studio preview. Compare the medians and inspect the raw values in `delivery.json`. The expected
four-hole fixture has 732 triangles including the knob, with 32 segments per hole.

Add `--blender /absolute/path/to/blender` to export, reopen, resize one hole, save again, verify
the resulting volume and diameters, re-import the GLB and proxy and sample the robot arm in
a fresh Blender process. Add `--wasm` after [building the npm package](../npm/README.md) to
include its GLB. The playback check measures the end effector across 61 frames and checks the
three target waypoints from [the arm example](../examples/03_robot_arm_ik.nb). For an independent
fallback test, run the following command.

```sh
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python neoblender_bridge/test_editable_booleans.py
```
