# Blender material nodes on prepared Metal stills

Based on production-scenes eaef949. Use bench/production/capture.py on the
evaluated Blender scene and the production example. The default exporter
attempts native translation first. NB_MATERIAL_NODES=0 at capture time
selects the old translator. Regenerate snapshots after changing exporter
versions. See audit.json for fixed, nodes and fallback decisions. An
unsupported graph can still use the older approximate closure or chart
exporter. Such a result is not evidence for native support.

The public Scene material, CPU/CUDA, animation, ordinary Metal material
layout and buffer bindings are unchanged. The production reader calls
PreparedMetalStill::with_material_nodes. Version 1 stores a DAG as named
ops with references to earlier values and weighted shader leaves. Rust
checks row counts and bounds before upload. Image/attribute sidecars are
little-endian RGBA32F. The graph pipeline uses the object transform
buffer tail, MatG flags 4096/8192 and pscale as a row offset. The shader
library is selected once per prepared scene and cached separately. No
shader source is accepted from a file. Scenes without graphs use the
normal pipeline. All graph scenes use the textured full-frame path.

Supported cases and approximations must be checked against raw linear
Cycles references. Initial implementation is experimental. Do not treat
export success as a parity claim. See bench/material_nodes for fixtures.
