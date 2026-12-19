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

## Second pass

The surface VM handles the eight shader terminals plus weighted Mix/Add,
the Principled sockets exercised by the fixtures, 3D fBM, Euclidean 3D
Voronoi F1/F2, 3D White Noise, Gradient, Magic, Checker, Wave, Brick,
active UV and object box images, RGB ramps, math, mapping, RGB/XYZ
split/combine, normal and bump, Fresnel, Layer Weight and geometry inputs.
Also accepts value groups, static Blackbody, Invert, RGB curves via a
257-sample LUT, and HSV adjustment for the official Monster material graphs.

Budget is 64 registers, eight shader leaves and eight scattering lobes.
One POINT/CORNER attribute per material, active UV layer, nearest or
bilinear interpolation, 16 megapixels per image, RGBA32F atlas under 1 GiB.
No displacement. Tangents are reconstructed per triangle. Bump uses
finite differences. The film approximation integrates dielectric
reflectance over 21 wavelengths. The measured SSS case is the legacy
isotropic random walk with a refractive entry. These limits matter for
merges. A transport change must be checked in both shader libraries.

With node graphs, camera offsets use a randomly shifted progressive
lattice. Small analytic light sets are summed with up to four shadow
queries. The first two camera coverage layers and the first opaque
subsurface interface may split into separate continuations. The guided
isotropic walk uses a 50 percent Dwivedi mixture. Equal camera spp
therefore does not imply equal cost per sample.
