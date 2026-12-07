# Touching glass vs opaque substrate: contact parity probe

These four original, 24-triangle scenes are independent of the turntable showcase.
They reproduce lower-interface brightness differences without curvature, texture,
rig, animation, denoising or depth of field. The `*-gap.nb` scenes are diagnostic
controls only (0.1 mm separation applied in both renderers); the `*-contact.nb`
scenes have exactly touching surfaces using the normal DSL `on(plinth)`.
Do not add a gap to production scenes to "fix" convergence.

**Reference rule for the `*-contact.nb` scenes (R13, `docs/PBR_PARITY.md`):** compare
NeoBlender's exact-contact render with Cycles rendering `*-microgap-10um.nb` (the same
scene with the glass raised 10 µm), never with Cycles' own exact-contact render. Cycles
does not define exactly coincident faces: on `physical-contact` its base-polygon mean is
−52% (Metal) and −90% (CPU) of its own 10 µm render, and the two backends differ ~5× —
the glass bottom loses the lit plinth face that every positive gap shows. NeoBlender's
exact-contact render is within +0.39% / 42.9 dB of the 10 µm reference (M4 Pro, after
the round-5 rough-glass rules); measured against Cycles' exact contact it would read
+110%, which is Cycles' artifact, not a NeoBlender error. The tables below that compare
against exact-contact Cycles (R10) are historical.

From repository root, build the release CLI, then render each scene at 480x360,
2048 spp, no denoiser, frame zero. Example:

```sh
cargo build --release -p neoblender-cli --bin neoblender
mkdir -p /tmp/nb-contact
NB_DUMP_AOV=/tmp/nb-contact/physical-contact-native \
  target/release/neoblender eval bench/contact/physical-contact.nb \
  --pathtrace /tmp/nb-contact/physical-contact-native.png \
  --width 480 --height 360 --samples 2048 --frame 0 --device gpu --no-denoise
target/release/neoblender eval bench/contact/physical-contact.nb \
  --blend /tmp/nb-contact/physical-contact.blend
```

For the independent reference, open the resulting blend in Blender, select
Cycles and its native GPU backend (Metal or OptiX/CUDA), set 480x360, frame 0,
2048 samples, no adaptive sampling and no denoising. Preserve the scene's
AgX display settings; save both 32-bit RGB linear OpenEXR and display PNG.
Repeat for all four probes. Do not compare CPU to GPU timings as if they used
the same hardware. For parity, compare display RGB PSNR and the signed mean
scene-linear error over the fixed base polygon (screen coordinates, pixels)
`[(96,188),(214,151),(391,202),(279,264)]`.

Apple M4 Max Metal vs Cycles Metal, R10 651cd02 (480x360, 2048 spp raw):

| scene | full display PSNR | base polygon PSNR | signed linear base bias |
|---|---:|---:|---:|
| alpha-contact | 35.48 dB | 25.56 dB | +26.52% |
| alpha-gap | 46.20 dB | 40.34 dB | -1.01% |
| physical-contact | 34.68 dB | 26.51 dB | +20.85% |
| physical-gap | 41.90 dB | 37.02 dB | -0.16% |

The physical pair has alpha=1; it establishes that alpha-null handling alone
cannot solve touching glass. See `docs/PBR_PARITY.md` for integrator-state
contracts and further negative results.

R10 explicit real-scatter source primitive filtering on Metal:

| scene | full display PSNR | base polygon PSNR | signed linear base bias |
|---|---:|---:|---:|
| alpha-contact | 39.05 dB | 29.45 dB | +6.22% |
| alpha-gap | 46.20 dB | 40.34 dB | -1.01% |
| physical-contact | 36.25 dB | 27.79 dB | -14.99% |
| physical-gap | 41.90 dB | 37.02 dB | -0.16% |

This establishes partial improvement without altering geometry; neither
contact case is fully matched yet. The pure-glass contact overcorrects.
The gap cases remain unchanged to <0.001 dB. See the contact continuation
section of the shared PBR rules.
