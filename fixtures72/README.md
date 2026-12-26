# Small, isolated comparisons for PR 72

Use a fresh scratch copy. Keep the same binary, device and command guard for both sides of each comparison. Run one case at a time, inspect actual device and errors, and stop on a device failure. Use a different output for every case. All coordinates and frame ranges are zero-based. The cases below specify expected controls, not observed GPU results.

## Lens discontinuity and failure handling

For each of `hold`, `step`, `zoom` substitute NAME. Repeat at four motion steps.

```sh
NB_VIDEO_RGB=1 neoblender eval NAME.nb --device gpu --seed 3 --mp4-pathtrace --mp4-range 0:0 --mp4 NAME.mp4 --shutter 1 --motion-steps 1 --no-denoise -W 96 -H 64 -s 16 --json
ffmpeg -loglevel error -i NAME.mp4 -f rawvideo -pix_fmt rgb24 NAME.rgb
```

The step holds 24 mm for [0,1), exactly like the control. Decoded RGB must agree. A linear zoom to 96 mm is a positive control and should change the silhouette. For the base without GPU seeds, omit the seed flag on both sides.

On Metal with a working linear zoom, use a separate invocation of zoom, one motion step, with `NB_ANIM_SHUTTER_DUMP=$PWD/nonexistent/subdir` where the parent does not exist. This induces a local file-write error after trace completion without faulting a GPU. An explicit failure or a complete exposure is acceptable. A successful still exposure matching the closed shutter is not. Check stderr and the counters for CPU and single-frame GPU use.

## Existing cross-backend checks

* **Emitter mask.** Compare black.nb to the same file without the lamp. Keep black.png as an input. Use `--pathtrace result.png --device gpu --no-denoise -W 96 -H 64 -s 16 --json`. Expect zero RGB in both.
* **Hidden cover.** Compare hidden.nb to a copy without the cover and ray_visibility. Use `--lightmix hidden.exr --device gpu --exr-compression none --no-denoise -W 33 -H 25 -s 4 --json`. Centre depth should be near 3.95, with wall guides. Record unsupported backend errors.
* **HDR.** Generate hdr.nb in a scratch directory with Python 3 and hdr73.py. Use `--pathtrace result.png --device gpu --seed 1 --no-denoise -W 320 -H 200 -s 16 --json`. Compare the default to `NB_STILL_METALLIB=0` with NB_DEBUG=1 on both. Confirm the actual library selection.
* **Uneven shutter.** Use weight.nb with `--device gpu --mp4-pathtrace --mp4-range 0:0 --mp4 weight.mp4 --shutter 1 --motion-steps 2 --no-denoise -W 100 -H 60 -s 3 --json`. Point NB_ANIM_SHUTTER_DUMP at a fresh existing directory. Check linear green at (30,30) and (70,30) in c.f32 (float4). Repeat with 2 spp. Two equal intervals should give equal weight to the two silhouettes.
* **Emitter area.** Use area.nb with `NB_VIDEO_RGB=1`, `--device gpu --seed 3 --mp4-pathtrace --mp4-range 0:1 --mp4 area.mp4 -W 80 -H 48 -s 32 --no-denoise --json`. Compare frame 1 against 1:1 in isolation. Check the same central wall patch. Exclude temporal history before attributing differences to the emitter.
* **Native instanced example only.** See instanced72.py for the three-shot mirror test. It needs the huge-scenes binary and skips the ordinary scene importer.
