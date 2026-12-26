# CPU pairs for PR #73

[The paired run](https://github.com/realDerekNee/neoblender/actions/runs/51953535995) built the release CLI from 13bbe027 (main) and 2b4e3be3 (audit) on one Linux x86_64 runner. The latter source tree adds only the measurement scripts and fixtures at 9df54eae. The Rust version is recorded in rust.txt. The host reported Intel Xeon Platinum 8573C. The CLI was limited to two render threads, with the daemon disabled.

See [workflow](../.github/workflows/audit-pairs.yml) and [harness](../audit73/pairs.py). Each scene had one warm-up pair followed by eight timed pairs with alternating order. The elapsed wall times in timings.json include process startup and output. The embedded details are the CLI's own narrower timings. The overall change is the ratio of the two medians, minus one. The interquartile interval in the PR instead describes the eight individual after/before ratios.

The PNG files are the unedited final outputs. Each file digest matched all eight timed repetitions of its build. The same environment alias sampler also handles generated studio lighting. The product scene is a workload comparison, not a pixel identity control. Its mean absolute difference was 0.088 per RGB channel on an 8-bit scale.

* **hdr** uses the same generated 4096×2048 Radiance map and 16 samples per pixel with denoising disabled. No external assets or lights are needed.
* **mask** uses a cyan emissive mesh entirely clipped by a 1×1 black alpha map. The warm key is still present on both sides. Dark areas show more residual noise once the cyan leak is removed.
* **contact** places a fully transparent overlay in front of a solid floor. Compare the area immediately beneath the orange sphere.
* **product** uses the repository turntable example at the default frame with 16 samples per pixel.

These four workloads do not estimate performance on other hosts or GPU hardware.
