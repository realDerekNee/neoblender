# Uniform instanced camera comparisons

Use `paired_instance.py pair --profile scene --uniform` for the full guided
candidate. Keep a separate record for raw film comparisons. The raw entry
point preserves its existing behavior.

Run every invocation under the local GPU queue. Use a fresh work directory
per source file and build. Regenerate the exports after a node schema change.
The reference and export steps are outside the frame clock.

```bash
python bench/integrated/paired_instance.py reference "$BLEND" "$WORK" --profile scene
python bench/integrated/paired_instance.py capture "$BLEND" "$WORK" --profile scene --pack-geometry
for seed in 17431 7927; do
    python bench/integrated/paired_instance.py pair "$BLEND" "$WORK" --profile scene --seed "$seed" --uniform
done
```

Each seed runs both renderers. The two 256-sample reference frames have
independent seeds, 233 and 9941. Each renderer produces a cold frame followed
by two resident frames with a single wall clock per frame. Quality is computed
on the last timed linear image. Every seed must pass separately.

For an integrated runner that supplies its own device settings and clocks,
call `release_policy.camera_plan(transport)` once for the active camera.
Forward the returned budget as `spp` and the guide flag as both `denoise`
and `guides`. Pass `uniform=True`, `live=True` and `live_shared=True` to
the existing project compositor or plain film job as appropriate. The plan
uses 12 camera samples with both auxiliary buffers on all supported films.
The original view layer overrides are applied at trace and normalization.
Never supply a different cap, guide mode or version per project or seed.

Verify the full set of layer traces with
`paired_instance.check_pair(control, post, spp, seed, guides, guides, uniform=True)`.
All guided layers must report Metal OIDN, camera albedo and normals,
`noisy_guides=true` and three denoise clocks. The network operates on the
combined image and any requested AO plane before compositing. Noisy Image,
alpha, depth, environment and mist remain independent.

The disposable Cycles control process pins only the benchmark seed if a
scene action or driver would otherwise replace it. The process reports the
number of affected channels. It checks samples, seed, view and transport
after every render. Preserve the integration host's resource limits, thread
settings, device recovery checks and admission requirements separately.
