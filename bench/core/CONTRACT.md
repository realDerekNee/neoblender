# Prototype acceptance checks

* For representable finite geometry, building keeps a permutation of the input. Every
  leaf interval is valid, every parent contains its children, and traversal cannot
  overflow the pending stack. Compare hit distance, any-hit and shadow transmittance
  with exhaustive triangle tests, including signed-zero directions on box faces.
* A direct-light proposal must have support wherever the previous one did. Its
  selected probability and the reciprocal MIS query must agree. Test normalization,
  stratified frequency and the expected integral of a fixed vector of contributions.
  Use independent seeds and raw images to check sampling changes separately from
  denoising. No unbiasedness claim for clamping or adaptive stopping.
* With no absorption a white diffuse surface in a white furnace returns unit
  radiance in expectation. An empty black world cannot produce radiance.
* A light contribution belongs to exactly one layer. For the same sample sequence
  the maximum per-channel |sum(groups) - raw| / (1 + |raw|) must be below 1e-4.
  Unit gain preserves beauty, turning off every group leaves black raw light.
* Report first capture, repeated edit, and complete sequence costs separately.
  Compare the displayed edits with a fresh path trace and with an independent
  reference. An edit speedup is not a general path tracing speedup.
* For grid selection, write p for the original discrete probability, q for the
  quantized proposal and f for the integrand. E_q[(f/p) (p/q)] = sum f.
  Keep both legacy MIS weights paired. The 1/16 defensive component includes
  1/(32n) from uniform selection, at least 128 units of the 24-bit grid at
  n = 4096. The tests check actual CDF differences as well as frequencies.
* For a reservoir with M candidates from q and positive proxy g, select i in
  proportion to g_i/q_i. Return weight sum(g/q)/(M g_i). Conditioning on the
  candidates gives the usual average of f/q. For two equal-size reservoirs
  with weights W, repeat using g_i W_i and divide by two. The target pixel
  must evaluate visibility and integrand for the selected light itself.
* Diffuse guiding changes only a conditional proposal. At a fixed lobe,
  q = 0.75 cos+/pi + 0.25 /(2 pi (1 - cos(theta))) inside the cone and the
  cosine term alone outside. Multiply by (cos+/pi)/q. Cone directions below
  the horizon contribute zero. The test integrates constant and directional
  functions, including grazing cones. Clamping can still introduce bias.
* Verify a written EXR with a separate library. Raw RGB equals the sum of the
  original pre-denoise layers within the same scaled tolerance. At minimum
  signed normals, bright values and Unicode group ids must survive storage.
* Scaling a ground plane, camera and target together by 1000 under a
  directional sun must preserve its illumination. Do not increase ray bias
  or change partner detection for touching transparent surfaces. Inspect
  both ordinary and wavefront shading, and compare the contact, gap and
  microgap fixtures against the old engine.
* Every submitted still command must complete before reusing its buffers,
  including on errors. A failed build, convergence check, guide or trace
  invalidates the candidate acceleration structure. Replay only recognised
  transient Metal failures once, with a smaller serial budget, starting at
  sample zero or the last completed fixed-sample snapshot with the original
  seed. Only publish a checkpoint after all producers have succeeded.
  Snapshot all three accumulated sums. Change neither sample indices nor
  reduction order in an uninterrupted trace. Reference benchmarks require
  an actual GPU device and must reject old CPU rows. A strict render must
  return an error before launching the CPU tracer. Compare HDR planes and per-pixel
  counts against a clean capture. Fault tests inject only after real GPU
  commands have completed. An interrupted or retried job is never a speed
  sample.
* Relighting keeps immutable linear planes and honours explicit filter and
  device overrides. Identity edits must return the capture unchanged.
  Measure edit latency, display and file writing separately against a
  higher-sample reference with the same gains.
* Deferred animation must publish frames in order. Keep the 55 dB check,
  compare each frame to a serial render, and cover both postprocess paths,
  slot reuse and consecutive sequences. A failed producer must not leave a
  consumer waiting for an unsignalled GPU event.
* Measure glass highlights and the caustic separately from whole-image
  quality. Report fixed samples and adaptive results separately. Never
  count CPU fallback or compare an unconverged ROI as a quality match.
* A dense wavefront after convergence owns one lane per surviving pixel and
  sample. Its permutation may vary. Preserve the original pixel id in
  WfState, recover its film coordinates for sampling, and scatter each sum
  into its original accumulator. Do not move a sample across a convergence
  test or change the grouping of sums. Test odd widths with a partial tail
  SIMD group and compare every raw RGB, albedo and normal bit.
* An accurate OIDN edit may reuse in-place guide filters only on an exact
  match of both original floating point inputs and the filter configuration.
  Mutate the same allocation in place, restore it, and verify both outputs.
  Never reuse the colour output or skip the main filter for a changed gain.
* An optional diffuse stop requires every primary sample so far to be
  eligible. In a synthetic GPU strip, verify the original threshold on
  early samples, a single ineligible sample and its two neighbours,
  dark receivers and high second moments. Compare opt-out results to the
  previously measured default for every paired seed. Keep the adaptive
  experiment out of fixed-sample reference renders.
