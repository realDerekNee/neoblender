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
