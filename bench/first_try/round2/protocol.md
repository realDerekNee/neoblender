# Second visual trial

The new independent set is sealed with SHA-256
`04468e3e281f76efd3d136b52f05b661c2eeb101d69a9997bc6aa9837ae6f876`.
Freeze the candidate guides and implementation before opening the file.
Do not use the original H cases as unseen. They are diagnostics for the
specific defects reported by the reviewer.

## Method fixed before the trial

- Compare the unmodified parent 5b630723 (original CLI and original guides)
  to this branch (revised CLI and guides). Use both macOS arm64 artifacts
  built by GitHub Actions. Check the recorded revision and SHA-256.
- Regenerate all 60 development requests with fresh authors, including all
  22 previous misses. Count the first *submission*, including errors, and
  report coverage of the 22 separately. Use fresh image reviewers for this
  round. The prior 38/60 was a self-rating at 384 px, so this is a higher
  resolution re-test with a different panel.
- Use six other authors on the unseen set, three separate batches of 7/7/6
  per side. Pair prompts and keep each edit with its parent. No shared
  author code, no access to the repository, past pictures or opposing
  drafts. Authors get the respective SKILL.md, llms.txt and requests. Capture
  each batch before feedback. Allow up to two visual passes after first
  output. Record errors and permit a syntax-only repair separately from
  visual edits. No improvements from missing images count as wins.
- Both arms use CPU, 768×768, 8 spp guided, seed 17, frame 0 for stills and
  0,12,24 for motion. Check native default denoising separately. Inspect the
  actual images. No post-processing. Review all motion samples.
- Score 0–4 for fidelity and appearance separately using the prior rubric
  (0 absent, 1 unusable, 2 partial/rough, 3 substantially right/usable,
  4 complete/polished). First-picture pass requires both >=3. On the new
  set, report paired visible results from each side's earliest runnable
  draft and its final submission, plus raw execution failures. Record
  recurring parameter errors separately and exclude missing or unpaired
  images from preference comparisons and paired averages.
- Randomize sides per scene for independent blind reviewers, retaining
  parent context on the matching side. Withhold author names, versions,
  logs, filenames and implementation details. Decide preference on visible
  beauty, craftsmanship and clarity for the request. Keep ties. Primary
  comparison is the final set. No tuning on these results.
- Pass criteria are at least 51 of 60 development first pictures, no drop
  in mean final appearance, more wins than losses and no clean sweep against
  the candidate in either architecture or motion. Report both categories.
  Authors and prompts are clustered. These counts do not establish causal
  effects for any one change.

### Review assignment and diagnostic controls

Each development batch goes to an uninvolved reviewer. For unseen requests,
use one reviewer for earliest images and three new reviewers for final
images. For a final pair use majority choice, with one of each vote scored
as a tie. Average all three beauty and fidelity ratings. Use the same cutoff
of 3 for each score. Also show individual ballots. Compare the arithmetic
mean of per-scene luminance, averaging animation frames inside each scene.

For diagnosing mottling and contact shadows, use the prior revised author's
final H06/H07/H18/H20 scenes. Before seeing revised renders, fix four
rectangles in 768 px output (left, top, right exclusive, bottom exclusive)
at (230,20,535,194), (224,315,526,710), (316,614,593,682) and
(231,598,527,643). Compare luma with an independent seed 83, 64 spp raw
reference smoothed by a 2 px Gaussian. This is a local noise check on
smooth regions, not a sharpness metric. Check surrounding edges separately.
Use seed 17 for all 8 spp images with OIDN and adaptive sampling disabled.
The wooden table and stairs are qualitative comparisons. They have a
different material in the new implementation.

### Supplement to the development check

Before rendering any candidate dev draft, a separate spot check re-rendered
the prior 22 misses at 768 with the baseline binary. A new reviewer passed
11. To separate that resolution and rater change from progress, re-render
all 60 original first submissions at 768 and show each development reviewer
both images, randomly swapped per request. Rate each side under the same
rubric. Use the resulting new-side scores for the gate. Keep the historical
38/60 self-rating and the spot check distinct from this paired result.
The new first drafts were frozen before the spot check.

### Development iteration before opening the unseen set

A pilot build at 42631bca improved the wall patches but barely reduced
contact shadow RMSE under the cat and plate. Test a final directional pass
along the gradient tangent on smooth surfaces. Use the updated filter if
it reduces mean contact-patch error, keeps wall errors below the original
guided filter, and leaves fine details intact on inspection. Re-render all
frozen dev scripts with the selected binary before scoring. The first
submissions remain unchanged. The authors of D01–60 used the guides at
ec17b27c. At 3ba61054 we added a daylight example and motion advice based
on their drafts. Freeze those guides for the unseen authors.

### Frozen visual comparison

We used the CI-built arm64 CLI at 5b630723 and 5104255d for both
development and unseen pictures. Both are Rust 1.101.0. The temporary
artifact workflow only ran on the experiment branch. The newer depth
tolerance fix at 20e54718 is for clients passing a depth buffer. This
CLI supplies an empty depth plane to the filter, so the two native CLI
paths are identical. The assertion fixture at 8298d877 exercises a
measurable gradient even with the outlier in the centre. Neither follow-up
changes the CLI picture recipe.

The first development pass used a preliminary build to choose a filter
and to request detail edits on the 22 historical misses. The gate uses the
original submissions re-rendered with the selected filter, independently
blind-scored before judging those edits. The supplementary detail review is
unblinded and excluded from the gate.
