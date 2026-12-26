# First pictures at 768 pixels

The final comparison favored the revised system by 10 to 7, with 3 ties.
**Architecture still has no wins**. One tie prevented a sweep there, while
motion won four of five. Keep this change in draft pending visual review.

| 20 unseen briefs | Baseline | Revised |
|---|---:|---:|
| First runs producing all requested frames | 20 | 20 |
| First drafts scoring at least 3 on both axes | 20 | 20 |
| Mean first beauty, one reviewer | 3.25 | 3.60 |
| Visual revisions | 31 | 30 |
| Mean final beauty, three reviewers | 3.57 | 3.80 |
| Mean final fidelity | 3.82 | 3.82 |
| Mean final luma (0–255) | 151.0 | 164.6 |

No repeated parameter errors and no missing pairs. One revised R01 helper
failed before writing a revision. An aborted launch copied its original
submission without producing an image. It is excluded from visual revisions.
The score uses every first submission and each last rendered draft, including
R08, whose author pointed out that the final background edge was worse.
R03 requested portrait. Like all pairs, it was scored square. Both final
scripts were also checked at 576×768 outside the score.

| Category | New wins | Losses | Ties | Beauty before → after |
|---|---:|---:|---:|---:|
| Architecture | 0 | 4 | 1 | 4.00 → 3.53 |
| Motion | 4 | 0 | 1 | 3.27 → 4.00 |
| Other | 6 | 3 | 1 | 3.50 → 3.83 |

Blind panels independently randomized left/right per case. For first
images a separate reviewer chose 12 new, 5 old and 3 ties. For finals the
three reviewers gave 9/5/6, 12/6/2 and 9/8/3 in win/loss/tie order.
Each row gets one majority verdict, with a split three ways counted as a
tie. Each of the three 7/7/6 author pairings had more wins than losses.
With the four follow-ups excluded, the finals scored 7/6/3. In the
17 decisive pairs the brighter side won 12 times. In architecture, a
brighter scene could still hide the route through a building.

The flower market exterior tied, but the open door (R02) obscured a rack.
The hotel entrance (R08), the observatory surroundings (R12) and the
bicycle locks (R17) were clearer on the original side. The other losses
were the clamp fittings (R04), the course of the pearls and the open lock
(R13), and reflections and table cropping in the laundry (R18).
The new motion sequences made moving and stationary parts easier to
distinguish. The stage opening tied. No changes were tuned on these cases.

| Comparison | Original | Revised |
|---|---|---|
| R05 · scissors at contact, frame 12 · win | ![Original R05](examples/R05-old.webp) | ![Revised R05](examples/R05-new.webp) |
| R17 · bicycle locks · loss | ![Original R17](examples/R17-old.webp) | ![Revised R17](examples/R17-new.webp) |
| R03 · case and wheels · win | ![Original R03](examples/R03-old.webp) | ![Revised R03](examples/R03-new.webp) |
| H14 · grain on a horizontal surface | ![Original H14](examples/H14-old.webp) | ![Revised H14](examples/H14-new.webp) |
| H18 · contact shadow | ![Original H18](examples/H18-old.webp) | ![Revised H18](examples/H18-new.webp) |

### Supplementary same-script check

After the authors submitted the old-side drafts, we added a separate
experiment. We ran those exact 20 first scripts through the new CLI.
An additional uninvolved reviewer chose the new rendering in 8, tied 12
and chose the old one in 0. Mean appearance was 3.20 → 3.70, mean luma
156.5 → 157.8. Most scripts set their own lights and backgrounds. This
check only changes the executable, so the larger brightness difference
in the authored comparison cannot be attributed to the renderer alone.
See [individual judgments](crossover.tsv). This exploratory check has
one judge and does not contribute to the acceptance decision.

## The first 60 pictures

A pass needs a successful render, fidelity ≥3 and beauty ≥3 out of 4
on the first submission. Both sets of 60 rendered successfully.

| First draft | Both scores ≥3 | Mean beauty |
|---|---:|---:|
| Previous scripts, rerendered at 768 | 53/60 | 2.90 |
| New submissions at 768 | 59/60 | 3.65 |

The original 38/60 was a self-rating at 384. The paired 768 review favored
the new draft in 49, the old draft in 6 and tied 5. The two sides were
randomly swapped per request. Each pair had one reviewer. A replacement
finished the last three requests of the final batch. The development
requests were known during iteration. Use the unseen set above to assess
generalization.

All 22 historical misses were rewritten. At the same resolution across
all 60 pairs, 52 passed on both sides, 7 only in the new version and 1 only
in the old. The recovery count below uses the historical classification.
On first submission, improved separation, fill and material contrast recovered 9/9 lighting cases.
Connection visibility recovered 4/4, quieter texture 3/3 and slope
orientation 2/2. Framing and set continuity recovered 3/4. D14 had faint
plank seams and an abrupt transition in water noise. Its revision improved
the planks and mountains but the reflection still has artifacts. Other
old-side preferences involved glass transmission (D20), foreshortening
(D36), rim lighting (D41), intersecting glasses (D53) and obscured bridge
connections (D57).

The [additional edits](changes.tsv) on all 22 were reviewed separately
without blinding. In [that check](polish.tsv), A is the current first
image, B its revision. The reviewer preferred 19 revisions, tied D55
and preferred the initial render for D43 (the white case turned blue-grey)
and D60 (a barrier lost contrast). Edits never replace first submissions
in the gate.

## Same-script rendering checks

| Fixed region | Former auto | Former guided | Current guided and auto |
|---|---:|---:|---:|
| H06 cabin ceiling | 4.033 | 1.876 | 1.639 |
| H07 wall | 0.919 | 1.232 | 1.011 |
| H18 shadow under the tail | 1.788 | 1.875 | 1.472 |
| H20 shadow under the plate | 3.252 | 2.368 | 1.845 |

Values are luma RMSE on [fixed rectangles](noise.tsv) against an
independent 64 spp reference with a 2 px Gaussian. OIDN and adaptive
sampling were disabled. Auto means native CPU fallback. The fourth
guided scale reduces residual illumination noise and follows smooth
penumbrae along brightness contours. H07 still loses to the former
automatic fallback. Fine highlights may soften. H06 also contains the
modified wood material, so indirect light can differ. The reference has
noise and the patches cannot measure whole-frame quality.

On the [jar](../../../crates/neoblender-cli/tests/fixtures/first_picture.nb)
the default aspect for an explicit hero_light changes vertical coverage
from 42% to 74%. At the same framing on the new binary, explicitly
reconstructing the previous branch recipe (0.25, 0.30, 0.38 and −0.45
stops) gives mean luma 152. Full power and the lighter neutral sweep give
209. A bare shot() produces the same RGB as hero_light on this scene.
Explicit dark presets remain available. Existing procedural wood changes
appearance. The long grain runs along local X, so check board orientation.

## Audit

[Protocol](protocol.md) · [Sealed prompts](holdout.tsv) ·
[Build IDs and hashes](arm-sources.tsv) · [Submissions](attempts.tsv) ·
[Development scores](paired-dev.tsv) · [Ballots](votes.tsv) ·
[Unseen scores](held.tsv)

Run `python3 verify.py` here to verify the sealed prompt hash and recompute
the counts from the score files. The figure pairs use lossless 768 px images.
Each author had access to the appropriate guides and prompts only. Paired
edits and scenes with one author are correlated. Blind judgments are from
agents, with no human preference panel. Three sampled animation frames
cannot establish smooth interpolation or temporal stability.

The branch-only macOS workflow has been removed. A subsequent build at
20e54718 reproduced all 161 checked CLI frames byte for byte in RGB
(11 diagnostics, 78 development first frames and all 72 revised unseen
frames, including revisions). Clients that supply a depth buffer exercise
a separate tolerance path. No local GPU or Blender testing was performed.

After the blind trial we clarified the distinction between instance and
vertex rotation in the wood instructions, corrected the npm pass count
and guarded legacy studio records during region edits. None changes a
full-frame render. The measured briefs used the frozen guides named in
the protocol.
