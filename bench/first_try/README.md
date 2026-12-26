# First picture trial

See [the second visual trial](round2/README.md) for the 768 px retest with
separate CI builds, six unseen-set authors and revised lighting and filtering.

## Round one

This measures an agent using only SKILL.md and llms.txt. The Chinese requests
are data, split by scene family (follow-ups stay with the original).

* Development: D01–60, three fresh authors in batches of 20.
* Held out: H01–20, SHA-256 of the sealed TSV before development
  `950c35d4e73bcc0bd6bcb353f33a0ebe7b06753e8ca81bd08a95aa125ded55a8`.
  Freeze changes before opening. Use two new authors, one per guide, without
  source or each other's attempts. Use the same executable and settings for
  both arms. This isolates the instructions available on a prebuilt release.
  Changes needing a rebuild must be verified separately.
* Authors submit all first drafts before receiving render feedback. Keep each
  attempt. Allow two revisions after viewing images/errors. Edits build on
  the parent's scene. The motion task is a 0–24 animation sampled at 0,12,24.
* Execution success means every requested CPU PNG was produced with exit 0
  and ok JSON. First-picture success also requires fidelity and appearance
  both at least 3 on the first submission. Score each 0 absent, 1 wrong or
  unusable, 2 partial or rough, 3 substantially right or usable, 4 complete
  or polished. Check framing, feature visibility, lighting, contact, and
  continuity across edits/frames. Do not discard failed submissions.
* For held-out scoring shuffle left/right independently per pair and hide
  versions, scripts, authors and logs. A fresh judge scores first and final
  images and picks left/right/tie. Keep ties and regressions. One small,
  paired trial with batched authors cannot separate author variance from
  guide effects. No comparison to the README's different task population.

Run on Unix with Python 3 from a fresh author directory containing
`tasks.tsv` (the relevant rows) and `ID.nb` files. Put the executable in
`../base/neoblender` and invoke `python3 /path/to/run.py ID ...`.
A shared file lock serializes authors. Each run writes ID/attempt/scene.nb,
log.json and the PNGs. No downloaded assets or Blender are needed.

## Outcome

The prebuilt CPU executable was held constant (SHA-256
`c6a6f272e670157ff020ceb5d495fe6ea53583c1382881e19ae8af310de374ac`).
The original documents are from 5b630723. The revised documents were frozen
at 58542e5e before opening [the seal](holdout.tsv). The later snippet fence
change lets CI run the same examples. The 60 development submissions all ran,
but only 38 met both visual thresholds on the first try in author self-ratings.
All 60 passed after edits. The 22 misses were primarily lighting or material
readability (9), framing or set boundaries (4), occlusion or connections (4),
busy textures (3) and rotation direction (2).

| Held-out submissions | Original guide | Revised guide |
|---|---:|---:|
| First run succeeded | 5/20 | 20/20 |
| First run also passed both visual thresholds | 5/20 | 20/20 |
| Total revisions | 29 | 18 |
| Final submissions meeting both thresholds | 20/20 | 20/20 |
| Mean final fidelity / 4 | 3.85 | 3.90 |
| Mean final appearance / 4 | 3.55 | 3.35 |

One repeated light helper explains all 15 failed originals. It passed
`irradiance=` to position-based area lights, which take `energy=`.
Only area light lines changed on the next attempt, and all 15 then ran.
The comparable five original first drafts split 2 wins each with one tie.
This batch effect and different authors preclude a general success-rate claim.

Each row below used a separate, uninvolved judge, with the parent reference
on the matching side for edits. The middle row is a **supplementary** check
added after seeing the batch error. It pairs the earliest runnable images
including the 15 second submissions. It does not replace the first-run count.

| Blind preference | Revised | Original | Tie |
|---|---:|---:|---:|
| First submission, missing = 0 | 17 | 2 | 1 |
| Earliest image on both sides | 5 | 11 | 4 |
| Final | 6 | 10 | 4 |

**Visual preference did not improve overall.** The original won all three
architecture and motion finals. The revised guide won all character finals.
See [blind scores](held-results.tsv), [development ratings](dev-results.tsv)
and [attempt counts, hashes and diagnostics](attempts.tsv). Comments in the
data use the original blind left/right order, recorded in the left column.
The development and held-out sets share broad motifs such as penguins and
hourglasses, but no scene or follow-up is reused across the split.

### Final pairs (original left, revised right)

| H16 · gesture clearer with revised guide | H11 · bridge detailing better with original |
|---|---|
| ![Two waving penguins](comparisons/H16.png) | ![Two footbridges](comparisons/H11.png) |
| H19 · glass contrast better with revised guide | H14 · hinge and latch clearer with original |
| ![Two hourglasses](comparisons/H19.png) | ![Two open record players](comparisons/H14.png) |

### Separate rendering control

![Pale jar, legacy and explicit recipe](comparisons/studio.png)

Same [jar](../../crates/neoblender-cli/tests/fixtures/first_picture.nb) and
binary. The left uses the legacy shot default. The right adds
`aspect="1:1", color=(0.25,0.30,0.38), key=-0.45`. Vertical coverage
increased from 42% to 74%. This was the initial CLI test recipe. Round two changed the default sweep
and restored full power. No rebuilt program was used to score the guides
in round one.
