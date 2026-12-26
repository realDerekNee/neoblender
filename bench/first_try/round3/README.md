# Third trial • Architecture and complete scenes

**Architecture missed its target.** Four wins and four losses despite higher mean
appearance. Motion lost ground. Every named item was recognizable in both arms.
These are new briefs. Earlier D, H and R cases are excluded.

| Final pairs | New wins / losses / ties | Appearance, old → new | Fidelity, old → new | All named items, old → new |
|---|---:|---:|---:|---:|
| Architecture (10) | 4 / 4 / 2 | 3.567 → 3.800 | 3.867 → 3.800 | 10 → 10 |
| Other stills (5) | 3 / 1 / 1 | 3.800 → 3.800 | 3.933 → 4.000 | 5 → 5 |
| Motion (5) | 1 / 3 / 1 | 3.933 → 3.667 | 3.933 → 3.800 | 5 → 5 |
| Standalone (20) | 8 / 8 / 4 | 3.717 → 3.767 | 3.900 → 3.850 | 20 → 20 |
| Follow-ups only (4) | 1 / 1 / 2 | 3.750 → 3.750 | 4.000 → 3.917 | 4 → 4 |

## What changed in the image

| Brief | Before round one | Third trial |
|---|---|---|
| S10 • Three votes favored the more generous landing and separation of the gates. | ![Narrow landing](examples/S10-old.webp) | ![Clear route and lower landing](examples/S10-new.webp) |
| S16 • All three preferred the earlier library. The red seat is too high above the gallery in the new image and the landing mat trim has slipped. | ![Seat near the gallery](examples/S16-old.webp) | ![Raised seat and loose trim](examples/S16-new.webp) |

Other architectural wins came from S01 (station), S04 (theater) and S17 (gas station).
Dense window bars and bulbs hurt S03. S09 scored well for finish but lost on the
hoist silhouette and morning atmosphere. In S15 the brass pole was visible yet
too near the entrance. S02 and S08 tied. The original S16 and E03 author preferred
an earlier revision. Judges saw the final submission as specified.

In S13 the latch is visible but its receiving hole is hidden. The train nearly
touches the portals in S06. Fan ribs bend at the pivot in S12. The leaves in
S18 swap order between frames. The earlier trial excluding edits had 4/3/1
and 3.792 for other stills, 3/0/1 and 4.000 for motion, 7/3/2 and 3.861 combined.
Here the combined result is 4/4/2 and 3.733. The prompts and authors differ,
and each author drew their own scene. These small samples measure a workflow.
They cannot isolate a rendering effect or establish a population win rate.

## A camera change on fixed geometry

| Original view | Appended suggestion |
|---|---|
| ![Vessel occluded by the pier](examples/before.webp) | ![Visible teal vessel](examples/after.webp) |

Use [courtyard.nb](courtyard.nb) from this directory. With the native CLI and
jq on PATH, run the following in a scratch copy.

```sh
neoblender eval courtyard.nb --device cpu --lint --require-expect --json -W 768 -H 768 -s 8 --pathtrace before.png > view.json
jq '.lint.report.composition | {subjects,edges,camera}' view.json
cp courtyard.nb checked.nb
jq -er '.lint.report.composition.camera.command' view.json >> checked.nb
neoblender eval checked.nb --device cpu --lint --require-expect --json -W 768 -H 768 -s 8 --pathtrace after.png > checked.json
jq '.lint.report.composition.subjects' checked.json
```

The teal vessel goes from 0% to 100% of its in-frame silhouette. The ochre vessel
remains at 100%. Each `must_see` label compares its own projection with scene depth.
The mask long side is 384 pixels. Inspect visible pixel count, cropping, behind-camera
flags and blockers together. A tiny or cut-off part can score 100%. High transmission
or low alpha does not block other silhouettes. Contrast, function and material
appearance need an image review. The camera search is local and can decline to
suggest a view. Edge checks are heuristic. Inspect default clay separately
from missing material IDs. See [SKILL.md](../../../SKILL.md).

## How to check the results

Run `python3 verify.py` here to check the sealed file, submissions and decoded
votes and recompute all aggregates. [Protocol](protocol.md) was committed before
the new prompts were released. [Sources](arm-sources.tsv) lists the CI hashes.
The scored pair uses the pre-first-round 5b630723 and the 5e3e1ec5 candidate,
with [frozen guides](frozen.json). Each side had three authors restricted to
their two reference files and briefs. CPU only, 2 workers, 768², 8 spp guided,
seed 17. Frames 0, 12 and 24 do not test smoothness between samples.

- All 48 first submissions executed, including edits. No missing pairs or parameter failures.
  The separate first-image judge gave both versions ≥3 on both scales for all
  20 standalone tasks and preferred 10 new, 7 old, 3 ties. First-image appearance
  was 3.30 → 3.50. There were 27 old and 33 new visual revisions on standalone tasks.
- Three other reviewers each inspected 92 full-resolution images with randomized
  sides, including the parent views. Majority preference decides each brief.
  All three could identify every one of the 53 named items on each side and
  all 12 in follow-ups. No visible-item improvement can be inferred.
- [Task list](holdout.tsv) · [120 submissions and 182 frame hashes](attempts.tsv) ·
  [96 votes with reasons](votes.tsv) · [Per-task results](held.tsv) · [Totals](summary.tsv) ·
  [Author tags and masks](masks.tsv) · [Diagnostics](probes.tsv).

## Separate work after the freeze

The current guides use existing `expect` checks to preserve design depth, height and
contact through camera changes. Tests on deliberately displaced, lifted and
detached objects failed as intended. This [unscored library repair](examples/S16-repair.webp)
keeps the camera and lowers the seat from 1.48 m to 0.38 m above the gallery.
Neither this repair nor guide changes affect the table above.

In the scored candidate, geometric review skipped 13 of 100 candidate frame
records. Twelve were overdraw skips on S05 and S08. S04 also exceeded the
combined vertex and triangle cap. The separate [0fd11418 build](https://github.com/realDerekNee/neoblender/actions/runs/51975890060)
charges scanline spans and accounts for the memory needed by posed vertices
independently of borrowed triangle indices. The original masks and votes
above remain frozen. These are diagnostic limits, independent of the
path tracer. Check the PR for the post-trial replay results.
