# First picture trial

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
