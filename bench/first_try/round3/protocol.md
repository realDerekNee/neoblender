# Architecture and whole-frame review

Use 20 new standalone tasks, ten architecture and ten other briefs, including five
motion tasks. Four additional edits keep their parent's author and are **never**
pooled into the 20. Earlier D, H and R scripts are available for diagnostics only.
Freeze implementation, guides, and the independent prompt file before the first
new author sees a brief. Both arms use CLI builds produced by branch-only GitHub
Actions, the original 5b630723 binary from the previous experiment and an updated
candidate based on main at 45e6d39d. Remove the artifact job after use.

## Review design

- Three independent authors per arm, matched 7/7/6. Each author may read the
  corresponding SKILL.md and llms.txt plus their own user briefs. No access to
  implementation, evaluation keys, earlier images or the other authors' work.
- Freeze all initial submissions in the batch before showing render feedback.
  Record syntax repairs separately and limit visual editing to two passes.
  Require inspection at 768×768, 8 spp guided, seed 17, no adaptive sampling
  or OIDN, CPU only, 2 workers. Sample motion at frames 0, 12, 24.
- Use one independent blind review of the earliest runnable submissions.
  For the final images use three other reviewers, randomizing sides per
  reviewer and task. Show edit parents on the corresponding side. No names,
  versions, logs, tags or scripts. A missing image is never a preference win.
- Each reviewer scores fidelity and appearance on the existing 0–4 scale.
  A successful first picture needs an executable first attempt and both scores
  ≥3. Final preference uses majority choice per brief. Three-way splits tie.
  Report the mean of the individual scores. For each named visual requirement
  separately, vote on whether it can actually be seen in the image at the
  relevant moment. A majority must see **each** item for a brief to pass.
  Agent-authored tags and geometric probes are a separate technical audit.
- Primary target: more wins than losses in the ten standalone architecture
  cases. Compare other stills and motion separately against round two.
  The published 3.833 and 4.00 (6/3/1 and 4/0/1) include edits. Before
  unsealing, recomputation from round2/held.tsv excluding those edits gives
  3.792 (4/3/1) for other stills and 4.00 (3/0/1) for motion. Also show
  the combined non-architecture total, previously 3.861 (7/3/2) over 12
  standalone tasks. Compare rates for unequal denominators.
  Show both absolute scores and the paired result against the old renderer.
  Report named-item failures across every brief, including the edits separately.
  Different briefs and author clusters limit direct cross-round comparisons.

Sealed UTF-8 TSV SHA-256 (20 standalone + 4 follow-ups):
`af8d3745d6eccda709ca0c58c04ac4d85b78e66369a81d779983ff998b0f8622`.
The last column lists atomic visual requirements for reviewers only.
