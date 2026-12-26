# Fourth trial • first picture, separate author effort groups

This protocol and both SHA-256 digests precede the author packets. Do not reuse
D/H/R/S scores. Development scenes and later corrections are diagnostics only.

* tasks.tsv (20) `403404a950a50b7a242e6c81de54e992ea4af681b2a7895213c13381875cf140`
* edits.tsv (3) `0f5ba391d0ac9b4bd3aedb05dd2870468b481f9d479d335fb0de889d204e4361`

## Population

Compare the 5b630723 pre-round-one CPU binary and its guides with one frozen
candidate from this branch's CI and the corresponding guides. Use two separate
effort groups on the same model family, ordinary inherited effort (amber) and explicitly
low reasoning effort (river). Use three fresh authors per side per group, matched on
T01–07 / T08–14 / T15–20 (3+3+2 architecture, 2+2+2 motion and 2+2+2 other).
Three extra follow-ups F01–03 stay with their parents and never enter the 20.
No author sees implementation, scores, other authors, prior trials or review keys.
Supply just the applicable SKILL.md, llms.txt, author briefs and identical
mechanical instructions. Preserve every numbered attempt. Freeze the entire
batch of first submissions before feedback. Use one optional revision pass per
side after inspecting the rendered images. Log failed executions and their
repairs separately. Never confer a preference win for a missing first image.
List repeated parameter failures separately, with their own denominators.

## Observation

CPU only, 2 workers shared across jobs, 768×768, 8 samples, seed 17,
guided denoiser, no adaptive sampling or OIDN. Inspect all seven motion frames
0, 4, 8, 12, 16, 20 and 24 in order, including both intervals. Edits have
corresponding parent images at each stage. Three independent blind reviewers
per effort group judge all first attempts, with separate random sides by
reviewer and task. Use three additional blind judgments per group on the
last submitted attempts as a secondary comparison. Each panel sees only the
request, visual checklist, matching parents if applicable and images at
original size. No scores from other panels, versions, sources or author names.

A preference vote considers the request, visual finish, lighting, spatial
connections and physical continuity. Reviewers can tie close pairs. A majority
wins, three-way splits tie. Score fidelity and appearance separately on 0–4.
Record named visibility per item, requiring two votes per item. Record the
weakest specific relation or discontinuity in the explanation. Every initial
execution counts toward run rate. Paired preference excludes either side's
failed execution. Always report missing pairs and all denominators. Report
both final and first results without mixing them.

## Primary readout, per 20 fresh standalone briefs

* Ordinary effort must win more than it loses overall. Neither architecture
  nor motion can have more losses than wins.
* Predefine a clear low-effort improvement as a net advantage of at least
  four matched first-picture wins out of 20, with no drop in either mean
  fidelity or appearance on matched pairs. Also report subgroup outcomes.
  This is a practical threshold, not a statistical significance claim.
* Report exact two-sided sign-test probabilities on non-ties as context only.
  Authors are clustered, the two groups share prompts, and outcomes include
  modeling decisions. Avoid attribution to the renderer alone. Do not tune
  or sample new cases on seeing results. If tied, stop adding features and
  separate demonstrated benefits from unproven changes in PR #74.
