# CPU reproducibility

[Paired build 52000498977](https://github.com/realDerekNee/neoblender/actions/runs/52000498977) started from the evidence branch at 498344919927d4d11f10603c4b0cee617ce6bef8. The job checks out each SHA independently. Both archives were downloaded and checked against GitHub digests, embedded revision, toolchain and CLI checksums before use. Both use rustc 1.101.0 (4fe83d837 2026-12-22), aarch64-apple-darwin, locked release. No build in the product PR other than ordinary repository CI.

| Source | Artifact | Archive SHA-256 | CLI SHA-256 |
|---|---|---|---|
| ad525418530346774a2df63695c902e3a15d5173 | 17932997268 | e41a5291fee2ea5720688f110d1d8abe47c336a52502052abadadbd517e9e3de | ea3b9dcffb6711f8fc8f0c10a4acd9c0cd23bce60ab52fde15f082d53f9c06f6 |
| 80136e843cf84ddd0aaf1a7b7884531048d4c950 | 17933500002 | 494f09b5b40e07c72e279a04f2d930649c5a3b64248abd1b3dc9ee4e27ff715c | 7df973020941a87b08011d3ecd48cdb9b08c43d5da58ea6ccddcbc0087594985 |

Compatibility uses all 52 scripts tracked by main plus a pinned perfume bottle, nine jar runs and five legacy material checks. Two samples, 384×384 except the jar at 768×768, 512×768 and 768×432. Using the same raw inputs, the pixel check counts RGB tuples with at least one differing channel. PNG identity is separate. Only the unpinned perfume and two unpinned non-wide jars were exception candidates. The scope is these fixtures, CPU, these sizes, seeds, frame 0 and guided filtering.

The T replay uses the archived binaries 5b630723c8e0dbd804bbb1ae947754927d8f0c4e and 6cb85c9c3c236cf4543f4b03b76a1a04f03c9892. The U trial uses only the two SHAs above.

## Retained subset verification

[Second verification build](https://github.com/realDerekNee/neoblender/actions/runs/52004708423) used workflow commit 483fde72e626bdfdbc9c9d708479c22f2bdffeb0. It compiled 0925858712644c2fdd8ce5c87dfef60f71370eb9. Artifact 17934557369 had SHA-256 59bfec300958d5be6fd78b40f87c64718e783ba9a844c88f8f177132c74f6a84 and its executable 5899487def6c7e10806ba3185beae26e4b3324b536210bf3f982491dbea1f120. No U scores are attached to this subset. Run `python3 replay.py compat ./retained/neoblender retained output` with the appropriate path.

The retained tree matches 7ec883fb exactly. `git merge-tree --write-tree 09258587 a1d4681b` succeeded with tree 5548a8e9dd29ca9d795244bf07a2cf3e0f1ae923. Candidate 80136e84 also merged virtually with #73, producing 8fd3091558b4b9bd30285809455da75b3ec8412e. This checks for conflicts. It does not exercise both features together. The #74 branch remained at 4d825657.

Comparisons on the retained binary matched in 67/67 cases, down to the encoded PNG bytes. These are 67 configurations and 63 distinct source digests, not 67 independent projects. For the broader candidate, 64 PNG files matched byte-for-byte. All three framing exceptions matched the corresponding original RGB output after pinning 16:9. The 384×384 perfume bottle vertical coverage changed 34.46% → 61.28%, the 768×768 jar 42.36% → 74.28%, and the 512×768 jar 28.24% → 71.16%.

All 28 targeted tests passed on the tested candidate. The retained branch ran its three argument tests independently. The retained CLI passed the runnable energy= repair extracted verbatim from its own error. See argument-proof.tsv. A quoted malformed color (e.g. "#12zz34") now fails validation rather than silently producing a different color. Raw non-hex names such as #walnut are still invalid and can still produce a parser error pointing past the offending line. These invalid inputs are outside the unchanged-picture claim.
