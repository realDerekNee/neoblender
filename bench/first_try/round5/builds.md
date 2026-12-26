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

## Main moved during evaluation

The [post-freeze compatibility job](https://github.com/realDerekNee/neoblender/actions/runs/52006695366) on evidence commit fc22dbff54403c916f6fcb825244d10a704c3721 built main c37b3588cfcc857e949fcb4aff4b4ba3f35882a9 and then applied exactly the six-file delta between ad525418 and 09258587. The job checked the resulting Git tree d1bb87a534409c10ae1db31a75abe6255db16596 against the local virtual merge before building the second CLI. No branch was merged. Testing that tree against #73 with explicit common base 45e6d39d returned b217bfde69d12f2a5c6d592ca9602b21b8d7a638 without conflicts.

| Input | GitHub artifact | Archive SHA-256 | CLI SHA-256 |
|---|---|---|---|
| upstream | 17935097811 | b330042244b9adc3eff4ac9e38061935ce2bdf51e4e5788cd86a81677a1c1425 | ff53fd9036476cb02b956c1e24deb1674923180b3854c2ac6c79641f083fc120 |
| combined | 17935062108 | 8b2db53c656955e081c1a5ec02f433c91f35297aac6a44c408d34af3c46cb0bf | 50cd19d79bb7f0e652c842bfce2ee23fba0639876a5a72a25ae48a22d34adbfc |

The fixture inventory was read from c37b3588 and the same additional controls were used. The three changed inputs are examples/optics/{amber,relay,zephyr}-motion.nb. Unpack latest-inputs.tar.gz, then use `python3 replay.py compat ./upstream/neoblender upstream output` and `python3 replay.py compat ./combined/neoblender combined output`. In compat/combined.tsv the old and new columns mean upstream and combined. This is a compatibility check only. It neither changes the U baseline nor adds another scored experiment.

## Hash color diagnostic on #75

[8cfe69cc](https://github.com/realDerekNee/neoblender/commit/8cfe69ccf6e8c0a0188f5082b99f785f29602cb9) changes only lexer diagnostics and their regression tests relative to 09258587. No rescoring. The original argument-proof.tsv is the frozen result before this change.

[Four original errors and the single-line reproduction](color-repair.tsv) were replayed with `eval FILE --lint --json --device cpu`. Each file matched its old.nb in U-inputs.tar.gz and its SHA-256 in inputs.tsv. The old one-line input failed at EOF. Each longer input failed on the following line. The repaired diagnostic points at the first bad hash in the unchanged input. For each failing statement, the two suggestions were extracted and executed separately on that statement. The first replaces the color argument and the second replaces the material call. Invalid names with a hash remain errors.

[The head build](https://github.com/realDerekNee/neoblender/actions/runs/52009147167) passed all five tests in first_picture, including comments before, after and between arguments. [The separate paired build](https://github.com/realDerekNee/neoblender/actions/runs/52009284269) checked the exact virtual merge tree before compiling. No merge was performed.

| Compared CLI inputs | Archived inputs | PNG bytes equal | Changed pixels |
|---|---|---:|---:|
| 09258587 vs 8cfe69cc | compat-inputs.tar.gz | [67/67](compat/colorfix.tsv) | 0 |
| main 1314b2ce vs main with #75 (tree 79f324a93073c0700314b686cdad31a6a5e63959) | latest-inputs.tar.gz | [67/67](compat/colorpair.tsv) | 0 |

The first set also matched the original ad525418 PNG bytes. Rows of each table include the SHA-256 of the common PNG file. For replay use the retained and combined modes in replay.py respectively with each corresponding binary, writing separate output directories. Compare corresponding PNG files within each pair. The two sets have different baselines.

| Revision or tree | GitHub artifact | CLI SHA-256 |
|---|---|---|
| 8cfe69cc | 17936278460 | 9d84de69c422f81906d2276683b52dd16066d83529aeebb84f2e0f346526db9b |
| 1314b2ce | 17936641695 | 32a91d0d7e95b6cfd3559204df0d7a18e625ab7e3d81ff0749a4f007635befa6 |
| 79f324a9 | 17936143080 | e137e9095b68dead25a14d3ce30176bce9e87e89d84c16d3a0e948fb8e541bc7 |
