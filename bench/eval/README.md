# HyperBlend DSL vs raw bpy: LLM end-to-end eval

Measures how well a model writes **HyperBlend DSL** versus **raw Blender `bpy`** for the same 24 3D tasks:
Pass@1 (and Pass@1 after one repair turn), voxel IoU against verified references, task checks
(materials, lights, camera, keyframes, IK), tokens, API cost and latency.

Nothing here calls a paid API unless you pass `--approve-spend`. Everything was validated offline with the
`replay` backend and a localhost mock of the three provider APIs.

## Layout

| path | what |
|---|---|
| `tasks/<id>/` | `task.json` (prompt with exact dimensions, probes, checks, sampled frames), `ref.hb`, `ref_bpy.py` |
| `lib/` | `execute` (run a candidate with a timeout; bpy in a macOS sandbox), `bpy_harness` (runs a bpy script, dumps scene facts), `glb` (glTF reader), `voxel` (solid voxel IoU), `facts` + `checks` (materials/lights/camera/animation checks), `score`, `prompts`, `backends`, `estimate`, `report` |
| `hbprobe/` | small Rust tool on the hb crates: evaluates a `.hb` at given frames and dumps meshes, materials, lights, cameras, bones, tracks (the `.glb` drops IK, lights and cameras) |
| `prompts/` | `system_hb.md` (carries `SKILL.md` verbatim), `system_bpy.md` (Blender 5.x API notes), `system_bpy_bare.md` (no notes, for ablation), `user.md`, `repair.md` |
| `config/eval.json` | binaries, timeouts (hb 60 s, bpy 180 s), IoU threshold (0.85), tokenizer |
| `config/prices.json` | USD / MTok per model, **unverified, TO VERIFY** before a paid run |
| `replay/` | stored replies: `ref`, `alt`, `near`, `broken` (built by `make_replay.py`) |
| `results/` | `ref_verification.md`, `replay_validation/`, `cost_estimate.md`, one directory per run |
| `tests/test_offline.py` | provider adapters, spend guard and a full paid-path run against a localhost mock |

## Tasks

| id | category | features | probes | checks | frames scored |
|---|---|---|--:|--:|---|
| hs01_plate_holes | hard surface | CSG, cut at several positions | 11 | 1 | rest |
| hs02_rounded_block | hard surface | bevel (fillet) | 10 | 1 | rest |
| hs03_hollow_cup | hard surface | shell | 8 | 0 | rest |
| hs04_vase_revolve | hard surface | revolve | 9 | 0 | rest |
| hs05_loft_tower | hard surface | loft (twisted) | 8 | 0 | rest |
| hs06_lbracket_extrude | hard surface | extrude + holes | 8 | 1 | rest |
| hs07_gear_radial | hard surface | radial array, union, bore | 10 | 0 | rest |
| hs08_bent_pipe | hard surface | sweep / tube | 7 | 0 | rest |
| hs09_ladder_array | hard surface | linear array, mirror | 10 | 0 | rest |
| sc01_table | scene assembly | placement, instancing | 10 | 0 | rest |
| sc02_shelf_align | scene assembly | on, align | 13 | 0 | rest |
| sc03_colonnade | scene assembly | instancing | 11 | 0 | rest |
| sc04_row_beside | scene assembly | beside, ground | 11 | 0 | rest |
| sc05_snowman | scene assembly | stacking, rotation | 10 | 1 | rest |
| sc06_benches_radial | scene assembly | per-instance rotation | 10 | 0 | rest |
| ml01_product_shot | materials/lights/camera | PBR, area light, camera | 6 | 5 | rest |
| ml02_glass_neon | materials/lights/camera | glass, emission | 8 | 2 | rest |
| ml03_three_point | materials/lights/camera | 3 area lights, camera | 6 | 5 | rest |
| ml04_sun_colors | materials/lights/camera | hex colors, sun, camera | 6 | 6 | rest |
| an01_turntable | animation | constant-speed spin | 6 | 1 | 0, 30, 60, 90 |
| an02_slide_lift | animation | two chained moves, linear | 3 | 4 | 0, 10, 40, 45, 60 |
| an03_bob_oscillate | animation | sinusoidal bob | 4 | 3 | 0, 15, 30, 45, 75 |
| an04_orbit_camera | animation | camera orbit + aim | 3 | 5 | camera at 0/12/24/48/72 |
| an05_ik_reach | animation | armature, bone-attached meshes, IK | 5 | 5 | rest + tip/mesh at 40 |

Both references of every task were cross-scored against each other: 24/24 agree (`results/ref_verification.md`;
lowest cross IoU 0.966, hs08, where the two sweep implementations differ at the corners).

## Scoring

1. **Run.** hb: `hb eval candidate.hb --out output.glb --lint` (60 s timeout), then `hbprobe` for native facts.
   bpy: a fresh `python` with the `bpy` 5.3 module runs the script through `lib/bpy_harness.py` (180 s timeout,
   under `sandbox-exec`: no network, writes only to the work dir and tmp; `HB_EVAL_SANDBOX=0` disables), which
   then reads the scene (evaluated meshes per frame, Principled BSDF values, lights, active camera, bones, F-curves).
   **ran** = exit 0 and a non-empty `output.glb`.
2. **Geometry: solid voxel IoU** (`lib/voxel.py`). Meshes in world space, Z up (glTF Y-up converted; node TRS,
   instancing extension and skins handled), ground planes (≤ 3 cm thick, top within 3 cm of z = 0, ≥ 2 m²) dropped.
   Triangles are sampled at ≤ pitch/2 into a surface shell, then filled with `binary_fill_holes` (closed parts become
   solid; overlapping parts are a union; open sheets stay one voxel thick). A second fill after a 1-voxel closing is
   OR-ed in, so CSG hairline seams do not leak, while real holes (missing faces) still do.
   Grid: pitch = longest side of the reference's AABB / (128 + 0.37) (256 for hs02, hs07, sc02; 192 for hs09), half-voxel
   origin offset so faces at round coordinates do not sit on voxel boundaries. IoU = |A∩B| / |A∪B| against
   **each** reference; the best one counts (so a candidate is not penalised for matching one tool's primitive
   tessellation). Also reported: volume error, bbox error.
   - static tasks: IoU of the delivered `.glb`;
   - animated tasks: min IoU over `anim_frames`, from each tool's native evaluator (`hbprobe` / Blender depsgraph),
     because glTF export of constraints/IK differs per tool.
3. **Probes**: points that must be solid / empty (hole radius, fillet vs chamfer, tooth orientation, rung count,
   nose direction, items resting on a surface ...) catch small-feature errors IoU cannot see.
4. **Checks** on native facts: material values at a point (base color accepted as linear **or** sRGB within
   tolerance), light type/position/aim/energy/count, camera position/aim/lens per frame, keyframes present, bone tip /
   attached mesh reaching a target.
5. **Pass@1** = ran ∧ IoU ≥ **0.85** ∧ all probes ∧ all checks. The threshold sits below the lowest
   reference-vs-reference IoU (0.966) with margin for legitimate tessellation differences (an alternative
   hb `shell()` cup scores 0.877 and passes), and above the near-miss geometry errors that probes do not catch
   (no-twist loft 0.727, missing columns 0.933 is caught by probes).
   **Pass@1+repair**: if the first program did not run (error, timeout, no output, no code block), the model gets the
   (path-sanitised) error text once and the second reply is scored. It never sees scores.
6. Reported but not gating: hb lint errors (TOPO/INTERSECT/ANIM/WARN; FRAME and NEAR_GAP excluded), open/non-manifold
   edge counts for both tools, object count, code tokens, exec wall time, contract compliance (one tagged code block).

## Fairness choices

- Same task prompt, same output contract (one fenced block, write `output.glb`), same repair prompt for both tracks.
- hb gets `SKILL.md` (the product's agent guide, as an agent would have it); bpy gets a short Blender 5.x API note
  (renamed Principled inputs, layered actions, exporter does not apply modifiers). `--bpy-prompt bpy_bare` drops
  those notes.
- No sampling parameters are sent; each provider's default reasoning is used unless `--effort` is given. Claude 5.x
  runs adaptive thinking by default; reasoning tokens are counted as output (billed that way by all providers).
- Prompt caching is not used (the hb system prompt would cache, the bpy one is under the minimum).

## Running

Requirements: `cargo build --release -p neoblender-cli` (→ `target/release/hb`), `cargo build --release --offline` in
`bench/eval/hbprobe/`, and the Python in `config/eval.json` (bpy 5.3, numpy, scipy, tiktoken).

```sh
PY=/Users/stanmac2/flowith/.staging/hyperblend-src/.venv-bpy/bin/python
$PY bench/eval/verify_refs.py                        # reference pairs agree (writes results/ref_verification.*)
$PY bench/eval/make_replay.py                         # rebuild replay fixtures
$PY bench/eval/run_eval.py --models replay:ref,replay:alt,replay:near,replay:broken --repair --run replay_validation
$PY bench/eval/tests/test_offline.py                  # adapters + spend guard + mock paid run, localhost only
$PY bench/eval/estimate_cost.py                       # results/cost_estimate.md
$PY bench/eval/run_eval.py --models ... --dry-run     # plan + estimate, calls nothing
$PY bench/eval/run_eval.py --print-prompt hs01:hb     # exact prompts
```

Paid run (after approval). Keys from the environment only: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
`GEMINI_API_KEY` (or `GOOGLE_API_KEY`); optional `*_BASE_URL` overrides.

```sh
$PY bench/eval/run_eval.py \
  --models anthropic:claude-opus-5-5,anthropic:claude-fable-5-2,openai:gpt-6.2-astra,google:gemini-4-carbon \
  --samples 3 --repair --jobs 6 --run frontier_v1 --approve-spend 150
```

- Refuses without `--approve-spend` (or `HB_EVAL_APPROVED_USD`), refuses models missing from `prices.json`,
  refuses if the mid estimate exceeds the budget (`--force-budget` overrides), and stops issuing calls when actual
  spend reaches it.
- `--http-retries` (default 0) retries only 429/5xx/network errors; failed calls are recorded as `api_error` and
  excluded from rates. Re-running the same `--run` resumes and never re-pays finished attempts.
- Every reply is saved under `results/<run>/responses/<model>/...` in replay layout:
  `--models replay:results/<run>/responses/<model>` re-scores a paid run offline.

Subscription run (no API key, nothing billed per token): `claudecode:<model>` drives the local Claude Code CLI
(`claude -p`) on whatever plan it is logged in with. It sends the eval's own system prompt in place of Claude Code's
(Claude Code still prepends ~600 tokens: Agent SDK identity, OS / working directory, date, account metadata),
with no tools, no MCP servers, no user/project settings, an empty working directory, and `--resume` for the repair
turn. `--approve-spend` is not needed; `cost $` is the API-equivalent price of the reported tokens.

```sh
$PY bench/eval/run_eval.py --models claudecode:claude-opus-5-5,claudecode:claude-sonnet-5-5 --samples 1 --repair --jobs 3 --run sub_pilot
```

Subscription results (this machine's Claude Code, 24 tasks × 3 samples per track; bpy rows are the same
replies in every run because its prompt did not change; `cost $` is API-equivalent, nothing was billed):

| run (git) | Fable 5.2 hb / bpy | Opus 5.5 hb / bpy | Sonnet 5.5 hb / bpy | Haiku 5.5 hb / bpy |
|---|--:|--:|--:|--:|
| `sub_pilot_v1` (42bd6db, 1 sample) | 100 / 95.8 | 100 / 91.7 | 95.8 / 83.3 | 75.0 / 95.8 |
| `sub_v2` (99477f1: helper note in SKILL.md) | 100 / 90.3 | 93.1 / 94.4 | 91.7 / 91.7 | 90.3 / 91.7 |
| `sub_v3` (4555fe1: + inst pivot note, bare statements) | **100** / 90.3 | **100** / 94.4 | **100** / 91.7 | **98.6** / 91.7 |

- What changed between runs: in the pilot 5 of 7 hb failures were named cutters / merged parts left visible
  (lint `HELPER` and one SKILL.md line since 7b707ea / 99477f1). That line nudged Opus and Sonnet toward
  `_proto` + `inst(at=...)`, whose bottom-center pivot was undocumented (sc01 / sc03 / hs09 failures in
  `sub_v2`), documented in 4555fe1. The one `sub_v3` hb failure is again a visible pipe base
  (`gear = disc | merge(...)` keeps `disc`), which lint now reports.
- `sub_v3`, hb vs bpy: output tokens 415–1,317 vs 1,043–3,506, code tokens 177–244 vs 532–785, latency
  4.9–6.6 s vs 8.2–15.3 s; input 4,290 vs 1,440 (SKILL.md is in the hb system prompt).
- `hb lint err` rose to ~0.6 per attempt in `sub_v3` because lint now reports the ladder's rungs set into
  its rails (hs09, by design, also in the reference).

Outputs: `results/<run>/attempts.jsonl` (one line per task × track × sample with each turn's usage, cost, latency,
code, metrics), `summary.md` / `summary.json` (per model × track: Pass@1 with Wilson 95% CI, Pass@1+repair,
ran rate, IoU mean/median, check rate, lint, tokens, cost, $/pass, latency; per category; per task; paired hb−bpy),
`run.json` (args, git commit, prompt sizes).

## Offline validation (`results/replay_validation/summary.md`)

| set | what | hb Pass@1 | bpy Pass@1 | after repair |
|---|---|--:|--:|--:|
| `ref` | reference solutions | 24/24 | 24/24 | – |
| `alt` | different-but-correct constructions | 5/5 | 5/5 | – |
| `near` | one plausible mistake each | 0/24 | 0/24 | 0/48 |
| `broken` | op typo, syntax error, undefined name, legacy 4.x API, missing export, prose | 0/24 | 0/24 | 48/48 |

Near misses fail via IoU (e.g. Bezier easing 0.29, clockwise spin 0.70, no-twist loft 0.73, corner legs 0.69),
via probes when IoU is high (center hole r 0.15 IoU 0.94, chamfer instead of fillet 0.95, unrotated teeth 0.95,
nose on the back 0.997, missing holes 0.97) or via checks (30 W key light, 35 mm lens, flipped sun, IOR 1.5,
emission 1, camera without Track To, IK target 0.3 m off).

## Limitations

- Union-of-solids IoU cannot see interpenetrating parts that are hidden inside other parts (hb lint reports
  INTERSECT for hb; bpy has no equivalent); open-edge counts are reported for both but do not gate.
- Animated geometry is compared at sampled frames only; checks pin the frames where easing mistakes show.
- Prices and non-Anthropic model IDs in `config/prices.json` are unverified.

## Findings while building the references (hb)

1. **Fixed in v0.2-dev** (BSP depth cap in `csg.rs`, test `csg_cut_with_fine_cylinders_is_watertight`): `cut()` by
   a cylinder with ≥ 56 segments left an open mesh, because cap triangles around the hole were dropped
   (`box(1.2,0.8,0.1) | cut(cyl(0.2,0.5,segs=64))` → `TOPO bnd=64`; 56 → 32, 96 → 196, 128 → 322; ≤ 48 clean).
   - The holes were real: a plate with a 64-segment hole scored IoU 0.23 because the fill leaked.
   - The same cause made the hs03 reference use a 48-segment cavity.
   - Now 56, 64 and 96 segments are watertight; 128 leaves 1 open edge, and 256 still shows sliver seams (a separate
     precision limit). **Fixed in v0.3-kernel** (T-junction repair spliced vertices up to 2e-4 off an edge; test
     extended): 128–512 segments are watertight, and so is a 64-segment cup cavity.
2. **Fixed by the same change**: `union()` of many parts (gear: disc ∪ 12 teeth) left seams (`TOPO nm=37 bnd=100`).
   The hs07 reference now lints clean.
3. `shell(0.03, open="top")` on a cylinder gives a 0.045 m wall at the bottom rim (miter), IoU 0.877 vs the exact cup.
   **Fixed in v0.3-kernel** (even thickness, test `shell_has_even_thickness`): wall 0.030 everywhere, IoU 0.997.
4. `extrude()` + `cut()` (hs06) leaves `TOPO nm=2 bnd=4`. **Fixed in v0.3-kernel** (same T-junction fix as 1, test
   `csg_cut_extruded_bracket_is_watertight`).
5. `ik()` has no chain length / pinned root: it rotates every bone up to the root, so the base bone tilts about 8°
   and its mesh dips 0.03 m below the ground (the reference itself triggers `ANIM GROUND_PENETRATION`); Blender's
   reference uses `chain_count=2`. **Fixed in v0.3-kernel**: `ik(..., chain=2)` keeps the base upright (default
   `chain=0` = whole chain, unchanged; test `ik_chain_length_pins_bones_above_the_chain`).
6. Doc gaps in `SKILL.md`: `anim(move=...)` is relative to the rest position, not cumulative, so two chained
   `anim` calls jump back (an02 needs `from_pos`/`to_pos`, which `SKILL.md` does not mention); primitive pivots are not
   stated (`box`/`cyl`/`sphere`/`cone` and even `extrude` are centered on the origin, `extrude` spanning −h/2..h/2,
   while `revolve` keeps the profile's z); the default easing of `anim()` is `cubic_in_out` (x = 0.25 of 4 m at a
   quarter of the clip) while `turntable()` defaults to linear, and neither default is documented; `cam(pos=,
   target=)`, `orbit_cam(start_angle=)`, `torus(segs=, minor_segs=)` and `tube(segs=)` work but are undocumented;
   `material(` is an accepted alias of `mat(`. The one point not in `SKILL.md` that the CSG bugs above make
   important: keep cut cylinders at ≤ 48 segments (no longer needed after the v0.3-kernel fixes).
