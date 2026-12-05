# Eval run `sub_pilot_v1`

- started 2026-12-04T22:05:04, git `42bd6db`, tasks 24, samples 1, repair on, max_tokens 16000, effort provider default, bpy prompt `bpy`, IoU threshold 0.85
- prices verified: True

## Overall

| model | track | n | Pass@1 (95% CI) | Pass@1+repair | ran@1 | contract | IoU mean | IoU med (ran) | checks (ran) | hb lint err | in tok | out tok | code tok | cost $ | $/pass | latency s | exec s |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| claudecode:claude-fable-5-2 | bpy | 24 | 95.8% (79.8%–99.3%) | 95.8% | 100.0% | 100.0% | 0.992 | 1.000 | 100.0% | – | 1440 | 1682 | 786 | 1.89 | 0.0822 | 14.9 | 0.43 |
| claudecode:claude-fable-5-2 | hb | 24 | 100.0% (86.2%–100.0%) | 100.0% | 100.0% | 100.0% | 0.999 | 1.000 | 100.0% | 0.04 | 4110 | 494 | 208 | 1.26 | 0.0527 | 5.7 | 0.01 |
| claudecode:claude-haiku-5-5 | bpy | 24 | 95.8% (79.8%–99.3%) | 95.8% | 95.8% | 100.0% | 0.957 | 1.000 | 100.0% | – | 1466 | 3603 | 776 | 0.05 | 0.0021 | 15.8 | 0.43 |
| claudecode:claude-haiku-5-5 | hb | 24 | 75.0% (55.1%–88.0%) | 79.2% | 95.8% | 100.0% | 0.902 | 1.000 | 100.0% | 0.26 | 4134 | 1188 | 197 | 0.02 | 0.0013 | 6.1 | 0.02 |
| claudecode:claude-opus-5-5 | bpy | 24 | 91.7% (74.2%–97.7%) | 91.7% | 100.0% | 100.0% | 0.953 | 1.000 | 97.5% | – | 1440 | 1122 | 576 | 0.68 | 0.0308 | 9.9 | 0.49 |
| claudecode:claude-opus-5-5 | hb | 24 | 100.0% (86.2%–100.0%) | 100.0% | 100.0% | 100.0% | 0.999 | 1.000 | 100.0% | 0.04 | 4110 | 489 | 222 | 0.63 | 0.0262 | 5.1 | 0.01 |
| claudecode:claude-sonnet-5-5 | bpy | 24 | 83.3% (64.1%–93.3%) | 91.7% | 91.7% | 100.0% | 0.885 | 1.000 | 100.0% | – | 1444 | 1011 | 530 | 0.35 | 0.0159 | 8.1 | 0.46 |
| claudecode:claude-sonnet-5-5 | hb | 24 | 95.8% (79.8%–99.3%) | 95.8% | 100.0% | 100.0% | 0.987 | 1.000 | 100.0% | 0.04 | 4114 | 451 | 171 | 0.31 | 0.0133 | 4.3 | 0.01 |

Fail reasons at first attempt:

- claudecode:claude-fable-5-2 / bpy: geometry 1
- claudecode:claude-haiku-5-5 / bpy: error 1
- claudecode:claude-haiku-5-5 / hb: error 1, geometry 3, probe 2
- claudecode:claude-opus-5-5 / bpy: geometry 2
- claudecode:claude-sonnet-5-5 / bpy: error 2, geometry 2
- claudecode:claude-sonnet-5-5 / hb: geometry 1

## hb vs bpy (paired by task, Pass@1)

| model | tasks | hb better | bpy better | tied | mean Δ (hb − bpy) |
|---|--:|--:|--:|--:|--:|
| claudecode:claude-fable-5-2 | 24 | 1 | 0 | 23 | 4.2% |
| claudecode:claude-haiku-5-5 | 24 | 1 | 6 | 17 | -20.8% |
| claudecode:claude-opus-5-5 | 24 | 2 | 0 | 22 | 8.3% |
| claudecode:claude-sonnet-5-5 | 24 | 4 | 1 | 19 | 12.5% |

## By category (Pass@1)

| category | claudecode:claude-fable-5-2 bpy | claudecode:claude-fable-5-2 hb | claudecode:claude-haiku-5-5 bpy | claudecode:claude-haiku-5-5 hb | claudecode:claude-opus-5-5 bpy | claudecode:claude-opus-5-5 hb | claudecode:claude-sonnet-5-5 bpy | claudecode:claude-sonnet-5-5 hb |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| animation | 100.0% | 100.0% | 100.0% | 40.0% | 80.0% | 100.0% | 80.0% | 100.0% |
| hard_surface | 88.9% | 100.0% | 88.9% | 66.7% | 88.9% | 100.0% | 77.8% | 88.9% |
| materials_lights_camera | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 75.0% | 100.0% |
| scene_assembly | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

## By task (passes / samples; `+r` = after repair)

| task | claudecode:claude-fable-5-2 bpy | claudecode:claude-fable-5-2 hb | claudecode:claude-haiku-5-5 bpy | claudecode:claude-haiku-5-5 hb | claudecode:claude-opus-5-5 bpy | claudecode:claude-opus-5-5 hb | claudecode:claude-sonnet-5-5 bpy | claudecode:claude-sonnet-5-5 hb |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| an01_turntable | 1/1 | 1/1 | 1/1 | 0/1 geometry | 1/1 | 1/1 | 0/1 geometry | 1/1 |
| an02_slide_lift | 1/1 | 1/1 | 1/1 | 0/1 probe | 1/1 | 1/1 | 1/1 | 1/1 |
| an03_bob_oscillate | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| an04_orbit_camera | 1/1 | 1/1 | 1/1 | 0/1 (1+r) error | 1/1 | 1/1 | 1/1 | 1/1 |
| an05_ik_reach | 1/1 | 1/1 | 1/1 | 1/1 | 0/1 geometry | 1/1 | 1/1 | 1/1 |
| hs01_plate_holes | 1/1 | 1/1 | 1/1 | 0/1 geometry | 1/1 | 1/1 | 1/1 | 0/1 geometry |
| hs02_rounded_block | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| hs03_hollow_cup | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 0/1 (1+r) error | 1/1 |
| hs04_vase_revolve | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| hs05_loft_tower | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| hs06_lbracket_extrude | 1/1 | 1/1 | 1/1 | 0/1 probe | 1/1 | 1/1 | 1/1 | 1/1 |
| hs07_gear_radial | 1/1 | 1/1 | 1/1 | 0/1 geometry | 1/1 | 1/1 | 1/1 | 1/1 |
| hs08_bent_pipe | 0/1 geometry | 1/1 | 0/1 error | 1/1 | 0/1 geometry | 1/1 | 0/1 geometry | 1/1 |
| hs09_ladder_array | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| ml01_product_shot | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| ml02_glass_neon | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| ml03_three_point | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| ml04_sun_colors | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 0/1 (1+r) error | 1/1 |
| sc01_table | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| sc02_shelf_align | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| sc03_colonnade | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| sc04_row_beside | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| sc05_snowman | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| sc06_benches_radial | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
