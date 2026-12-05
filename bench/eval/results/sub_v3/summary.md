# Eval run `sub_v3`

- started 2026-12-04T23:09:47, git `4555fe1`, tasks 24, samples 3, repair on, max_tokens 16000, effort provider default, bpy prompt `bpy`, IoU threshold 0.85
- prices verified: True

## Overall

| model | track | n | Pass@1 (95% CI) | Pass@1+repair | ran@1 | contract | IoU mean | IoU med (ran) | checks (ran) | hb lint err | in tok | out tok | code tok | cost $ | $/pass | latency s | exec s |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| claudecode:claude-fable-5-2 | bpy | 72 | 90.3% (81.3%–95.2%) | 90.3% | 100.0% | 100.0% | 0.981 | 1.000 | 100.0% | – | 1440 | 1673 | 785 | 5.65 | 0.0869 | 14.9 | 0.43 |
| claudecode:claude-fable-5-2 | hb | 72 | 100.0% (94.9%–100.0%) | 100.0% | 100.0% | 100.0% | 0.999 | 1.000 | 100.0% | 0.62 | 4286 | 485 | 177 | 3.86 | 0.0537 | 5.6 | 0.01 |
| claudecode:claude-haiku-5-5 | bpy | 72 | 91.7% (83.0%–96.1%) | 95.8% | 94.4% | 100.0% | 0.937 | 1.000 | 100.0% | – | 1466 | 3506 | 782 | 0.14 | 0.0021 | 15.3 | 0.44 |
| claudecode:claude-haiku-5-5 | hb | 72 | 98.6% (92.5%–99.8%) | 98.6% | 100.0% | 100.0% | 0.998 | 1.000 | 100.0% | 0.65 | 4310 | 1317 | 180 | 0.08 | 0.0011 | 6.6 | 0.01 |
| claudecode:claude-opus-5-5 | bpy | 72 | 94.4% (86.6%–97.8%) | 94.4% | 100.0% | 100.0% | 0.979 | 1.000 | 99.2% | – | 1440 | 1141 | 585 | 2.06 | 0.0303 | 10.5 | 0.45 |
| claudecode:claude-opus-5-5 | hb | 72 | 100.0% (94.9%–100.0%) | 100.0% | 100.0% | 100.0% | 0.999 | 1.000 | 100.0% | 0.65 | 4286 | 415 | 181 | 1.83 | 0.0254 | 4.9 | 0.01 |
| claudecode:claude-sonnet-5-5 | bpy | 72 | 91.7% (83.0%–96.1%) | 94.4% | 97.2% | 100.0% | 0.956 | 1.000 | 100.0% | – | 1444 | 1043 | 532 | 1.00 | 0.0147 | 8.2 | 0.45 |
| claudecode:claude-sonnet-5-5 | hb | 72 | 100.0% (94.9%–100.0%) | 100.0% | 100.0% | 100.0% | 0.999 | 1.000 | 100.0% | 0.62 | 4290 | 581 | 244 | 1.04 | 0.0144 | 5.1 | 0.01 |

Fail reasons at first attempt:

- claudecode:claude-fable-5-2 / bpy: geometry 6, probe 1
- claudecode:claude-haiku-5-5 / bpy: error 4, geometry 2
- claudecode:claude-haiku-5-5 / hb: probe 1
- claudecode:claude-opus-5-5 / bpy: geometry 4
- claudecode:claude-sonnet-5-5 / bpy: error 2, geometry 4

## hb vs bpy (paired by task, Pass@1)

| model | tasks | hb better | bpy better | tied | mean Δ (hb − bpy) |
|---|--:|--:|--:|--:|--:|
| claudecode:claude-fable-5-2 | 24 | 4 | 0 | 20 | 9.7% |
| claudecode:claude-haiku-5-5 | 24 | 4 | 1 | 19 | 6.9% |
| claudecode:claude-opus-5-5 | 24 | 2 | 0 | 22 | 5.6% |
| claudecode:claude-sonnet-5-5 | 24 | 4 | 0 | 20 | 8.3% |

## By category (Pass@1)

| category | claudecode:claude-fable-5-2 bpy | claudecode:claude-fable-5-2 hb | claudecode:claude-haiku-5-5 bpy | claudecode:claude-haiku-5-5 hb | claudecode:claude-opus-5-5 bpy | claudecode:claude-opus-5-5 hb | claudecode:claude-sonnet-5-5 bpy | claudecode:claude-sonnet-5-5 hb |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| animation | 100.0% | 100.0% | 93.3% | 100.0% | 93.3% | 100.0% | 93.3% | 100.0% |
| hard_surface | 77.8% | 100.0% | 88.9% | 96.3% | 88.9% | 100.0% | 85.2% | 100.0% |
| materials_lights_camera | 100.0% | 100.0% | 91.7% | 100.0% | 100.0% | 100.0% | 91.7% | 100.0% |
| scene_assembly | 94.4% | 100.0% | 94.4% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

## By task (passes / samples; `+r` = after repair)

| task | claudecode:claude-fable-5-2 bpy | claudecode:claude-fable-5-2 hb | claudecode:claude-haiku-5-5 bpy | claudecode:claude-haiku-5-5 hb | claudecode:claude-opus-5-5 bpy | claudecode:claude-opus-5-5 hb | claudecode:claude-sonnet-5-5 bpy | claudecode:claude-sonnet-5-5 hb |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| an01_turntable | 3/3 | 3/3 | 2/3 (3+r) error | 3/3 | 3/3 | 3/3 | 2/3 geometry | 3/3 |
| an02_slide_lift | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| an03_bob_oscillate | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| an04_orbit_camera | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| an05_ik_reach | 3/3 | 3/3 | 3/3 | 3/3 | 2/3 geometry | 3/3 | 3/3 | 3/3 |
| hs01_plate_holes | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| hs02_rounded_block | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| hs03_hollow_cup | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 2/3 (3+r) error | 3/3 |
| hs04_vase_revolve | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| hs05_loft_tower | 1/3 geometry | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| hs06_lbracket_extrude | 2/3 probe | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| hs07_gear_radial | 3/3 | 3/3 | 3/3 | 2/3 probe | 3/3 | 3/3 | 3/3 | 3/3 |
| hs08_bent_pipe | 0/3 geometry | 3/3 | 0/3 error,geometry | 3/3 | 0/3 geometry | 3/3 | 0/3 geometry | 3/3 |
| hs09_ladder_array | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| ml01_product_shot | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| ml02_glass_neon | 3/3 | 3/3 | 2/3 (3+r) error | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| ml03_three_point | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| ml04_sun_colors | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 2/3 (3+r) error | 3/3 |
| sc01_table | 2/3 geometry | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| sc02_shelf_align | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| sc03_colonnade | 3/3 | 3/3 | 2/3 (3+r) error | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| sc04_row_beside | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| sc05_snowman | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| sc06_benches_radial | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
