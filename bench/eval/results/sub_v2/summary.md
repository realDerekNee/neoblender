# Eval run `sub_v2`

- started 2026-12-04T22:42:33, git `99477f1`, tasks 24, samples 3, repair on, max_tokens 16000, effort provider default, bpy prompt `bpy`, IoU threshold 0.85
- prices verified: True

## Overall

| model | track | n | Pass@1 (95% CI) | Pass@1+repair | ran@1 | contract | IoU mean | IoU med (ran) | checks (ran) | hb lint err | in tok | out tok | code tok | cost $ | $/pass | latency s | exec s |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| claudecode:claude-fable-5-2 | bpy | 72 | 90.3% (81.3%–95.2%) | 90.3% | 100.0% | 100.0% | 0.981 | 1.000 | 100.0% | – | 1440 | 1673 | 785 | 5.65 | 0.0869 | 14.9 | 0.43 |
| claudecode:claude-fable-5-2 | hb | 72 | 100.0% (94.9%–100.0%) | 100.0% | 100.0% | 100.0% | 0.999 | 1.000 | 100.0% | 0.04 | 4240 | 462 | 192 | 3.77 | 0.0524 | 5.4 | 0.01 |
| claudecode:claude-haiku-5-5 | bpy | 72 | 91.7% (83.0%–96.1%) | 95.8% | 94.4% | 100.0% | 0.937 | 1.000 | 100.0% | – | 1466 | 3506 | 782 | 0.14 | 0.0021 | 15.3 | 0.44 |
| claudecode:claude-haiku-5-5 | hb | 72 | 90.3% (81.3%–95.2%) | 90.3% | 100.0% | 100.0% | 0.971 | 1.000 | 100.0% | 0.06 | 4266 | 1247 | 159 | 0.08 | 0.0012 | 6.4 | 0.01 |
| claudecode:claude-opus-5-5 | bpy | 72 | 94.4% (86.6%–97.8%) | 94.4% | 100.0% | 100.0% | 0.979 | 1.000 | 99.2% | – | 1440 | 1141 | 585 | 2.06 | 0.0303 | 10.5 | 0.45 |
| claudecode:claude-opus-5-5 | hb | 72 | 93.1% (84.8%–97.0%) | 93.1% | 100.0% | 100.0% | 0.988 | 1.000 | 100.0% | 0.07 | 4240 | 403 | 170 | 1.80 | 0.0269 | 4.7 | 0.01 |
| claudecode:claude-sonnet-5-5 | bpy | 72 | 91.7% (83.0%–96.1%) | 94.4% | 97.2% | 100.0% | 0.956 | 1.000 | 100.0% | – | 1444 | 1043 | 532 | 1.00 | 0.0147 | 8.2 | 0.45 |
| claudecode:claude-sonnet-5-5 | hb | 72 | 91.7% (83.0%–96.1%) | 93.1% | 98.6% | 100.0% | 0.962 | 1.000 | 100.0% | 0.04 | 4244 | 547 | 223 | 1.02 | 0.0152 | 4.8 | 0.01 |

Fail reasons at first attempt:

- claudecode:claude-fable-5-2 / bpy: geometry 6, probe 1
- claudecode:claude-haiku-5-5 / bpy: error 4, geometry 2
- claudecode:claude-haiku-5-5 / hb: geometry 7
- claudecode:claude-opus-5-5 / bpy: geometry 4
- claudecode:claude-opus-5-5 / hb: geometry 5
- claudecode:claude-sonnet-5-5 / bpy: error 2, geometry 4
- claudecode:claude-sonnet-5-5 / hb: empty_scene 1, error 1, geometry 4

## hb vs bpy (paired by task, Pass@1)

| model | tasks | hb better | bpy better | tied | mean Δ (hb − bpy) |
|---|--:|--:|--:|--:|--:|
| claudecode:claude-fable-5-2 | 24 | 4 | 0 | 20 | 9.7% |
| claudecode:claude-haiku-5-5 | 24 | 3 | 3 | 18 | -1.4% |
| claudecode:claude-opus-5-5 | 24 | 2 | 2 | 20 | -1.4% |
| claudecode:claude-sonnet-5-5 | 24 | 4 | 4 | 16 | 0.0% |

## By category (Pass@1)

| category | claudecode:claude-fable-5-2 bpy | claudecode:claude-fable-5-2 hb | claudecode:claude-haiku-5-5 bpy | claudecode:claude-haiku-5-5 hb | claudecode:claude-opus-5-5 bpy | claudecode:claude-opus-5-5 hb | claudecode:claude-sonnet-5-5 bpy | claudecode:claude-sonnet-5-5 hb |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| animation | 100.0% | 100.0% | 93.3% | 100.0% | 93.3% | 100.0% | 93.3% | 93.3% |
| hard_surface | 77.8% | 100.0% | 88.9% | 85.2% | 88.9% | 100.0% | 85.2% | 100.0% |
| materials_lights_camera | 100.0% | 100.0% | 91.7% | 100.0% | 100.0% | 100.0% | 91.7% | 100.0% |
| scene_assembly | 94.4% | 100.0% | 94.4% | 83.3% | 100.0% | 72.2% | 100.0% | 72.2% |

## By task (passes / samples; `+r` = after repair)

| task | claudecode:claude-fable-5-2 bpy | claudecode:claude-fable-5-2 hb | claudecode:claude-haiku-5-5 bpy | claudecode:claude-haiku-5-5 hb | claudecode:claude-opus-5-5 bpy | claudecode:claude-opus-5-5 hb | claudecode:claude-sonnet-5-5 bpy | claudecode:claude-sonnet-5-5 hb |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| an01_turntable | 3/3 | 3/3 | 2/3 (3+r) error | 3/3 | 3/3 | 3/3 | 2/3 geometry | 3/3 |
| an02_slide_lift | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| an03_bob_oscillate | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| an04_orbit_camera | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 2/3 empty_scene |
| an05_ik_reach | 3/3 | 3/3 | 3/3 | 3/3 | 2/3 geometry | 3/3 | 3/3 | 3/3 |
| hs01_plate_holes | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| hs02_rounded_block | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| hs03_hollow_cup | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 2/3 (3+r) error | 3/3 |
| hs04_vase_revolve | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| hs05_loft_tower | 1/3 geometry | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| hs06_lbracket_extrude | 2/3 probe | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| hs07_gear_radial | 3/3 | 3/3 | 3/3 | 2/3 geometry | 3/3 | 3/3 | 3/3 | 3/3 |
| hs08_bent_pipe | 0/3 geometry | 3/3 | 0/3 error,geometry | 3/3 | 0/3 geometry | 3/3 | 0/3 geometry | 3/3 |
| hs09_ladder_array | 3/3 | 3/3 | 3/3 | 0/3 geometry | 3/3 | 3/3 | 3/3 | 3/3 |
| ml01_product_shot | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| ml02_glass_neon | 3/3 | 3/3 | 2/3 (3+r) error | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| ml03_three_point | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| ml04_sun_colors | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 2/3 (3+r) error | 3/3 |
| sc01_table | 2/3 geometry | 3/3 | 3/3 | 3/3 | 3/3 | 1/3 geometry | 3/3 | 2/3 geometry |
| sc02_shelf_align | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| sc03_colonnade | 3/3 | 3/3 | 2/3 (3+r) error | 0/3 geometry | 3/3 | 0/3 geometry | 3/3 | 0/3 geometry |
| sc04_row_beside | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| sc05_snowman | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 2/3 (3+r) error |
| sc06_benches_radial | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
