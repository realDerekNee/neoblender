# Eval run `replay_validation_kernel`

- started 2026-12-04T21:36:42, git `b49cbc4`, tasks 24, samples 1, repair on, max_tokens 16000, effort provider default, bpy prompt `bpy`, IoU threshold 0.85
- prices verified: False

## Overall

| model | track | n | Pass@1 (95% CI) | Pass@1+repair | ran@1 | contract | IoU mean | IoU med (ran) | checks (ran) | hb lint err | in tok | out tok | code tok | cost $ | $/pass | latency s | exec s |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| replay:alt | bpy | 5 | 100.0% (56.6%–100.0%) | 100.0% | 100.0% | 100.0% | 1.000 | 1.000 | 100.0% | – | 584 | 289 | 284 | 0.00 | 0.0000 | 0.0 | 0.49 |
| replay:alt | hb | 5 | 100.0% (56.6%–100.0%) | 100.0% | 100.0% | 100.0% | 0.999 | 1.000 | 100.0% | 0.00 | 2442 | 134 | 129 | 0.00 | 0.0000 | 0.0 | 0.02 |
| replay:broken | bpy | 24 | 0.0% (0.0%–13.8%) | 100.0% | 0.0% | 75.0% | 0.000 | – | – | – | 592 | 293 | 289 | 0.00 | 0.0000 | 0.0 | 0.51 |
| replay:broken | hb | 24 | 0.0% (0.0%–13.8%) | 100.0% | 0.0% | 75.0% | 0.000 | – | – | – | 2458 | 126 | 122 | 0.00 | 0.0000 | 0.0 | 0.01 |
| replay:near | bpy | 24 | 0.0% (0.0%–13.8%) | 0.0% | 100.0% | 100.0% | 0.752 | 0.929 | 60.0% | – | 592 | 370 | 365 | 0.00 | – | 0.0 | 0.52 |
| replay:near | hb | 24 | 0.0% (0.0%–13.8%) | 0.0% | 100.0% | 100.0% | 0.743 | 0.892 | 60.0% | 0.04 | 2458 | 139 | 134 | 0.00 | – | 0.0 | 0.01 |
| replay:ref | bpy | 24 | 100.0% (86.2%–100.0%) | 100.0% | 100.0% | 100.0% | 1.000 | 1.000 | 100.0% | – | 592 | 374 | 369 | 0.00 | 0.0000 | 0.0 | 0.50 |
| replay:ref | hb | 24 | 100.0% (86.2%–100.0%) | 100.0% | 100.0% | 100.0% | 1.000 | 1.000 | 100.0% | 0.12 | 2458 | 149 | 144 | 0.00 | 0.0000 | 0.0 | 0.01 |

Fail reasons at first attempt:

- replay:broken / bpy: error 24
- replay:broken / hb: error 24
- replay:near / bpy: check 6, geometry 11, probe 7
- replay:near / hb: check 6, geometry 11, probe 7

## hb vs bpy (paired by task, Pass@1)

| model | tasks | hb better | bpy better | tied | mean Δ (hb − bpy) |
|---|--:|--:|--:|--:|--:|
| replay:alt | 1 | 0 | 0 | 1 | 0.0% |
| replay:broken | 24 | 0 | 0 | 24 | 0.0% |
| replay:near | 24 | 0 | 0 | 24 | 0.0% |
| replay:ref | 24 | 0 | 0 | 24 | 0.0% |

## By category (Pass@1)

| category | replay:alt bpy | replay:alt hb | replay:broken bpy | replay:broken hb | replay:near bpy | replay:near hb | replay:ref bpy | replay:ref hb |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| animation | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% |
| hard_surface | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% |
| materials_lights_camera | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% |
| scene_assembly | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% |

## By task (passes / samples; `+r` = after repair)

| task | replay:alt bpy | replay:alt hb | replay:broken bpy | replay:broken hb | replay:near bpy | replay:near hb | replay:ref bpy | replay:ref hb |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| an01_turntable | 1/1 | 1/1 | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 geometry | 0/1 geometry | 1/1 | 1/1 |
| an02_slide_lift | – | – | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 geometry | 0/1 geometry | 1/1 | 1/1 |
| an03_bob_oscillate | – | – | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 geometry | 0/1 geometry | 1/1 | 1/1 |
| an04_orbit_camera | – | – | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 check | 0/1 check | 1/1 | 1/1 |
| an05_ik_reach | – | – | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 check | 0/1 check | 1/1 | 1/1 |
| hs01_plate_holes | – | 1/1 | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 probe | 0/1 probe | 1/1 | 1/1 |
| hs02_rounded_block | 1/1 | – | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 probe | 0/1 probe | 1/1 | 1/1 |
| hs03_hollow_cup | – | 1/1 | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 geometry | 0/1 geometry | 1/1 | 1/1 |
| hs04_vase_revolve | – | – | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 geometry | 0/1 geometry | 1/1 | 1/1 |
| hs05_loft_tower | – | – | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 geometry | 0/1 geometry | 1/1 | 1/1 |
| hs06_lbracket_extrude | – | – | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 probe | 0/1 probe | 1/1 | 1/1 |
| hs07_gear_radial | – | – | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 probe | 0/1 probe | 1/1 | 1/1 |
| hs08_bent_pipe | – | – | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 geometry | 0/1 geometry | 1/1 | 1/1 |
| hs09_ladder_array | – | – | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 probe | 0/1 probe | 1/1 | 1/1 |
| ml01_product_shot | – | – | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 check | 0/1 check | 1/1 | 1/1 |
| ml02_glass_neon | – | – | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 check | 0/1 check | 1/1 | 1/1 |
| ml03_three_point | – | 1/1 | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 check | 0/1 check | 1/1 | 1/1 |
| ml04_sun_colors | 1/1 | – | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 check | 0/1 check | 1/1 | 1/1 |
| sc01_table | 1/1 | – | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 geometry | 0/1 geometry | 1/1 | 1/1 |
| sc02_shelf_align | – | – | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 probe | 0/1 geometry | 1/1 | 1/1 |
| sc03_colonnade | 1/1 | – | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 geometry | 0/1 probe | 1/1 | 1/1 |
| sc04_row_beside | – | 1/1 | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 geometry | 0/1 geometry | 1/1 | 1/1 |
| sc05_snowman | – | – | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 probe | 0/1 probe | 1/1 | 1/1 |
| sc06_benches_radial | – | – | 0/1 (1+r) error | 0/1 (1+r) error | 0/1 geometry | 0/1 geometry | 1/1 | 1/1 |
