# Eval run `pilot_hb_rescore_v3`

- started 2026-12-04T22:35:15, git `cef90e3`, tasks 24, samples 1, repair on, max_tokens 16000, effort provider default, bpy prompt `bpy`, IoU threshold 0.85
- prices verified: True

## Overall

| model | track | n | Pass@1 (95% CI) | Pass@1+repair | ran@1 | contract | IoU mean | IoU med (ran) | checks (ran) | hb lint err | in tok | out tok | code tok | cost $ | $/pass | latency s | exec s |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| replay:pilot_fable-5-2 | hb | 24 | 100.0% (86.2%–100.0%) | 100.0% | 100.0% | 100.0% | 0.999 | 1.000 | 100.0% | 0.04 | 2523 | 212 | 208 | 0.00 | 0.0000 | 0.0 | 0.04 |
| replay:pilot_haiku-5-5 | hb | 24 | 83.3% (64.1%–93.3%) | 83.3% | 100.0% | 100.0% | 0.944 | 1.000 | 100.0% | 0.67 | 2523 | 201 | 197 | 0.00 | 0.0000 | 0.0 | 0.01 |
| replay:pilot_opus-5-5 | hb | 24 | 100.0% (86.2%–100.0%) | 100.0% | 100.0% | 100.0% | 0.999 | 1.000 | 100.0% | 0.04 | 2523 | 227 | 222 | 0.00 | 0.0000 | 0.0 | 0.01 |
| replay:pilot_sonnet-5-5 | hb | 24 | 95.8% (79.8%–99.3%) | 95.8% | 100.0% | 100.0% | 0.987 | 1.000 | 100.0% | 0.12 | 2523 | 175 | 171 | 0.00 | 0.0000 | 0.0 | 0.01 |

Fail reasons at first attempt:

- replay:pilot_haiku-5-5 / hb: geometry 3, probe 1
- replay:pilot_sonnet-5-5 / hb: geometry 1

## By category (Pass@1)

| category | replay:pilot_fable-5-2 hb | replay:pilot_haiku-5-5 hb | replay:pilot_opus-5-5 hb | replay:pilot_sonnet-5-5 hb |
|---|--:|--:|--:|--:|
| animation | 100.0% | 80.0% | 100.0% | 100.0% |
| hard_surface | 100.0% | 66.7% | 100.0% | 88.9% |
| materials_lights_camera | 100.0% | 100.0% | 100.0% | 100.0% |
| scene_assembly | 100.0% | 100.0% | 100.0% | 100.0% |

## By task (passes / samples; `+r` = after repair)

| task | replay:pilot_fable-5-2 hb | replay:pilot_haiku-5-5 hb | replay:pilot_opus-5-5 hb | replay:pilot_sonnet-5-5 hb |
|---|:-:|:-:|:-:|:-:|
| an01_turntable | 1/1 | 0/1 geometry | 1/1 | 1/1 |
| an02_slide_lift | 1/1 | 1/1 | 1/1 | 1/1 |
| an03_bob_oscillate | 1/1 | 1/1 | 1/1 | 1/1 |
| an04_orbit_camera | 1/1 | 1/1 | 1/1 | 1/1 |
| an05_ik_reach | 1/1 | 1/1 | 1/1 | 1/1 |
| hs01_plate_holes | 1/1 | 0/1 geometry | 1/1 | 0/1 geometry |
| hs02_rounded_block | 1/1 | 1/1 | 1/1 | 1/1 |
| hs03_hollow_cup | 1/1 | 1/1 | 1/1 | 1/1 |
| hs04_vase_revolve | 1/1 | 1/1 | 1/1 | 1/1 |
| hs05_loft_tower | 1/1 | 1/1 | 1/1 | 1/1 |
| hs06_lbracket_extrude | 1/1 | 0/1 probe | 1/1 | 1/1 |
| hs07_gear_radial | 1/1 | 0/1 geometry | 1/1 | 1/1 |
| hs08_bent_pipe | 1/1 | 1/1 | 1/1 | 1/1 |
| hs09_ladder_array | 1/1 | 1/1 | 1/1 | 1/1 |
| ml01_product_shot | 1/1 | 1/1 | 1/1 | 1/1 |
| ml02_glass_neon | 1/1 | 1/1 | 1/1 | 1/1 |
| ml03_three_point | 1/1 | 1/1 | 1/1 | 1/1 |
| ml04_sun_colors | 1/1 | 1/1 | 1/1 | 1/1 |
| sc01_table | 1/1 | 1/1 | 1/1 | 1/1 |
| sc02_shelf_align | 1/1 | 1/1 | 1/1 | 1/1 |
| sc03_colonnade | 1/1 | 1/1 | 1/1 | 1/1 |
| sc04_row_beside | 1/1 | 1/1 | 1/1 | 1/1 |
| sc05_snowman | 1/1 | 1/1 | 1/1 | 1/1 |
| sc06_benches_radial | 1/1 | 1/1 | 1/1 | 1/1 |
