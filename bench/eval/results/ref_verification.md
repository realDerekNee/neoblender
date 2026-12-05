# Reference verification

Each reference is scored against the *other* tool's reference only (cross-check). IoU = solid voxel IoU (static: exported .glb; animated: min over sampled frames, native evaluator).

| task | valid | IoU hb→bpy ref | IoU bpy→hb ref | probes ok | checks (hb / bpy) | hb lint | open edges (hb / bpy) | own .glb vs own native IoU (hb / bpy) |
|---|:-:|--:|--:|:-:|:-:|---|:-:|:-:|
| an01_turntable | ✓ | 1.0 | 1.0 | ✓ | 1/1 / 1/1 | clean | 0 / 0 | 1.0 / 1.0 |
| an02_slide_lift | ✓ | 1.0 | 1.0 | ✓ | 4/4 / 4/4 | clean | 0 / 0 | 1.0 / 1.0 |
| an03_bob_oscillate | ✓ | 0.9998 | 0.9998 | ✓ | 3/3 / 3/3 | clean | 0 / 0 | 1.0 / 1.0 |
| an04_orbit_camera | ✓ | 1.0 | 1.0 | ✓ | 5/5 / 5/5 | clean | 0 / 0 | 1.0 / 1.0 |
| an05_ik_reach | ✓ | 1.0 | 1.0 | ✓ | 5/5 / 5/5 | INTERSECT×1, ANIM×2 | 0 / 0 | 1.0 / 1.0 |
| hs01_plate_holes | ✓ | 1.0 | 1.0 | ✓ | 1/1 / 1/1 | clean | 0 / 0 | 1.0 / 1.0 |
| hs02_rounded_block | ✓ | 0.9934 | 0.9934 | ✓ | 1/1 / 1/1 | clean | 0 / 0 | 1.0 / 1.0 |
| hs03_hollow_cup | ✓ | 0.9903 | 0.9903 | ✓ | 0/0 / 0/0 | clean | 0 / 0 | 1.0 / 1.0 |
| hs04_vase_revolve | ✓ | 1.0 | 1.0 | ✓ | 0/0 / 0/0 | clean | 0 / 0 | 1.0 / 1.0 |
| hs05_loft_tower | ✓ | 1.0 | 1.0 | ✓ | 0/0 / 0/0 | FRAME×1 | 0 / 0 | 1.0 / 1.0 |
| hs06_lbracket_extrude | ✓ | 0.9998 | 0.9998 | ✓ | 1/1 / 1/1 | TOPO×1 | 4 / 0 | 1.0 / 1.0 |
| hs07_gear_radial | ✓ | 0.9996 | 0.9996 | ✓ | 0/0 / 0/0 | TOPO×1 | 100 / 0 | 1.0 / 1.0 |
| hs08_bent_pipe | ✓ | 0.9657 | 0.9665 | ✓ | 0/0 / 0/0 | clean | 0 / 0 | 1.0 / 1.0 |
| hs09_ladder_array | ✓ | 1.0 | 1.0 | ✓ | 0/0 / 0/0 | FRAME×1 | 0 / 0 | 1.0 / 1.0 |
| ml01_product_shot | ✓ | 1.0 | 1.0 | ✓ | 5/5 / 5/5 | FRAME×1 | 0 / 0 | 1.0 / 1.0 |
| ml02_glass_neon | ✓ | 1.0 | 1.0 | ✓ | 2/2 / 2/2 | clean | 0 / 0 | 1.0 / 1.0 |
| ml03_three_point | ✓ | 1.0 | 1.0 | ✓ | 5/5 / 5/5 | FRAME×1 | 0 / 0 | 1.0 / 1.0 |
| ml04_sun_colors | ✓ | 1.0 | 1.0 | ✓ | 6/6 / 6/6 | clean | 0 / 0 | 1.0 / 1.0 |
| sc01_table | ✓ | 1.0 | 1.0 | ✓ | 0/0 / 0/0 | clean | 0 / 0 | 1.0 / 1.0 |
| sc02_shelf_align | ✓ | 1.0 | 1.0 | ✓ | 0/0 / 0/0 | clean | 0 / 0 | 1.0 / 1.0 |
| sc03_colonnade | ✓ | 1.0 | 1.0 | ✓ | 0/0 / 0/0 | FRAME×1 | 0 / 0 | 1.0 / 1.0 |
| sc04_row_beside | ✓ | 1.0 | 1.0 | ✓ | 0/0 / 0/0 | clean | 0 / 0 | 1.0 / 1.0 |
| sc05_snowman | ✓ | 1.0 | 1.0 | ✓ | 1/1 / 1/1 | FRAME×1 | 0 / 0 | 1.0 / 1.0 |
| sc06_benches_radial | ✓ | 1.0 | 1.0 | ✓ | 0/0 / 0/0 | FRAME×1 | 0 / 0 | 1.0 / 1.0 |
