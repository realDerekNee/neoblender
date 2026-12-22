# Blender scenes on the web (real-time view + progressive path tracing)

Turns a published `.blend` into a scene a browser opens in about a second, shows with Cycles' own light,
and then path-traces from any viewpoint with NeoBlender's renderer compiled to WebAssembly. Built for
OpenUniverse's globe (`flowith-ai/openuniverse`, `src/universe/blender/`).

```sh
# Dioramas and interiors: bake Cycles' diffuse light onto the atlas
blender -b --disable-autoexec scene.blend --python interop/web/blend_to_web.py -- \
  --out web/scene --lightmap --atlas 2048 --lm-samples 256 --preview 0.3
# Products with animation: keep it (glTF, sampled per frame), studio reflection probe
blender -b --disable-autoexec scene.blend --python interop/web/blend_to_web.py -- \
  --out web/watch --anim --frame 380 --atlas 4096 --probe-mode studio --preview 0.35
# Pack: meshopt glTF (gltfpack), WebP lightmaps, loading stages
python3 interop/web/pack.py web/scene public/blender/<slug> --gltfpack node_modules/.bin/gltfpack
# The path tracer for the browser
npm/scripts/build-wasm.sh            # -> npm/pkg/neoblender_wasm.js + _bg.wasm
```

## What the converter does

| Step | How |
|---|---|
| Geometry | Modifiers, curves, text, particles and geometry-node instances become plain meshes; hidden and reflection-only objects (`visible_camera` off) stay out. `--decimate-near` thins geometry far from the film camera's path. |
| Materials | Principled + image textures export as glTF. Anything procedural is baked with Cycles onto one UV atlas: base colour, roughness/metal (packed), tangent normal (bump included), emission, transparency (mix/transparent shaders). All parts are joined into one bake proxy, so a pass costs seconds even with hundreds of parts; per-part Object/Generated coordinates are kept as attributes. |
| Light | `--lightmap`: Cycles diffuse light, direct + indirect, without albedo, on the same atlas. The viewer multiplies albedo by it (three.js `lightMap`, intensity π × scale) and drops its own diffuse IBL, so diffuse GI is Cycles'. Baked in passes of about a billion samples (a longer GPU bake can come back black). Mirrored parts (negative scale) join the bake with their faces and shading normals the right way out (`unmirror`); joined as they are, their light would be baked on the wrong side. |
| Reflections | `probe.hdr`: a Cycles panorama from inside the scene (center), at the film camera for landscapes, or a studio probe (world + reflection cards, no object) for products. |
| World | `world.hdr` (small, linear) for the path tracer; HDRI worlds also get `sky.jpg`, rendered through the scene's view transform. |
| Camera | The film camera at `--frame` opens the view; the whole camera path (with focus distance and f-stop) is sampled for "fly the film camera". Motion blur (shutter) goes to `scene.json`. |
| Colour | `tonemap.png` (`tonemap_lut.py`): the scene's view transform, look, exposure and gamma as a 33³ table over log2 linear, so the viewer shows exactly Blender's picture. |
| Lights | Point, spot, area and sun lights for the path tracer; lights with `visible_glossy` off are marked `glossy: false` (they light surfaces but leave no highlights). A light's node tree is folded in as Cycles applies it (`light_nodes.py`): Emission strength and colour (Blackbody, RGB), Light Falloff's strength, a constant Mix factor, and a Light Path > Ray Length fade through Math and Map Range as `falloff` (`start`/`end` metres, `curve`, the weight `from`/`to`). Anything else in the tree is noted in the log and left out. Tests: `python3 interop/web/test_light_nodes.py`. |
| Emission | Baked materials share one emission map per page. Only those with a lit texel in it get it (a bake of each material's number says whose texel is whose): a path tracer samples every triangle of an emissive material for light, and WebP leaves a faint glow around lit texels that the others would pick up. |
| Positions | `pack.py`, before gltfpack: gltfpack quantizes all meshes on one grid in their local units, so one asset modelled at a large scale crushes the small props of the others (Classroom: 12.6 mm steps, 44% of the triangles without area). `glb_grid.py` moves each mesh to its own origin and scales it by a power of two (undone on its node): one step size across the scene, and no mesh under 4096 steps wide. Triangles that still have no area on that grid are dropped. Tests: `python3 interop/web/test_glb_grid.py`. |
| Animation | `--anim`: keyframes, drivers and constraints sampled per frame; parts keyed hidden (`hide_render`) get `[frame, visible]` switches. |
| Stages | `--preview` writes a decimated, low-texture first stage; the viewer swaps in the full scene when it arrives. |

## Big and older scenes

| Option / behaviour | What it does |
|---|---|
| `--pages N` | Splits the atlas objects over N pages by surface area (largest first, to the emptiest page; where a few objects ask for most of the texels, they take the first page and the rest share the others); each page gets its own material maps and lightmap at the full `--atlas` size. Objects carry their page in the glTF extras (`nb_page`); `scene.json` lists the lightmaps (`lightmap.pages`) and `pack.py` writes one WebP per page (`stages[].lightmaps`). |
| `--orbit-limit DEG` | For sets built for one camera (a shop front, a diorama with painted backdrops): `scene.json` carries `orbit_limit` and the viewer keeps the orbit within that many degrees of the film's view. |
| `--pivot M` | What the orbit turns around, metres in front of the film's camera (`scene.json`: `camera.pivot`). The viewer takes the middle of the scene's box; where that lies nearer or farther than everything in the frame, the converter picks one itself (`pivot.py`): the lens' focus, or the nearer quarter of what stands in the middle of the frame. DOGWALK's hills put it 2 cm from the camera, and every drag ended inside the snow. |
| Older shader trees | Diffuse, Glossy, Anisotropic, Glass, Translucent, Sheen, Toon and Subsurface Scattering nodes joined by Mix/Add shaders are folded into one Principled BSDF before the material bakes (`legacy.py`), so their colours and textures bake instead of a flat default. The lightmap is still baked on the original materials. |
| Subsurface materials | The raster multiplies albedo by irradiance and the path tracer has no subsurface, so both showed the plain base colour where Cycles shows the scattered one. Their texels now get an effective albedo (Cycles' coloured diffuse result over the irradiance's brightness, in the scene's light colour taken from the texels around them that scatter nothing) and that light as their lightmap: the live view shows Cycles' result, and Render's lights don't tint the scattered colour twice. |
| Sky portals | Window cards that light a room with the sky (a Transparent BSDF mixed with an Emission fed by a Sky or Environment texture, black world) light the bakes as in Cycles, then give way to the world: the world takes the portal's sky, mirrored across the window plane as its Reflection lookup sees it, and the cards leave the render and the export (`portal.py`). The path tracer, the probe and the background then show that sky through the same windows; before, Render lost the patches of sunlight and came out dark. |
| Film camera clip start | Interiors shot through a wall (a clip start of a metre or two): the live view and the path tracer have no such clip. After the bakes, faces nearer than the clip start inside the camera's view get a one-sided copy of their material and are turned away from the camera (`clip_wall.py`): it looks through their backs, and the wall still keeps the daylight out of the path tracer's room (left out, Italian Flat rendered five times too bright). The material's extras carry `nb_wall`, for a tracer that draws both sides to leave it out. `scene.json` carries `camera.clip_start`. Tests: `blender -b --factory-startup --python interop/web/test_clip_wall.py`. |
| Shader node groups | A group that holds a material's shader is opened up in the material before anything else reads it (`node_groups.py`): the fold and the bakes look for shaders in the material's own tree, and such materials baked black (DOGWALK's paper, 11 of 12 materials). |
| EEVEE's Shader to RGB | Cycles has no such node and shows black. The light falling on such a material is baked first, on plain white; then its colours bake with Shader to RGB answered by that light, and go out as emission (`flat_styles.py`). Glowing meshes give no part of that light. Ambient Occlusion nodes answer with what was measured without the outlines' shells, which Cycles' occlusion rays always hit. The sky's share of that light is taken from the normal alone and nothing blocks it, as in EEVEE; with Cycles' own shading Red Autumn's leaves fell to the darkest steps of their ramps. |
| EEVEE's back faces | A scene made for EEVEE is read through the output EEVEE uses, and materials with backface culling let light and view through from behind, as Cycles ignores that switch: Gaku's walls were black inside the shells that draw their outlines. The file marks them single-sided. In a Cycles scene the switch is cleared, as Cycles shows both sides. |
| UV maps by another name | Joining parts matches UV maps by name, and textures read the first part's: parts whose map has another name lost their pictures. All of them now read a copy with one name. |
| What things are scattered on | An emitter that Blender doesn't draw (Instancing > Show Instancer > Render off) stays out once its instances are made real: Barcelona Pavilion's lilies lay on a white plate that hid the pool. |
| Colours with a 0 | Cycles' light is what a surface returns over its colour; a channel at 0 gets the mean of the other two. Pure orange and green had blue light, which smoothing spread to what is around them (pink petals and stone at the Barcelona Pavilion). The light bakes see a hundredth instead (`no_zero.py`). |
| Bumps that cost light | A bump steeper than the light falls on it returns less of it: Lynxsdesign's white sofas (a bump a metre high in the weave) give back a third. The lightmap has that loss, the page's averaged normal map does not, and the path tracer lit them white. Two small bakes of the scene's light, with bumps and without, give each baked material's loss (`bump_loss.py`); where it is a tenth or more it goes from the light into the colour, so the live view stays as it was. Tests: `blender -b --factory-startup --python interop/web/test_bump_loss.py`. |
| Specular level | A baked material keeps its Specular IOR Level (`KHR_materials_specular`), which used to fall back to 0.5: Italian Flat's carpet is at 0.1, its walls and frames at 0.35. Where a texture drives it, it is baked in the free channel of the roughness/metal bake and the material gets its mean. |
| Parts without a material | Get the matte light grey Cycles draws them in. They used to go out without light and showed as a flat grey (a wall and six posts of the Barcelona Pavilion). |
| Light portals | An area light set as Portal gives no light, it tells Cycles where the sky comes in: it stays out of `scene.json`. Render lit Italian Flat and Lynxsdesign with 4 and 8 extra lamps, several times too bright. |
| Water | A Glass BSDF lying flat over at least 2% of the scene's footprint goes into `planar.materials`, like wet ground: the viewer mirrors the scene in it (`planar.py`). |
| Colours over 1 | Diffuse and translucent layers added up can return more light than falls on them (the lilies: 0.8 and 0.7). The colour is scaled to fit its image and the rest goes into the lightmap; cut off channel by channel, the petals came out dark and pink. |
| Static scenes | The file shows the frame the bakes used (the glTF exporter goes to frame 0 unless told otherwise), parts parented to a bone stay in the pose, and a curve whose nodes make a mesh comes out once, not twice in one place. |
| Where the texels go | With `--orbit-limit`, each island of the atlas gets texels by the size it has on screen, from the film's camera and as far as the viewer lets one turn (`density.py`); what no viewpoint sees gets little. By area alone, Italian Flat's other rooms had 90 times the texels of the cushions in front. `--no-density-view` goes back to area, `--density-path` follows a film's camera path. |
| Texture sizes | `--max-tex` (2048) is for the scene's own pictures. Baked colour pages keep the `--atlas` size, normal and roughness/metal pages half of it. |
| View layers | A file left on a view layer that doesn't render is converted from the first one that does (the Barcelona Pavilion's spare layer replaces every material). |
| Two-sided paper | An open sheet whose material reads Backfacing (another colour on its back) and whose normals point away from the film camera is turned over before the bakes, or its light is baked on the side nobody sees (DOGWALK's patches of snow were black). Backfacing still answers as before. A sheet in one mesh with its outline shell is taken out of it first: Gaku's parasol, closed by the shell, was lit from its other side and came out white. |
| Parts some rays don't see | A part switched off for shadow, diffuse or transmission rays stays so once it is joined into the bake proxy (`rays.py`): the window panes of Italian Flat, Lynxsdesign and Classroom are, so that daylight comes in. |
| Active colour attribute | A Color Attribute node without a name reads the mesh's active one, which has another name on another part; it is copied under one name before the parts are joined. |
| Linked libraries | Collection instances from a linked library (Classroom's desks and lamps) are made real and then made local: linked meshes and materials are read-only, so the older-shader fold and the material bakes never reached them (the desks baked grey). |
| Faces seen from behind | `facing.py`: Cycles' camera shades both sides of a face, a bake lights only the front. Cozy Kitchen's milk, the caps of Classroom's window posts and Rain After Midnight's pavement were modelled inside out and baked black. Before the atlas is made, each patch of faces is checked with rays from the film's camera and, for what it can't see, from the viewer's orbit; patches seen mostly from behind are turned round. Glass doesn't block those rays and isn't turned. Tests: `python3 interop/web/test_facing.py` (needs numpy). |
| Atlas packing | Faces hidden in edit mode are revealed before unwrapping (they kept their own UVs on top of the packed ones). Islands are scaled by their object's transform after `average_islands_scale` (which measures each mesh in its own space: Cozy Kitchen's ropes at 0.003 took most of the page and the scaled-up walls got under a texel). Packing tries a fixed pixel margin, then smaller convex margins, and only then margins that scale with each island (those left 96% of a 2,000-object page empty); anything still outside 0..1 is fitted back uniformly. A packing that lays one object's islands on another's is passed over for the next (DOGWALK's icy path wore patches of bark). |
| Lightmap coordinates | The lightmap bakes on a proxy that joins the page's objects, which turned materials' Object and Generated coordinates into the proxy's: the Monster's softboxes, whose strength follows an object-space gradient, gave off almost nothing and the room baked at a quarter of Cycles' light. Like the material bakes, the lightmap bake now reads per-part coordinates, for the proxy and every mesh around it. |
| Sharper light | Islands keep 2 texels around them (`--margin`): 8 left 98% of Cozy Kitchen's page to the gaps between its 35,515 islands. The empty texels take the colours around them, so the denoiser and smaller mip levels don't mix black in. |
| Long islands | The packer makes room for the longest island: the Barcelona Pavilion's terrace, one strip, left 91% of the page empty and the stone wall without its joints. The few islands that would be longer than the page once the rest fills half of it are made shorter (`shorten` in `density.py`); its page went from 8.6% to 45.8% used. |
| See-through materials | A material whose nodes can be see-through went out blended as a whole, and browsers draw blended faces without depth: Gaku's church, roof tiles and chairs were painted over by what stands behind them (all its 35 materials can fade; DOGWALK's 26 too). Each face is now sorted by the opacity baked on it (`cutouts.py`): solid ones get an opaque copy of the material, cut-outs an alpha test, the rest stays blended. Foliage that is mostly there but nowhere solid carries `nb_layers` in the material's extras, for the viewer to draw with depth. |
| Textures with nothing plugged in | Procedural textures read Generated then, so in the bake proxy they get their own part's (their sockets hide the value for that reason, and were passed over for it: grain came out as wide as the whole scene is to the part). White noise doesn't. Fine grain wants more `--mat-samples`. |
| EEVEE's occlusion | EEVEE's Ambient Occlusion looks for what is in the way in the picture only and darkens little more than creases: 0.91 on average over Gaku's frame, where Cycles says 0.44. For a file made for EEVEE the node answers at 0.15 of Cycles' strength. |
| Edges of cut-outs | A texel half on a cut-out averaged the colour with the black of its see-through part, a grey line along DOGWALK's icy path. The colour there is that of the visible part alone. |
| No lightmap to bake | A page on which nothing reflects light (Gaku's hand-painted shading ends in emission) skips the light passes; they would all come out black. |
| Light on small islands | The denoiser can't help an island a few texels wide (Italian Flat's cushions unwrap into 8,600 pieces and stayed speckled). The light of islands narrower than 24 texels is averaged where they lie in the scene, over about six texels of the same orientation (`near_light.py`). |
| Light noise | The baked light goes through OIDN with the surface normals as its guide; without them it left the noise of whole patches in. Keyframes on the scene's random seed are dropped, or every bake pass has the same noise (Classroom: 11 passes counted as one). |
| Damaged passes | `bake_checks.py`: when another process's crash resets the GPU, Metal drops this one's command buffers, and a light pass can come back with part of its light missing, in patches or a little nearly everywhere. Passes are compared with the median of the first three; one that lacks more than 1% is baked again with the same seed, then on the CPU. The bake that tells which materials emit has no margin (averaged material numbers past the islands' edges made it mark all of them). Tests: `python3 interop/web/test_bake_checks.py` (needs numpy). |

## Measuring

```sh
blender -b --disable-autoexec scene.blend --python interop/web/reference.py -- --frame 1 --height 720 --out refs/scene
blender -b --python interop/web/score.py -- refs/scene/cycles.png web-raster.png web-pt-256.png
```

`reference.py` renders the film camera with the scene's own engine (`original.png`) and with Cycles
(`cycles.png`); `score.py` gives PSNR / SSIM / mean-luma ratio of browser captures against them.

## Not carried over (yet)

- Python-driven animation (frame-change handlers) — the scene is shown at the converted frame.
  Keyframes, drivers and constraints are sampled (`--anim`).
- Volumes (fog, smoke), hair/curves rendered as strands, displacement, shadow catchers, light linking.
- Scenes with hundreds of thousands of small parts in view: `--pages` spreads them over several atlases;
  `--materials simplify` keeps photo textures (UV or world-space triplanar) and `--bake-near` bakes only what
  the film camera sees close up (still experimental).
- EEVEE-only looks (bloom, light probes, Specular BSDF, screen-space effects) and compositor work (masked
  exposure, glare): the conversion shows what Cycles renders.
- In the path tracer: triplanar textures (mean colour), screen-space effects, bloom.
