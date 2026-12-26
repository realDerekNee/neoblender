<!-- results:hero -->
<p align="center">
  <img src="docs/images/readme/hero-zh.jpg" width="100%" alt="NeoBlender 在本次测试中最快的场景达到 Cycles 的 3.7 倍速度。Spring（Blender Studio）第 5 帧，2164×1080，左侧 NeoBlender 用时 3.5 s，右侧 Cycles 用时 12.8 s。">
</p>

<p align="center">Spring 的 Cycles 计时采用固定 32 样本，关闭自适应采样和降噪。计时后对横幅两侧作相同降噪。 <a href="docs/images/readme/compare-zh.jpg">查看降噪前的对比</a></p>
<!-- /results:hero -->

<h3 align="center">给 AI Agent 用的路径追踪渲染器，逐个场景和 Blender Cycles 实测对比。</h3>

<p align="center"><a href="README.md">English</a> · <a href="#快速上手">快速上手</a> · <a href="#跑分">跑分</a> · <a href="#功能清单">功能清单</a> · <a href="SKILL.md">Agent 技能说明</a> · <a href="docs/ARCHITECTURE.md">架构</a></p>

<!-- results:scoreboard -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/scoreboard-zh-dark.svg">
  <img src="docs/images/readme/scoreboard-zh-light.svg" width="100%" alt="10 个场景中 5 个同画质快过 Blender Cycles。Spring 3.68×、手机 2.12×、Classroom 1.24×、Monster 1.24×、Junk Shop 1.04×、香水：200% 细节未过、巴塞罗那馆：噪声和偏差超限、独行僧：慢于 Cycles，噪声和偏差超限、赛车：未完成（部分合成输入不受支持）、扫描地貌：未完成（部分几何查询不受支持）。">
</picture>
<!-- /results:scoreboard -->

<!-- results:compare -->
<!-- /results:compare -->

<!-- results:records -->
<!-- /results:records -->

<!-- results:firstframe -->
<!-- /results:firstframe -->

<!-- results:film -->
<!-- /results:film -->

<p align="center"><a href="#这个版本怎么测的">计时口径 →</a></p>

## 它是什么

NeoBlender 用一个 Rust 程序提供命令行工具、MCP 服务和 HTTP 服务。它生成水密网格、骨骼和关键帧动画，再用一个按 Blender Cycles 着色规则对齐的路径追踪器渲染，可以跑在 Apple GPU（Metal）、NVIDIA GPU（OptiX + CUDA）或 CPU 上。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/readme/flow-zh-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/readme/flow-zh-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/flow-zh-dark.svg">
  <img src="docs/images/readme/flow-zh-light.svg" width="100%" alt="三种入口：NeoBlender DSL（.nb）、你的 bpy 脚本（.py，原生运行）、运行中的 three.js 网页（WebGL 捕获）。同一套场景 IR：网格内核、骨骼、动画、检查。导出：图片和视频（PNG、MP4/GIF、SVG 图纸）、3D 文件（.glb、.usda、.obj、.stl、.3mf），以及经 Blender 的原生 .blend（可选）。">
</picture>

**给谁用**

- **要做 3D 的 AI Agent**（Claude Code、Codex 等）：产品图、机械零件、室内、动画讲解、分镜预演。每条命令都回 JSON；渲染之前，内置检查就会告诉 Agent 网格是否水密、零件之间是否贴合、镜头是否框住了主体。
- **手上有 bpy 脚本和渲染任务的团队**：想更快、无界面，不用守着一个 GUI 进程。
- **跑在 NVIDIA 或 Apple 硬件上的渲染流水线**：想用更少的时间出和 Cycles 一样的图。

**用 NeoBlender 做的图**，每张一条命令：

<table>
  <tr>
    <td width="50%" align="center"><img src="docs/images/readme/work-product.jpg" alt="面霜罐、磨砂滴管瓶和绿色软管放在石材和石膏台上，一道窗光斜穿画面。"><br><sub><b>护肤品静物：窗光</b><br>1600×1000, 256 spp · M4 Pro 上 <b>5.5 秒</b></sub></td>
    <td width="50%" align="center"><img src="docs/images/readme/work-interior.jpg" alt="简约客厅：沙发、落地灯、圆几；低角度的阳光从高窗照进来，在橡木地板和墙上留下光斑。"><br><sub><b>午后阳光的客厅</b><br>1600×1000, 64 spp · M4 Pro 上 <b>1.9 秒</b></sub></td>
  </tr>
  <tr>
    <td width="50%" align="center"><img src="docs/images/readme/work-machine.jpg" alt="拉丝铝行星齿轮箱，盖子放在一边，太阳轮上一圈黄绿色点缀。"><br><sub><b>行星齿轮箱：拉丝铝</b><br>1600×1000, 64 spp · M4 Pro 上 <b>0.9 秒</b></sub></td>
    <td width="50%" align="center"><img src="docs/images/readme/work-robot.jpg" alt="石墨色底座上的白色工业机械臂，伸向一排玻璃块，深色影棚。"><br><sub><b>工业机械臂（IK 与 Blender 一致）</b><br>1600×1000, 64 spp · M4 Pro 上 <b>2.4 秒</b></sub></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img width="50%" src="docs/images/readme/work-arch.jpg" alt="平屋顶玻璃展亭，木质核心筒，倒映在黄昏天空下的水池里。"><br><sub><b>黄昏的玻璃展亭</b><br>1600×1000, 64 spp · M4 Pro 上 <b>2.3 秒</b></sub></td>
  </tr>
</table>

每张图都是一条 `neoblender eval` 命令；时间是整条命令（启动、建模、路径追踪、降噪、写 PNG），在 Mac mini M4 Pro（Metal）上冷启动 3 次取中位数。场景和命令：[docs/images/readme/scenes](docs/images/readme/scenes)。

## 为什么用 NeoBlender

| | 无界面 Blender | NeoBlender |
|---|---|---|
| **同画质渲染时间** | Cycles = 1 倍 | <!-- results:why-inline -->10 个场景中 5 个同画质更快（[见跑分](#跑分)）<!-- /results:why-inline --> |
| **启动** | 每个任务起一个 Blender 进程，或自己管一个常驻进程 | `neoblender daemon` 让 GPU 保持热状态（法兰出图 82.0 → 50.6 毫秒）|
| **给 Agent 的输出** | 文本日志 | 每条命令一个 JSON：产物路径和大小、检查结果、错误码和修复提示 |
| **Agent 接入方式** | 自己包一层 `blender -b --python` | 命令行 `--json`、MCP 服务（5 个工具，约 1,370 个 schema token）、HTTP 服务、[SKILL.md](SKILL.md)、[GBNF 语法](grammar/neoblender.gbnf) |
| **Agent 要写的代码** | bpy，每题 532–785 token | DSL，每题 177–244 token，一次写对 98.6–100% |
| **现有 bpy 脚本** | 能跑 | 支持的部分原生跑（346/363），比常驻的 Blender 快 1.04–4.63 倍；其余自动交给真 Blender |
| **和 Blender 的兼容** | — | 着色对齐 Cycles（两边收敛图相差 52–58 dB），IK 和 Blender 误差小于 0.001 毫米，可导出原生 `.blend` 给人手改 |
| **界面** | 有，无界面跑时用不上 | 没有；Blender 是可选的 |

## 快速上手

需要稳定版 Rust 和 Python 3（macOS 上还要 Xcode 或 Command Line Tools）。Blender 5.x 是可选的：导出 `.blend`、用 Cycles 渲染、以及 NeoBlender 原生跑不了的 bpy 脚本才用到它。出 MP4 需要 FFmpeg。

**1. 编译**

```bash
git clone --branch main https://github.com/realDerekNee/neoblender.git
cd neoblender
# On macOS select the SDK matched to the active developer toolchain.
if [ "$(uname -s)" = Darwin ]; then export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"; fi
cargo build --release -p neoblender-cli --bin neoblender
export PATH="$PWD/target/release:$PATH"
neoblender doctor        # GPU backend, denoisers, Blender, AgX LUT
```

Apple 芯片上用 Metal，其他机器默认用 CPU。NVIDIA 显卡（Linux、Windows）编译时加 `--features cuda`，见 [docs/NVIDIA.md](docs/NVIDIA.md)。

**2. 渲染第一张图**

```bash
mkdir -p out
neoblender eval examples/02_studio_product_turntable.nb --pathtrace out/turntable.png -W 1280 -H 720 -s 16
```

再写一个自己的场景。DSL 描述的是零件和它们的位置关系，不用写顶点：

```bash
cat > out/quick.nb <<'NB'
units("m")
base = box(1.4, 0.8, 0.12) | bevel(0.02) | ground() | material("walnut")
part = box(0.7, 0.5, 0.12) | cut(cyl(0.09, 0.4, segs=32), at=[(-0.2,0,0),(0.2,0,0)]) | bevel(0.008) | on(base) | material("brushed_steel")
glass = sphere(0.16) | on(part) | material("clear_glass")
env("studio_softbox", strength=1.2)
cam("hero", frame="all", angle=(38,25), fill=0.8)
timeline(fps=24, frames=48)
turntable(part, 0..48, deg=180)
NB
neoblender eval out/quick.nb --lint --json --out out/quick.glb --pathtrace out/quick.png -W 960 -H 540 -s 16
neoblender eval out/quick.nb --json --mp4 out/quick.mp4 --mp4-pathtrace -W 640 -H 360 -s 8
```

第一条检查模型（水密、贴合、取景）、导出 `.glb` 并渲染一张静帧；第二条把 49 帧全部路径追踪成 MP4（M4 Pro 上约半秒）。

**同一张图，试三种布光**

<table>
<tr><td width="33%"><img src="docs/images/meridian-gold.png" alt="天球仪，柔和金光"></td><td width="33%"><img src="docs/images/meridian-amber.png" alt="天球仪，橙色逆光"></td><td width="33%"><img src="docs/images/meridian-violet.png" alt="天球仪，紫蓝补光"></td></tr>
<tr><td align="center">柔和金光</td><td align="center">橙色逆光</td><td align="center">紫蓝补光</td></tr>
</table>

原生 CLI 将[天球仪](examples/06_meridian_lightmix.nb)的主光、补光、轮廓光和环境光分层保存在一个 EXR 里。改[调光参数](examples/06_meridian_edits.jsonl)后，只需重跑第二条命令。

```bash
mkdir -p out
NB_DISABLE_METAL=1 NB_OIDN_DEVICE=cpu neoblender eval examples/06_meridian_lightmix.nb \
  --device cpu -W 480 -H 288 -s 96 --look agx-punchy \
  --lightmix out/meridian.exr --exr-compression zip --pathtrace out/original.png
NB_DISABLE_METAL=1 NB_OIDN_DEVICE=cpu neoblender relight out/meridian.exr \
  --batch examples/06_meridian_edits.jsonl --out out/looks --json
```

每行参数都从同一份原始照明开始，按顺序生成 `edit_0.png`、`edit_1.png` 和 `edit_2.png`。亮度用数字，颜色用 RGB 三个倍率。移动灯、改材质或换相机后，需要重新采集。详见 [LightMix 用法](docs/CPU_RENDERING.md#light-groups)。

**3. 跑一个 bpy 脚本**

```bash
cat > out/hello_bpy.py <<'PY'
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.5))
block = bpy.context.active_object
bevel = block.modifiers.new("Bevel", "BEVEL")
bevel.width = 0.08
bevel.segments = 4
bpy.ops.object.modifier_apply(modifier="Bevel")

steel = bpy.data.materials.new("Steel")
steel.use_nodes = True
bsdf = steel.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.8, 0.8, 0.82, 1.0)
bsdf.inputs["Metallic"].default_value = 1.0
bsdf.inputs["Roughness"].default_value = 0.25
block.data.materials.append(steel)

bpy.ops.mesh.primitive_plane_add(size=6.0)

bpy.ops.object.light_add(type="AREA", location=(2.0, -2.0, 3.0))
bpy.context.active_object.data.energy = 400.0

bpy.ops.object.camera_add(location=(3.2, -3.2, 2.4), rotation=(1.1, 0.0, 0.785))
bpy.context.scene.camera = bpy.context.active_object
PY
neoblender bpy out/hello_bpy.py --native-only --json --out out/hello.glb --pathtrace out/hello.png -W 640 -H 480 -s 16
```

全程不启动 Blender。加了 `--native-only` 时，脚本超出原生支持范围会直接说明原因。比如修改器没应用就导出 GLB，结果会和 Blender 导出器不一样，所以它宁可拒绝也不猜；这个脚本先应用倒角就是这个原因。去掉 `--native-only`，这类脚本会自动交给真 Blender；`--blender-only` 强制用 Blender，方便对照。也可以试试 `neoblender bpy examples/05_bpy_compat.py --native-only --pathtrace out/bpy.png`。

**4. 接到 Agent 上**

```bash
# Claude Code: add the MCP server to this project (.mcp.json), then approve it when Claude Code starts
claude mcp add --scope project neoblender -- "$PWD/target/release/neoblender" mcp

# Any other MCP client: command = /path/to/neoblender, args = ["mcp"] (stdio)

# Agents with a shell can call the CLI directly; give them SKILL.md (also: neoblender skill)
neoblender eval out/quick.nb --lint --json --out out/model.glb

# HTTP worker on 127.0.0.1
neoblender serve --port 8765 &
curl -s localhost:8765/health
curl -s -X POST localhost:8765/eval -d '{"code":"part = box(0.6,0.4,0.1) | cut(cyl(0.08,0.3)) | ground()\ncam(\"hero\", frame=\"all\")"}'
curl -s -X POST localhost:8765/render -d '{"mode":"pathtrace","width":640,"height":360,"samples":16}' -o out/http.png

# Many renders in a row: keep one warm process (identical output, fewer milliseconds)
neoblender daemon start
```

MCP 服务提供 5 个工具：`nb_eval`（一次调用完成建模、检查、预览和导出）、`nb_observe`（场景变化、单个零件的拓扑/贴合/取景、导出检查、测量、与参考图比对）、`nb_render`（预览、动画缩略图、路径追踪、Cycles/EEVEE、MP4）、`nb_blend`（查看或写出 `.blend`，受控的 bpy）、`nb_tx`（快照 / 回滚）。上面所有命令都为这一页在 Mac mini M4 Pro 上实际跑过。

## 跑分

### 12 月 21 日全部十个测试场景

五个场景通过画质检查且用时更短，三个场景未通过画质检查，两个未完成。表格记录的是特定版本的热帧耗时。**各场景的 Cycles 设置有差异**，这些倍数无法预测两个渲染器都开默认设置时的速度。[查看各项设置](#这个版本怎么测的)。

<!-- results:suite-table -->
| 场景 | Cycles | NeoBlender | 同画质倍数，或没过的原因 |
|---|---:|---:|---|
| Spring（Blender Studio 制作场景） | 12.8 s | 3.5 s | **3.68×** |
| 手机（产品布光与高光） | 1,507 ms | 712 ms | **2.12×** |
| Classroom（室内间接光） | 3.0 s | 2.4 s | **1.24×** |
| Monster（毛发与场景照明） | 1,917 ms | 1,550 ms | **1.24×** |
| Junk Shop（Blender Studio 制作场景） | 2.4 s | 2.3 s | **1.04×** |
| 香水（玻璃、暗部与倒影） | — | — | 200% 细节未过 |
| 巴塞罗那馆（建筑、阳光与玻璃，没调过） | — | — | 噪声和偏差超限 |
| 独行僧（室内外与曝光，没调过） | — | — | 慢于 Cycles，噪声和偏差超限 |
| 赛车（车漆与反射，没调过） | — | — | 未完成（部分合成输入不受支持） |
| 扫描地貌（风景与地貌，没调过） | — | — | 未完成（部分几何查询不受支持） |

**机器**：Mac mini M4 Pro（20 核 GPU，64 GB）。**引擎**：NeoBlender Metal 对 Cycles Metal，Blender 5.3.0。**同画质门槛**：对照同一张高样本 Cycles 参考图，噪声不高于 Cycles，整图偏差 ≤2%（每通道 ≤3%）。**版本**：FREEZE-2 `9ef956ac45db03830974ec944cadf104a9fc4a34`（`explore/renderer-integrated`），所有场景同机同批。
<!-- /results:suite-table -->

<!-- results:scene-credits -->
**场景来源与授权**

- Spring：© Blender Foundation | cloud.blender.org/spring，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，[出处](https://studio.blender.org/projects/spring/pages/about/)
- Classroom：作者 Christophe Seux，[CC0](https://creativecommons.org/publicdomain/zero/1.0/)，[出处](https://web.archive.org/web/20250529132156/https://www.blender.org/download/demo-files/)
- Monster：Monster Under the Bed，作者 Metin Seven，基于 Blake Stevenson 的 2D 概念图，CC BY，[出处](https://web.archive.org/web/20250529132156/https://www.blender.org/download/demo-files/)
- Junk Shop：The Junk Shop，作者 Alex Treviño，原始概念 Anaïs Maamar，CC BY，[出处](https://download.blender.org/archive/gallery/blender-splash-screens/blender-2-81/)
- 巴塞罗那馆：Barcelona Pavillion，eMirage 的建筑可视化示例，CC BY，[出处](https://web.archive.org/web/20250529132156/https://www.blender.org/download/demo-files/)
- 独行僧：Lone Monk，作者 Carlo Bergonzini / Monorender，CC BY，Lone Monk .blend, README text block: “CC-BY | Creator: Carlo Bergonzini / Monorender”
- 赛车：Racing Car，作者 Pokedstudio，CC BY-SA，[出处](https://web.archive.org/web/20250529132156/https://www.blender.org/download/demo-files/)
- 扫描地貌：Scanlands，作者 Piotr Krynski，CC BY-SA，[出处](https://web.archive.org/web/20250529132156/https://www.blender.org/download/demo-files/)

横幅将 Spring 同一帧的两张渲染图裁切、降噪、拼接并加上标注。画质评测使用降噪前的输出。
<!-- /results:scene-credits -->

### 这个版本怎么测的

- **四个工程场景。** [Spring](https://github.com/realDerekNee/neoblender/blob/4626229d5bd0a48913369483e6342d6ee4f376af/reports/renderer-integrated/r14/final2/final/huge/spring/cycles/result.json)、[Junk Shop](https://github.com/realDerekNee/neoblender/blob/4626229d5bd0a48913369483e6342d6ee4f376af/reports/renderer-integrated/r14/final2/final/huge/junk/cycles/result.json)、[Classroom](https://github.com/realDerekNee/neoblender/blob/4626229d5bd0a48913369483e6342d6ee4f376af/reports/renderer-integrated/r14/final2/final/huge/classroom/cycles/result.json) 和 [Monster](https://github.com/realDerekNee/neoblender/blob/4626229d5bd0a48913369483e6342d6ee4f376af/reports/renderer-integrated/r14/final2/final/huge/monster/cycles/result.json) 的 Cycles 都固定每像素 32 个样本，关闭自适应采样和渲染降噪。四景各跑三次，去掉第一次，取两次热帧的中位数。[NeoBlender 四景均用 12 样本](https://github.com/realDerekNee/neoblender/blob/4626229d5bd0a48913369483e6342d6ee4f376af/reports/renderer-integrated/r14/final2/final/hot.csv)。前两景执行工程合成，后两景开启 OIDN 降噪。
- **手机。** [Cycles](https://github.com/realDerekNee/neoblender/blob/4626229d5bd0a48913369483e6342d6ee4f376af/reports/renderer-integrated/r14/final2/final/stills/phone_dark/cycles/record.json) 开启自适应采样，阈值 0.05，上限 256，并开启 Open Image Denoise。[NeoBlender](https://github.com/realDerekNee/neoblender/blob/4626229d5bd0a48913369483e6342d6ee4f376af/reports/renderer-integrated/r14/final2/final/phone_dark-trials.csv) 的阈值为 0.017，上限 144，也开启降噪。请逐行对比时间。
- **版本和硬件。** [完整记录](https://github.com/realDerekNee/neoblender/blob/4626229d5bd0a48913369483e6342d6ee4f376af/reports/renderer-integrated/r14/final2/README-DATA.md) 对应 FREEZE-2 `9ef956ac`，同一台 Mac mini M4 Pro，GPU 任务依次运行。
- **比同画质，不比同采样。** 两边对同一张高样本 Cycles 参考打分：NeoBlender 的噪声不能高于 Cycles，整图偏差不超过 2%，每个通道不超过 3%。
- **物理。** FREEZE-2 自己复跑了物理审查：CPU 和 Metal、产品档和严格档各 45/45，小灯各 6/6。更完整的审查跑在上一个冻结版 FREEZE `556902f7` 上：1,000 个随机场景对拍 Cycles 5.3 CPU，开间接钳制（R5 设置）979/987（99.19%）通过，关掉钳制（R6）929/987（94.12%）；白炉 9/9；固定预算空间检查 7/9（两张折射图仍超限）。

报告：`neoblender-renderer/integrated/r14/final2/`（README-DATA.md、TESTS.md），以及 `explore/physics-audit` 的 `bench/physics/r12/REPORT.md`。

<!-- results:records-table -->
<!-- /results:records-table -->

<!-- results:records-note -->
<!-- /results:records-note -->

### 上一代引擎（v0.2-dev）：三档画质，Apple 和 NVIDIA

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/chart-speed-zh-dark.svg">
  <img src="docs/images/readme/chart-speed-zh-light.svg" width="100%"
       alt="条形图：六个场景、三档画质下，NeoBlender 在 Apple M4 Pro 和 NVIDIA RTX PRO 6000 上比 Cycles 快多少倍。">
</picture>

RTX PRO 6000 上，NeoBlender 高画质比 Cycles 快 3.2–5.7 倍（中档 4.1–6.2 倍，预览 4.6–7.1 倍）。Mac 上预览快 5.3–7.4 倍、中档快 2.3–4.5 倍，但高画质**只快 1.3–2.7 倍**。原因在降噪器：到 128 spp 这一档，Mac 上的 NeoBlender 要用高质量的 OIDN 网络，它在 CPU 上跑（720p 一张约 0.6 秒），而 Metal 上自带的 GPU 网络只有 OIDN 的 "fast" 权重；NVIDIA 上用的是跑在 GPU 上的 OptiX 降噪。下一步是把 OIDN 高质量权重搬到 Metal 上跑。

<details>
<summary>数据表</summary>

| 场景 | Mac 预览 | Mac 中档 | Mac 高画质 | NVIDIA 预览 | NVIDIA 中档 | NVIDIA 高画质 |
|---|---:|---:|---:|---:|---:|---:|
| 玻璃（`q01`）| 5.37× | 3.38× | 2.03× | 5.6× | 4.2× | 3.5× |
| 焦散（`q02`）| 5.33× | 3.40× | 1.48× | 5.1× | 4.5× | 5.7× |
| 产品转台 | 6.05× | 4.49× | 2.71× | 4.6× | 5.0× | 4.3× |
| 机械臂 | 7.38× | 4.20× | 2.23× | 7.1× | 6.2× | 3.5× |
| 精密法兰 | 7.09× | 3.82× | 2.08× | 5.5× | 4.1× | 3.2× |
| 展亭 | 5.76× | 2.30× | 1.26× | 5.4× | 4.5× | 3.2× |

Mac：Mac mini M4 Pro（14 核 CPU、20 核 GPU），NeoBlender Metal 对 Cycles Metal（Blender 5.3.0，MetalRT）。玻璃、焦散：第 16 轮，合入英伟达第 5 轮后 NeoBlender 一侧重跑过。转台、机械臂、法兰、展亭：12-16 重跑，此前它们的相机拉宽到所有物体都在 16:9 画面内，法兰的螺栓也改成坐进孔里（v0.2-dev e7f56da）。NVIDIA：RTX PRO 6000 Blackwell（96 GB），NeoBlender OptiX + CUDA 对 Cycles OptiX，英伟达第 3 轮（提交 3527c95），这四个场景用的还是改之前的相机和螺栓（没有重跑）。Mac 高画质档的实际耗时举例：转台 2.04 秒对 5.54 秒，机械臂 0.87 秒对 1.93 秒，展亭 1.43 秒对 1.80 秒。
</details>

### 计时怎么保证公平

- **比同画质，不比同采样数。** 两个渲染器各自把每个场景渲到 16384 spp，每张图都对**自己的**收敛图算 PSNR。三档画质定义为 NeoBlender 默认设置在 4、16、128 spp 时达到的 PSNR。每一档里，两边各取达到这个画质最快的配置：固定采样或自适应采样、任一种降噪器（Cycles：OIDN 或 OptiX；NeoBlender：Metal NN、OIDN 或 OptiX），在实测点之间按对数时间插值。
- **同一台机器，两边都是热状态。** 两边都是 1280×720。NeoBlender 在同一进程内渲染；Cycles 在同一个 Blender 进程里、开持久数据渲染，两边都不算启动时间。Mac 上每段计时开始前，确认没有别的进程占用超过 150% CPU、1 分钟负载低于 6；12-16 那次重跑还在计时期间每 10 秒检查一次，期间有别的进程超过这个占用就作废重跑。
- **两个渲染器收敛到同一张图。** 收敛图相差：法兰 57.9 dB、机械臂 56.4、展亭 54.8、玻璃 53.1、焦散 52.2 dB。转台按设计不同（36.6 dB）：花瓶完全贴在底座上的地方 Cycles 会发黑，NeoBlender 对齐的是 10 微米间隙的参考图（见 [PBR_PARITY.md](docs/PBR_PARITY.md)）。
- **场景都是本项目自己的。** 六个场景都来自本仓库（`bench/scenes/`、`examples/`），只用 NeoBlender 原生能渲的功能；复杂着色节点图、毛发、粒子等会交给 Blender 的功能不在对比里，也还没有第三方或 Blender 官方演示场景。
- **先修掉了两个让 Cycles 吃亏的测量问题**（Mac 那一轮）：Blender 5.x 里 `sample_offset` 必须同时打开 `use_sample_subset` 才生效，修之前分块渲的 Cycles "16384 spp" 参考图实际只有约 1024 spp；另外 Cycles 直接出图带抖动，对着不带抖动的参考图算，PSNR 被封顶在约 53.6 dB。两处修完后 Cycles 高画质档的分数上升，NeoBlender 的倍数随之下降，图表里是修正后的数字。

自己重跑：Mac 上 `python3 bench/mac_vs_cycles.py --out DIR`，NVIDIA 机器上 `python3 bench/nvidia_vs_cycles.py --out DIR` （编译步骤写在脚本开头）。

### 和 Cycles 是同一张图

<table>
  <tr>
    <td><img src="docs/images/readme/split-q02_caustics.jpg" alt="焦散场景：线左边是 Cycles，右边是 NeoBlender，焦散光斑跨过分界线没有可见的变化。"></td>
    <td><img src="docs/images/readme/split-03_robot_arm_ik.jpg" alt="机械臂场景：左半 Cycles，右半 NeoBlender。"></td>
  </tr>
</table>

线左边是 Cycles，右边是 NeoBlender，都是收敛图。NeoBlender 对齐 Cycles 的规则（GGX 多重散射、玻璃、分层、光源采样、接触）连同测试都写在 [docs/PBR_PARITY.md](docs/PBR_PARITY.md)。CPU、Metal、NVIDIA 三个后端渲出同一张图：GPU 对 CPU 的一致性测试要求超过 50 dB。

### 动画

<p align="center"><img src="docs/images/readme/anim-nvidia.jpg" width="80%" alt="转台动画第 0、30、60 帧：NeoBlender 8 spp 每帧 24.3 毫秒，旁边是 Cycles 32 spp 每帧 290 毫秒。"></p>

动画会把场景留在 GPU 上，每帧只更新动了的部分。RTX PRO 6000 上，转台 8 spp 每帧 **24.3 毫秒**；Cycles 达到同样画质要每帧 182 毫秒：**快 7.5 倍**（64 spp 画质下快 7.2 倍）。机械臂场景里，Cycles 最低档（16 spp）的画质就已经超过 NeoBlender 8 spp，所以那里最多快 9.4 倍；64 spp 画质下快 3.9 倍。Mac 上 61 帧 640×480 的转台动画 12 spp 共 1.6 秒。（NVIDIA 这几帧还是转台改之前、离得更近的相机。）（Cycles 那一列花瓶底部偏暗，就是上面说的完全贴合处的差别。）

### 延迟

| | 之前 | 现在 |
|---|---:|---:|
| 全新的 NVIDIA 机器上第一次出图（没有 OptiX 缓存），转台 / 玻璃 / 机械臂 | 10.5 / 5.6 / 4.6 秒 | **2.1 / 2.0 / 2.0 秒** |
| Mac，单次命令行出图，冷进程对 `neoblender daemon`：法兰 640×480、16 spp | 82.0 毫秒 | **50.6 毫秒** |
| 同上，转台 | 125.7 毫秒 | **73.3 毫秒** |
| 同上，`render` 一个存好的场景 IR | 50.6 毫秒 | **15.4 毫秒** |

Agent 经常在全新的沙箱里启动，冷启动和热状态一样重要。常驻进程在跑时，`eval` 和 `render` 会转给它，输出文件和 JSON 逐字节相同。

### 原生跑你的 bpy 脚本

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/chart-bpy-zh-dark.svg">
  <img src="docs/images/readme/chart-bpy-zh-light.svg" width="100%"
       alt="条形图：每个 bpy 脚本的整条命令耗时，NeoBlender 原生 66–82 毫秒，常驻 Blender 70–379 毫秒。">
</picture>

六个常见脚本，整条命令计时（含进程启动和 GLB 导出），对比的 Blender 已在常驻进程里热着（第 15 轮，MacBook，Blender 5.2.3）：快 1.04–4.63 倍，几何运算越多差距越大（打孔板 82 对 379 毫秒）。在 363 个不重复 bpy 脚本的语料上，原生能跑 **346 个（95.3%）**。这份语料不是独立的：它是 4 个 Claude 模型对下面 24 个评测任务写的 bpy 答案，加上参考答案和故意写错的变体；原生支持就是对着它做的，目前还没有留出集。所以 95.3% 说的是这类任务里 Agent 写出的脚本，不代表 bpy 整体。没过的 17 个里，16 个在真 Blender 5.3 里也报错（已删除的算子、4.0 的 `Specular` 接口、`Action.fcurves`、错误的 API 用法），真正还差的只有 1 个。每个原生通过的脚本都和真 Blender 的 GLB 输出逐个核对过。详见 [docs/BPY_COMPAT.md](docs/BPY_COMPAT.md)。

### Agent

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/chart-agents-zh-dark.svg">
  <img src="docs/images/readme/chart-agents-zh-light.svg" width="100%"
       alt="点图：各 Claude 模型一次写对的比例，DSL 98.6–100%，bpy 90.3–94.4%；条形图：每个答案的代码 token，DSL 177–244，bpy 532–785。">
</picture>

24 个任务（硬表面建模、场景摆放、材质/灯光/相机、含 IK 的动画），由 4 个 Claude 模型通过 Claude Code 分别用 NeoBlender DSL 和 bpy 各写一遍，每题 3 次。"通过"指代码跑通、实体几何和参考答案一致（体素 IoU ≥ 0.85），并且所有探针和检查项都过（孔径、圆角还是倒角、材质、灯光、相机、关键帧、IK 是否够到目标）。评测框架和完整结果：[bench/eval](bench/eval/README.md)，运行 `sub_v3`。任务和参考答案是为本项目写的；SKILL.md 和 lint 在两轮之间按这些任务的失败调整过，bpy 一侧的提示没变，没有重跑。所以 DSL 和 bpy 的差距是同分布内的结果，不是留出集上的。

一个全新的 Claude Code Agent 只拿到这份 README、[SKILL.md](SKILL.md) 和程序本身，4 个端到端任务全部完成（水密打孔板、从 DSL 拼写错误里自己恢复、导出带关键帧的 `.blend` 并逐条检查曲线、原生 bpy），其中 `.blend` 那一步是在禁止本地 socket 的沙箱里走通的。这 4 个任务就是第 15 轮 `.blend` 那步失败的同一组，修好后由一个模型重跑了一次。

## 功能清单

**建模**
- 基本体（`box`、`cyl`、`cone`、`prism`、`sphere`、`torus`、`capsule`、`plane`）、`extrude`、`revolve`、`loft`、`tube`，以及 `load` 导入 `.glb` / `.obj` / `.stl` 素材。
- 水密布尔运算（`cut`、`union`、`intersect`、`merge`）：双精度、双 BVH，接缝附近用广义环绕数兜底，每个结果都检查开放边和非流形边。
- 多段倒角和圆角（带布尔孔的面上也能做）、Loop 细分、加厚/抽壳、减面、镜像、线性和环形阵列、实例化。
- 不用写坐标的摆放（`ground`、`on`、`align`、`beside`、`fit`）和语义化选边（`top_rim`、`sharp`、`vertical` 等）。
- 检查：水密、亏格、体积、零件之间的穿插和悬空间隙、镜头覆盖和裁切、动画里的时间问题；没问题时不输出任何内容。

**动画和骨骼**
- 关键帧插值：线性、缓动、三次、贝塞尔、弹簧、弹跳、阶跃；`turntable`、`orbit_cam`、`dolly_cam`、`follow_path`、`oscillate`。
- 骨架的 FK 和 IK。IK 解算器是按 Blender 默认（Legacy）IK 的行为重新实现的：每一帧每根骨头和 Blender 自己的 IK 约束相差小于 0.001 毫米、0.0002°，极向目标和 `chain` 长度都包括在内。
- 带 1–4 个骨骼权重的蒙皮网格（来自 bpy）；约束 `track_to`、`copy_location`、`copy_rotation`、`limit_location`、`limit_rotation`。
- 路径追踪动画：增量 BVH 更新（每帧小于 0.3 毫秒）、快门运动模糊、抑制闪烁的时域滤波；输出 MP4 和 GIF；带运动轨迹的 3×3 动画缩略图用于快速检查。

**材质和渲染**
- Principled BSDF：多重散射 GGX 金属和电介质玻璃、透射、清漆、自发光、透明度，木纹/大理石/噪波/棋盘格/拉丝等程序纹理（解析法求凹凸），各向异性和噪波节点图（CPU 路径）。
- 面光、太阳光、点光、聚光；影棚、阴天、日落、霓虹等环境；景深；用光谱 MIS 的均匀雾；Blender 的 AgX 色彩变换（装了 Blender 时直接用它的 LUT）。
- 三种设备，同一张图：**Metal**（硬件光追，wavefront 或 megakernel）、**NVIDIA**（RT 核上的 OptiX + CUDA 着色，Turing 及更新，Linux 和 Windows 都能编译）、**CPU**（4 叉 BVH）。都用 Owen 扰乱的 Sobol 采样和自适应采样。
- 降噪器：手写的 Metal UNet（用 OIDN 自己的权重）、Intel OIDN、OptiX AI 降噪，以及 A-Trous 兜底。
- 3 毫秒的 CPU 影棚光栅预览（四视图或任意相机），在付出路径追踪的时间之前先看几何；带尺寸标注的四视图 SVG 图纸。

**bpy 兼容**
- `neoblender bpy script.py` 通过严格的捕获层把可信的 bpy 脚本转成同一套场景 IR：基本体、BMesh、修改器（阵列、倒角、加厚、减面、封闭网格布尔）、Principled 材质和简单的噪波节点图、灯光、动画相机、关键帧和动作、带权重和 IK 的骨架、glTF 导出。
- 不支持的调用绝不悄悄模拟：整个脚本交给真 Blender（加 `--native-only` 时告诉你原因）。`--check-native` 只检查不导出；`--ir` 把场景存下来给 `neoblender render` 用。

**导入导出**
- 纯 Rust：`.glb`（PBR、实例化、关键帧和骨骼动画）、`.usda`、`.obj`、`.stl`、`.3mf`、PNG、SVG、MP4/GIF（FFmpeg）。
- 经 Blender：原生 `.blend`（集合、共享网格、节点材质、骨架、IK 约束、F 曲线动作）、Cycles 和 EEVEE 渲染；`neoblender inspect file.blend` 把已有工程变成一份精简的 JSON 摘要。

**three.js 互通**
- `neoblender three import <网址|目录|index.html>` 在无界面 Chrome 里捕获一个正在运行的 WebGL 页面：求值后的几何、动画、贴图、相机背景、光照重放和雾，转成同一套 IR，可以用路径追踪器渲染或导出；`neoblender three export` 生成一个查看器。复现不了的特性会列在捕获结果里，不会悄悄近似。见 [interop/three](interop/three/README.md)。

**命令行和常驻进程**
- 一个程序：`eval`、`render`、`bpy`、`three`、`inspect`、`blender`、`daemon`、`doctor`、`mcp`、`serve`。
- `neoblender daemon start` 让 GPU、内核和降噪器保持热状态；同一版本、同样设置时 `eval`/`render` 自动转给它，否则在本进程里跑。`NEOBLENDER_DAEMON=auto` 按需自动拉起。

**接入 Agent**
- 每条命令都有 `--json`：stdout 只有一个 JSON（`schema: "neoblender-cli-v1"`），产物带真实路径、字节数和渲染统计，出错有错误码和修复提示，后面的步骤失败时前面已经写好的产物照样列出。
- MCP 服务（`neoblender mcp`，5 个合并工具，约 1,370 个 schema token）、HTTP 服务（`neoblender serve`：`/health`、`/eval`、`/observe`、`/render`）、事务式快照和回滚。
- [SKILL.md](SKILL.md)（Agent 用的说明，也可以 `neoblender skill`）、[llms.txt](llms.txt)、用于约束解码的 [GBNF 语法](grammar/neoblender.gbnf)，以及 [npm/](npm/README.md) 里的私有 WebAssembly / npm 包。
- [渐进预览](npm/README.md#progressive-previews) 可以沿用场景中的相机逐步增加采样，调整曝光时直接复用已有画面。[CPU 渲染指南](docs/CPU_RENDERING.md) 介绍了缓存行为和复测方法。

## 不做的事和已知短板

- **没有界面，也不替代美术用的 Blender。** 需要人手改场景时，导出 `.blend`。
- **原生不支持**：物理模拟、粒子和毛发、雕刻、几何节点、形态键、UV 编辑、复杂的着色节点图。用到这些的 bpy 脚本会交给真 Blender。
- **Mac 上高画质只比 Cycles 快 1.3–2.7 倍**（展亭 1.26 倍），因为那里的高质量降噪在 CPU 上跑（见[跑分](#跑分)）。
- **动画里的玻璃**：转台花瓶底部的接触圈在动画里还有零星亮点；能减少亮点的选项要多花 9–13% 时间，默认不开。
- **IK**：只有 Blender 的 Legacy 解算器。关节限制、IK 锁定、刚度、拉伸、朝向目标还不在场景 IR 里，用到它们的脚本交给 Blender。
- **bpy 的近似项**（有记录，几何本身精确）：4 段盒子倒角面积多 1.6%，不共面的平面多边形按三角形着色，平滑的布尔接缝法线不同。布尔结果的三角面可能比 Blender 多（一个环形齿轮：9394 对 1208，体积相同）。
- **只在 CPU 上的着色特性**：各向异性和噪波节点图走 CPU 路径追踪器；遇到这些场景 Metal 会回退到 CPU。
- **NVIDIA**：在 Linux 的 RTX PRO 6000 上实测过。还没在 RTX 5090 上跑过；Windows 只通过了编译检查。
- **常驻进程**：只支持 macOS 和 Linux；空闲时占约 0.6 GB 显存。
- **许可证**：还没定（见[许可证](#许可证)）。

## 给 Agent 和脚本的参考

**编辑和验收。** 同一个 DSL 会话里，`on(base)` 会跟随后续对底座的编辑。用 `follow=false` 可以只摆放一次。原生 CLI 的 `eval --require-expect` 和 MCP 的 `nb_eval`（`require_expect: true`）在没有验收条件或验收失败时跳过输出，MCP 同时回滚本次编辑。DSL 导出 GLB 时将 IK 烘焙为旋转轨道，回读时检查通道、时间与关键帧数值。符合条件的布尔操作经几何校验后会保留为可编辑的 Blender 修改器。详见[使用限制和复测步骤](docs/AGENT_DELIVERY.md)。

**JSON 约定。** `eval`、`render`、`bpy`、`three`、`inspect`、`blender` 都支持 `--json`：stdout 只有一个 JSON 对象（`schema: "neoblender-cli-v1"`、`ok`、`artifacts`，失败时有 `error`）。退出码**和**产物列表都要检查。每个完成的产物都带实际路径、字节数和可用的渲染/导出统计；诊断信息走 stderr。`summary.objects.*.wt` 表示网格是否水密，`--lint` 会加上贴合和拓扑诊断。`requested_spp` 是请求的采样数，不代表自适应采样器在每个像素上实际采了多少。

**Blender 桥。** 要导出可编辑的 Blender 文件，需要一个能用的 Blender 5.x，或兼容的无界面 bpy 环境。导出前先用 `neoblender blender ping --json` 检查。需要时设置 `NEOBLENDER_BLENDER=/path/to/blender`（macOS 上是 `/Applications/Blender.app/Contents/MacOS/Blender`）或 `NEOBLENDER_BPY_PYTHON=/path/to/python`（装了 bpy 的）。并行会话要各自用一个短而不同的 `NEOBLENDER_BLENDER_SOCKET=/tmp/nb-your-task.sock`，不要在同时进行的编辑任务之间共用一个常驻进程。常驻 Blender 起不来或连不上时（比如沙箱禁止本地 socket，或在 Windows 上），桥会改为每个请求单独起一个 Blender 进程（`blender ping --json` 里显示 `"bridge_mode": "oneshot"`）。

```bash
neoblender blender ping --json
neoblender eval examples/02_studio_product_turntable.nb --blend out/scene.blend --json
neoblender inspect out/scene.blend --json
neoblender blender shutdown
```

**沙箱。** Blender 和 three.js 会用本地子进程和 socket。Agent 的沙箱可能禁止启动 Blender，或禁止为浏览器捕获绑定本地 HTTP 端口；崩溃或 `EACCES/EPERM` 不能说明场景有问题。在检查/捕获成功之前，先停下依赖它的步骤；针对失败的那条命令申请正常的执行权限再重试，不要关闭沙箱或修改安全设置。three.js 辅助程序从当前代码目录（或程序所在的代码目录）查找，也可以用 `NEOBLENDER_THREE_HOME=/path/to/interop/three` 指定；该目录里必须已经成功执行过 `npm ci`。Chrome 找不到时设置 `NEOBLENDER_CHROME`。带查询参数的本地路径要加引号。捕获出的 JSON 会记录哪些特性是精确的、近似的、跳过的，承诺完全还原之前先看一下。新写原生 bpy 场景时，脚本开头先 `bpy.ops.wm.read_factory_settings(use_empty=True)`；完整写法见 [原生 bpy 和 three.js 动画的做法](SKILL.md#reliable-native-bpy-animation-and-editable-export)。

```bash
(cd interop/three && npm ci)
neoblender three import 'interop/three/fixtures/index.html?case=product&variant=0' --out out/three.json --frames 3 --fps 30 --width 320 --height 240 --json
neoblender render out/three.json --pathtrace out/three.png --out out/three.glb -s 4 --json
```

bpy 入口是严格的原生子集，不支持的脚本会退回真 Blender（加了 `--native-only` 则不退回）。three.js 入口捕获求值后的三角形几何和动画；任意着色器、纹理、后处理等不支持的特性会报告出来，不会被当作精确结果。旧的 `.hb` 脚本和 `hb` / `hyperblend` 命令名仍然可用。

**热渲染。** 每个 `neoblender eval` / `render` 进程都要从头初始化 GPU（Metal 设备、内核和降噪器；NVIDIA 上是 CUDA 上下文和 OptiX 模块）。连续渲很多张时，保持一个同版本的热进程：

```bash
neoblender daemon start        # warms up once; exits after 30 min idle (--idle-timeout SECS, 0 = never)
neoblender eval examples/01_precision_flange.nb --pathtrace out/a.png -W 640 -H 480 -s 16 --json   # unchanged command, served warm
neoblender daemon status --json
neoblender daemon stop         # --all also stops daemons left by other builds
```

同版本的常驻进程在跑时，`eval` 和 `render` 会把参数、工作目录、umask、环境变量和 stdin/stdout/stderr 交给它，由它运行同一份代码：图片逐字节相同，`--json` 内容和退出码相同，相对路径按调用方的目录解析。凡是做不到这一点的情况都会静默改为在本进程里运行：没有常驻进程、版本不同（socket 按程序身份命名，程序重新编译后旧的常驻进程会退出）、沙箱禁止 socket、常驻进程忙于别的命令超过大约一次冷启动的时间（它一次只跑一条命令）、`NB_*`/`HB_*`/`OIDN_*` 设置和常驻进程不同、或者在沙箱里的调用方连到沙箱外的常驻进程。`NEOBLENDER_DAEMON=0` 关闭转发；`NEOBLENDER_DAEMON=auto` 在没有常驻进程时自动在后台起一个（空闲 10 分钟退出）。中断一条命令（Ctrl-C、超时）也会在常驻进程里停止它。socket 放在每个用户自己的临时目录或 `$XDG_RUNTIME_DIR` 下的私有目录 `neoblender-<uid>`（权限 0700），可以用 `NEOBLENDER_DAEMON_DIR` 改。常驻进程拥有启动它的人的权限，所以要在使用它的 Agent 所在的同一个沙箱里启动。支持 macOS 和 Linux；Windows 上命令始终在本进程运行。`python3 bench/cli_latency.py --out results/` 测冷/热的整条命令耗时，并检查输出是否一致。

**更多命令**

```bash
# Lint, export, studio 4-view quad, SVG drawing and path trace in one call
neoblender eval examples/02_studio_product_turntable.nb --lint --out out/product.glb \
  --render out/quad.png --view quad --draw out/product.svg --pathtrace out/product.png -W 800 -H 600 -s 16

# 玻璃瓶身每像素共采样 24 次，其余区域 12 次。
neoblender eval examples/02_studio_product_turntable.nb --device cpu \
  --pathtrace out/glass.png --glass-samples 24 -s 12 -W 640 -H 480 --json

# CPU 在零快门时可用前后两帧降低闪烁。输出会延迟一帧。
neoblender eval examples/02_studio_product_turntable.nb --device cpu \
  --mp4 out/steady.mp4 --mp4-pathtrace --temporal-filter=centered \
  --glass-samples 24 -s 12 -W 640 -H 480 --json

# 路径追踪视频，快门持续半帧。CPU 每像素的 16 次采样分给 4 个姿态，每个姿态 4 次。
neoblender eval examples/02_studio_product_turntable.nb --mp4 out/product.mp4 --mp4-pathtrace \
  --shutter 0.5 --motion-steps 4 -W 800 -H 600 -s 16

# 单独重算第 17 至 28 帧，CPU 采样种子和胶片颗粒与完整时间线对齐。
neoblender eval examples/02_studio_product_turntable.nb --device cpu \
  --mp4 out/cut.mp4 --mp4-pathtrace --mp4-range 17:28 -W 640 -H 360 -s 8

# Native .blend and a Blender Cycles render of the same scene (needs Blender 5.x)
neoblender eval examples/02_studio_product_turntable.nb --blend out/product.blend --cycles out/cycles.png
```

拍玻璃产品时，可以先看 [CPU 采样实测](docs/CPU_RENDERING.md#more-samples-on-visible-glass)。额外采样只跟随相机直接看见的透射表面，也适用于 LightMix、局部重渲染和路径追踪视频。背景有精细纹理时，注意保留足够的基础采样。

### 透明产品图 · Amber 35

[![银黑色相机，镜片泛青，橙色快门，背景透明](docs/images/amber.png)](examples/08_amber.nb)

CPU 路径追踪可直接输出[透明 PNG](docs/CPU_RENDERING.md#transparent-png-stills)，使用直通 Alpha。合成时可以自由换底色，镜片和金属上的棚灯反射会保留。

```bash
NB_DISABLE_METAL=1 NB_OIDN_DEVICE=cpu neoblender eval examples/08_amber.nb --device cpu \
  --pathtrace out/amber.png --transparent --seed 42 --glass-samples 192 -s 96 -W 720 -H 576 --json
```

给上面的命令加上 `--contact-shadow 0,0.49,0.9`，就能在机身下方保留[柔和的接触阴影](docs/CPU_RENDERING.md#contact-shadows-on-transparent-pngs)。三个参数依次为水平面的高度、遮挡距离上限和阴影强度，主体和阴影以外的区域仍然透明。

### 动画示例 · Zephyr

[![橙色扇叶在固定的黄铜网罩后方转动](docs/images/zephyr.webp)](examples/07_zephyr.nb)

[Zephyr 风扇](examples/07_zephyr.nb)的四片叶片挂在同一转轴下，镜头独立环绕。快门持续 0.8 帧。MP4 取第 0 至 59 帧，GLB 保留第 60 帧的闭合关键帧，循环时长 2.5 秒。

```bash
mkdir -p out
NB_DISABLE_METAL=1 NB_OIDN_DEVICE=cpu neoblender eval examples/07_zephyr.nb --device cpu \
  --out out/zephyr.glb --mp4 out/zephyr.mp4 --mp4-range 0:59 --mp4-pathtrace \
  --shutter 0.8 --motion-steps 16 -s 32 -W 640 -H 384 --look agx-punchy --json
```

上面的命令用于预览。这里展示的动画由 1280 × 768 的母版缩小，每像素采样 128 次，每帧曝光取 64 个姿态。详见 [CPU 运动模糊](docs/CPU_RENDERING.md#motion-blur-in-cpu-movies)。

### 微距拉焦 · Relay

[![第 0、36、71 帧依次对焦橙色、银色和青色旋钮](docs/images/relay.png)](examples/09_relay.nb)

[Relay](examples/09_relay.nb) 的镜头一边横移，一边从 63 mm 变焦到 69 mm。焦点先从近处的橙色旋钮移到中间的银色旋钮，短暂停留后再移向后方的青色旋钮。上图取自第 0、36、71 帧，每像素采样 144 次。

```sh
neoblender eval examples/09_relay.nb --device cpu --mp4 relay.mp4 \
  --mp4-pathtrace -W 800 -H 480 -s 48 --look agx-punchy
```

用 `anim_cam("macro",8..32,focus=(451,504),fstop=(3.25,2.75),ease="smooth")` 同时设置对焦距离和光圈。焦距用毫米，对焦距离用场景单位，这个样例的场景单位也是毫米。Studio 可以预览变焦，路径追踪还能看到景深变化。详见[镜头动画](docs/CPU_RENDERING.md#changing-focal-length-and-focus-during-a-shot)。

## 架构

```mermaid
flowchart LR
    DSL["NeoBlender DSL (.nb)<br/>CLI / MCP / HTTP / WASM"] --> IR["neoblender-ir<br/>Double-Precision Scene, Mesh,<br/>Material, Rig, Anim & Constraints"]
    BPY["bpy Python<br/>Strict native adapter"] --> IR
    THREE["three.js WebGL<br/>Sampled scene capture"] --> IR
    IR --> KERNEL["neoblender-kernel<br/>Dual-BVH CSG · Multi-Loop Bevel<br/>Loop Subsurf · Shell · FK/IK Solver"]
    KERNEL --> RENDER["neoblender-render<br/>Metal · OptiX/CUDA · CPU path tracers<br/>Metal NN / OIDN / OptiX denoisers<br/>Studio Raster · SVG · FFmpeg MP4"]
    KERNEL --> EXPORT["neoblender-export<br/>glTF (.glb) · OpenUSD (.usda)<br/>OBJ · STL · 3MF"]
    IR -. "Unix Socket JSON-RPC<br/>(Optional)" .-> BRIDGE["neoblender-bridge + neoblender_bridge<br/>Native .blend Compiler<br/>Cycles / EEVEE"]
```

| Crate | 作用 |
| :--- | :--- |
| `crates/neoblender-ir` | 双精度的场景、网格、材质、灯光、相机、骨骼、动画和约束 IR |
| `crates/neoblender-kernel` | 水密基本体、双 BVH 布尔、多段倒角、Loop 细分、抽壳、FK/IK 解算、检查 |
| `crates/neoblender-render` | Metal 和 NVIDIA（OptiX + CUDA）路径追踪器、CPU BVH4 追踪器、降噪器、时域滤波、影棚光栅、SVG、MP4 |
| `crates/neoblender-export` | 纯 Rust 的 `.glb`、`.usda`、`.obj`、`.stl`、`.3mf` 导入导出 |
| `crates/neoblender-dsl` | 声明式管道 + 时间线 + 骨骼/约束 DSL，O(1) 快照 |
| `crates/neoblender-bridge` | 到无界面 Blender 的常驻 Unix socket JSON-RPC 桥（`neoblender_bridge/`）|
| `crates/neoblender-cli` | 统一的 `neoblender` 程序（命令行、MCP stdio 服务、HTTP 服务、常驻进程）|
| `npm/` | 私有的 WebAssembly 包（本地打包安装）|

## 文档

- [架构](docs/ARCHITECTURE.md) · [NVIDIA 后端](docs/NVIDIA.md) · [和 Cycles 的 PBR 对齐](docs/PBR_PARITY.md) · [bpy 兼容](docs/BPY_COMPAT.md) · [早期跑分（第 4 轮，M4 Max）](docs/BENCHMARKS.md)
- [Agent DSL 参考](SKILL.md) · [GBNF 语法](grammar/neoblender.gbnf) · [three.js 互通](interop/three/README.md) · [大模型评测框架](bench/eval/README.md)
- [贡献指南](CONTRIBUTING.md) · [行为准则](CODE_OF_CONDUCT.md) · [安全](SECURITY.md) · [更新日志](CHANGELOG.md)
- README 里的图由 [docs/images/readme/src](docs/images/readme/src) 里的脚本，从跑分输出和 [docs/images/readme/scenes](docs/images/readme/scenes) 里的场景生成。

## 许可证

许可证尚待维护者决定（定下后见发布说明 / 仓库信息）。`crates/neoblender-render/weights/` 里附带的 OIDN fast-RT 权重采用 Apache-2.0。
