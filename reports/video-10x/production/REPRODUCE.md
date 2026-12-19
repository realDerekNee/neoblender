# 复现第二轮

在新的工作区中从仓库根目录执行。使用 Apple Silicon、macOS、Xcode Command Line Tools、Rust、FFmpeg、Python 3.11 和 numpy、scipy、Pillow。需要能看到真实 Metal 设备。不要在已有实验目录混入不同设置的运行。下面的 `PY` 指向已安装依赖的解释器。

## 构建

```sh
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
export PY=python3
P=reports/video-10x/production
R=.experiment/r2
mkdir -p "$R"/original-src
git archive 01534e0 | tar -xf - -C "$R"/original-src
mkdir -p "$R"/original-src/crates/neoblender-cli/examples
cp crates/neoblender-cli/examples/film.rs "$R"/original-src/crates/neoblender-cli/examples/
(cd "$R"/original-src && cargo build --release --locked -p neoblender-cli --example film)
cp "$R"/original-src/target/release/examples/film "$R"/original
cargo build --release --locked -p neoblender-cli --example film
cargo build --release --locked -p neoblender-render --example shot_bench
cp target/release/examples/film "$R"/experiment
```

两份程序使用同一份 [film.rs](../../../crates/neoblender-cli/examples/film.rs)。只把测量入口拷入修复版源码，不需要把视频原型合入基线。对照两份二进制时，请从当前仓库根目录运行。

## 场景

复用 OpenUniverse 本机库中由 [blend_to_web.py](../../../interop/web/blend_to_web.py) 转换的结果。`work` 下必须有 `classroom3/web` 和 `monster-under-the-bed2/web`，各含 `scene.raw.glb` 和 `scene.json`。下表给出原始转换结果的 SHA-256。转换前的输入路径相对于场景库。

| 场景输入 | scene.raw.glb |
|---|---|
| `dl/classroom/x/classroom/main.blend` | `359321e1aecda8828da9625da798bb9cde0e3f2bfa7d069cf1b91230693c22a5` |
| `dl/monster-under-the-bed/monster_under_the_bed_sss_demo_by_metin_seven.blend` | `0c3e0db87ae4ced9205832e8584561c22ef3a7c060b03678ecd30ae682d8a2af` |

```sh
"$PY" "$P"/prepare.py ../../.scene-library/work "$R"
```

脚本解码 GLB 内的 WebP 图集为 PNG，并修改纹理索引供原生导入器读取。网格和相机均来自该场景。使用原始材质贴图与场景灯光，世界取转换文件的颜色和强度，不读 Web 光照贴图或探针。保留原转换的网格简化。原生导入器会忽略顶点色，薄玻璃转为当前 Metal 支持的实体透射。两边都走同一路径。第三段用[漆球场景](motion.nb) 与原生位置关键帧，不依赖场景库。

## 可选开关

在现有时域、降噪开启的 Metal 路径追踪 MP4 输出上，`NB_ANIM_SHOT=1..16` 启用[上一轮机制](../METHOD.md)。多视点支持平移。新增开关仅在此模式下有效。

| 开关 | 含义 |
|---|---|
| `NB_ANIM_SHOT_AA=4` | 每个像素用四个旋转网格位置独立检测可见性并重投影，在线性光中平均。 |
| `NB_ANIM_SHOT_LAYERED=1` | 接受透射和透明贴图，额外查询透明网格的加速结构，取最近几何表面做定位。贴图遮罩、折射和多次反弹仍由视点的路径追踪处理。这种定位对透明孔洞和反射只是近似。 |
| `NB_ANIM_SHOT_MOVER=actor,88,48,128,244,16` | 第一项是唯一允许运动的物体 ID，接着是投影包围盒左、上、右、下的额外像素，最后是每帧的局部 spp。背景构建时去掉该物体。动态加速结构保留整个场景，更新物体几何后追踪窗口内的完整路径。 |
| `NB_ANIM_SHOT_PATCH='112,352,112,80,64;400,304,112,112,64'` | 固定补样区，以分号分开。每组是左上角像素 x、y、宽、高、spp。窗口使用整幅图的坐标和像素张角，降噪后在距内部边缘 16 像素内渐变合成。 |
| `NB_ANIM_SHOT_GUIDE=2` | 多视点下每帧附加一张当前机位的低样本全图。根据视点间亮度方差、有效投影权重和与引导图的亮度差降低缓存权重。引导图的全幅追踪成本计入总时长。 |

`NB_ANIM_SHOT_LOCK=1` 让补样窗口使用相同的随机序列，每帧仍从该帧相机重新发射光线。`NB_ANIM_SHOT_POOL=1` 使用第二组角度权重。把各有效颜色亮度压至 0 到 1，邻近视点方差越小，允许参与辐射估计的视点越多。高方差处回到较窄的权重。该选项与增加视点数可以分开实测。

固定窗口、运动窗口和引导合计最多四个。仅支持针孔、零快门、固定光照和刚体的有限情况。窗口边界是镜头设计参数，远处的反光仍有可能被漏掉。运动物体离开相机前方、其他物体或骨骼发生变化时需要重新切分或回到原版。

## 测量

按[测量约定](PROTOCOL.md)顺序执行。`fine64` 使用公开的逐帧 API，`native64` 使用原生视频 API。`series.py` 的每个方法均单独启动进程。相同镜头的完整任务可分次执行。失败的分段会被单独保留，重新启动可从已验证的片段继续。

```sh
"$PY" "$P"/series.py classroom fine64 fine8 cache8 cache64 guide desks ref
"$PY" "$P"/series.py monster fine64 fine8 cache8 cache10 cache64 dense pool ref holdout
"$PY" "$P"/series.py motion fine64 fine8 cache8 cut64 cut32 cut16 ref holdout
```

`score.py` 的第一个方法应为目标档。后面列出所有参加比较的档位。示例命令如下。

```sh
"$PY" "$P"/score.py classroom fine64 fine8 cache8 cache64 guide desks
"$PY" "$P"/review.py classroom fine64 desks
"$PY" "$P"/score.py monster fine64 fine8 cache8 cache10 cache64 dense pool
"$PY" "$P"/score.py monster fine64 fine8 cache8 cache10 cache64 dense pool --holdout
"$PY" "$P"/review.py monster fine64 pool
"$PY" "$P"/score.py motion fine64 fine8 cache8 cut64 cut32 cut16
"$PY" "$P"/score.py motion fine64 fine8 cache8 cut64 cut32 cut16 --holdout
"$PY" "$P"/review.py motion fine64 cut16
"$PY" "$P"/ledger.py
"$PY" "$P"/timeline.py desks
```

`fine8` 与 `fine64` 都是每段 20 帧。为保留失败证据，`trials.csv` 还收录过期的试机配置、原版 `native64` 与未成功的连续动态 `cache64`。正常复现无需重跑这些失败项。`desks` 与 `cut*` 是四段各 60 帧。每段建新视点，视点次数求和。原片保存在 `.experiment/r2`，审阅脚本把选中的编码结果另存到 `sources`。

补样验收复用首轮两个 4 spp 的基线 MP4、两个缓存 MP4 和两个 256 spp 参考序列。按[首轮步骤](../METHOD.md)准备好 `.experiment` 中的这些文件后执行。

```sh
"$PY" "$P"/patch_test.py run 64
"$PY" "$P"/patch_test.py run 64 256
"$PY" "$P"/patch_test.py run 64 256 --lock
"$PY" "$P"/patch_test.py run 64 256 --lock --lock-glass
"$PY" "$P"/patch_test.py run 64 256 --lock --lock-glass --glass-spp=256
"$PY" "$P"/patch_test.py score 64 256 --lock --lock-glass --glass-spp=256
"$PY" "$P"/patch_test.py movie 64 256 --lock --lock-glass --glass-spp=256
```

要复核不同补样策略，可对每一行 `patch_test.py run` 用相同参数调用 `score`。未锁序列的两次评分分别对应 `repairs64.csv` 和 `repairs256.csv`，只锁室内对应 `repairs-interior-lock.csv`，两者都锁且玻璃 64 spp 对应 `repairs-both-lock.csv`。每次 `score` 更新 `repairs.csv`，可按需另存。最后运行玻璃 256 spp 的评分，图片、全片逐帧表和耗时表都取这一档。

若还需保留引导方案的原始 MP4，可在评分后先执行 `"$PY" "$P"/review.py classroom fine64 guide`，再执行 `desks` 的审阅命令。两次审阅会复用同一个排版文件名，原始 MP4 按方案分别保存。
