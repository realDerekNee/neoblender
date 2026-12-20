# NeoBlender 渲染内核原型

**第 98–105 轮**　[单帧汇总](round105/SUMMARY.md) · [原尺寸并排](round105/native.png) · [手机两档细节](round105/detail.png) · [香水暗区](round99/compare.png) · [离线验算](round105/replay.zip)。手机本批 111.30 ms，对同画质 Cycles Metal 9.05×，三颗种子均过线。香水三颗降噪后对原图的暗区均值差在 1.69% 内，对三张 8192 参考均值还有两颗超过 2%，整帧仅 0.274×。两档物理验收各 45/45，小灯各 6/6，空间各 7/9。

**第 83–97 轮**　[R6 单帧汇总](round94/REPORT.md) · [手机与香水并排图](round94/confirm.png) · [香水暗区](round96/REPORT.md) · [三张 8192 spp 局部参考](round97/REPORT.md) · [离线复算](round94/replay.zip)。同光泽上限 12，手机整帧 6.32×。香水 1.87× 只过整帧判据，暗区有颗粒。修改玻璃采样后的批次受设备恢复影响，全部计时撤销。R6 物理 45/45、小灯 6/6、空间 7/9。

**第 74–82 轮**　[成片实测与限制](round77/SUMMARY.md) · [同画质对照](round77/overview.png) · [物理复验](round75/REPORT.md) · [采样试验](round81/samples.png)。手机、香水对同设置 Cycles 分别为 1.42×、1.30×，对修复后的原路径为 1.40×、1.58×。香水最差一颗为 5.9981%。后续单独批次遇到设备恢复，已停止共享 GPU 试验。

**第 66–73 轮**　[单帧追踪结果与限制](round73/SUMMARY.md) · [成片并排图](round70/compare.png) · [队列和着色耗时](round72/compare.png) · [10 倍预算](round73/budget.png)。手机和香水同采样量波前追踪各省约 31.5%，均未通过完整物理验收。第 73 轮在香水镜面辅助图命令收到 Metal Hang，整批计时作废。音箱仅做一次小图验证。

**追踪与安全上限**　[第 66 轮分段计时和音箱历史复核](round66/REPORT.md) · [第 67 轮光线分组消融](round67/REPORT.md)。着色占 54.3%–75.7%。新开关 `NB_RENDER_CORE=1 NB_CORE_TRACE=1` 需显式启用。音箱只运行一次 256×144，小图三个截断计数均为零。

**内核阶段汇总**　[同画质速度和产品耗时](REPORT.md) · [分区边界检查](round61/seams.png)。以实际计时的 Cycles Metal 为准，九项中七项达到逐景判据。

**玻璃接收面**　[第 64 轮 CPU 对照](round64/REPORT.md) · [并排图](round64/compare.png)。仅改变第二跳的随机终止，反照率 0.02 和 0.60 的双种子噪声估计分别下降 77.2% 和 36.8%。这项试验未计时，正式内核保持原设置。

**当前同设置速度**　[第 60 轮逐场景表](round60/REPORT.md) · [九场景并排图](round60/summary.png) · [原始记录](round60/evidence.zip)。物理档 45/45，实测 Cycles Metal 空间误差 7/9。过线的七项中，三张 24×24 小图达到 12.90–14.24 倍。六项快于原路径，康奈尔盒对原路径仅 0.64 倍。两张玻璃接收面仍超线，未达到通用单帧 10 倍。

**产品图复测**　[第 61 轮同调度对照](round61/REPORT.md) · [自适应](round61/adaptive.png) · [固定采样](round61/fixed.png) · [局部差图](round61/detail.png)。分区并保留两道辅助预滤后，768×432 香水降噪从 76.08 降至 32.69 ms。选择性预滤下手机和音箱分别为 14.83 和 17.93 ms。仅音箱通过双种子和留出种子的线性检查。

**产品诊断和着色**　[第 56 轮固定采样与清漆诊断](round56/REPORT.md) · [第 57 轮自适应降噪](round57/REPORT.md) · [第 59 轮入射能量缓存](round59/REPORT.md)。当时香水未进入分区预滤，后续结果见第 61 轮。入射能量缓存未带来收益。[第 54 轮](round54/REPORT.md)的 720p 音箱两次出现 Metal Hang，相关内核计时已撤回。[第 55 轮](round55/REPORT.md)记录了固定槽位的早期着色实验。

**合批前的完整光泽深度**　[第 58 轮实测](round58/REPORT.md) · [并排图](round58/summary.png)。物理档 45/45，与实测 Cycles Metal 达到逐图门槛 7/9。七项中有三项快过原路径。两项玻璃接收面仍超线。

**历史记录**　[第 53 轮](round53/REPORT.md)的不透明场景受旧的调度上限影响，撤回同设置倍数。[第 52 轮着色拆分](round52/REPORT.md)的混合材质追踪节省 19.9%，其余四组无收益。

**R2 统一验收**　[第 51 轮](round51/REPORT.md) 物理档共同项 45/45，同参数 Cycles 均值 9/9、空间 7/9。玻璃接收面两项超线，整套未通过。[并排图](round51/compare.png) · [玻璃噪声](round51/noise.png) · [尺寸复核](round51/size.png)。早期产品档速度不能转作物理档结论。

**第 22 至 32 轮** [一页对比图和速度](round32/rounds22-32.pdf) · [高清图](round32/rounds22-32.png) · [原始速度表](round32/rounds22-32.csv) · [统一参数的 9 张结果](round32/REPORT.md)。第 32 轮按实际 Cycles 档复核，手机、香水、音箱分别通过 0/3、0/3、3/3。音箱对 Cycles 为 3.91 倍。其余不计同画质倍数。

[材质着色](round22/REPORT.md) · [分区降噪](round23/REPORT.md) · [提前终止](round24/REPORT.md) · [二次判断](round25/REPORT.md) · [重测基线](round26/REPORT.md) · [玻璃暗倒影](round27/REPORT.md) · [缩小网络](round28/REPORT.md) · [4 spp 早停](round29/REPORT.md) · [8 spp 早停](round30/REPORT.md) · [提前保护投影](round31/REPORT.md)

## 历史记录

以下旧门槛采用原路径 128 spp，不可作为追平实际 Cycles 档的证据。

**新种子独立复核** [第二十一轮](round21/REPORT.md)用同一套 12 → 144 spp 设置复核了三个新种子。9/9 达标，两轮共 18/18。手机、香水、音箱相对原路径分别快 2.38×、1.79×、2.95×，相对 Cycles 快 6.97×、4.65×、2.03×。[画面对比](round21/overview.png) · [耗时与 10 倍目标](round21/timing.png) · [Metal 故障证据和适用范围](round13/REPORT.md)。尚未达到通用 10 倍，长参考图已改走分离求交和着色的波前路径，底层超时触发条件仍未证实。

**统一设置与分场景结果** [第十九轮](round19/REPORT.md)的 12 → 144 spp 在三款产品三个种子上 9/9 通过。手机、香水、音箱分别为 200、785、450 毫秒。[同画质速度图](round19/timing.png)标出了 10 倍目标。[第二十轮](round20/REPORT.md)修正了短采样设置，音箱降至 298 毫秒，手机上限为 112 spp 时有一张未达标。

**同一套设置跨场景验证** [第十六轮](round16/REPORT.md)中，手机、香水、音箱各测三个种子，9/9 达到固定画质门槛。[完整画幅](round16/overview.png)同时给出各自参考原图和按场景调参后的结果。[第十五轮](round15/REPORT.md)定位了玻璃暗反射误差，[第十七轮](round17/REPORT.md)分开测试颜色降噪与辅助图预滤。

**单帧同画质实测** [第十四轮](round14/REPORT.md)用当前帧的法线、深度和反照率分配采样。手机、香水、音箱分别比原路径快 1.14×、1.32×、3.13×，比 Cycles 快 3.36×、3.43×、2.15×。三个场景分别选档，未达通用 10 倍。

[第十三轮](round13/REPORT.md)记录原路径和 Cycles 的复测、追踪分项以及 GPU 故障定位。短命令仍会卡死，修复了 Metal 空表绑定错误，并为长任务增加队列空档。

**新内核的手机和香水 8192 spp 参考图分别用时 38.38 和 55.13 秒，均为 Metal。** 画面线复验为 37.69 和 53.14 秒，音箱 98.11 秒。另核对了画面线 153 个采样结果，均为 Metal。在另一次真实 Hang 中，手机从 5200 spp 继续出图，和同版正常图仅有 14 个像素相差一个色阶。故障触发原因尚未确定，恢复样本没有计入速度。

| M4 Pro 实测 | 原路径或上一版 | 新内核 | 结论 |
|---|---:|---:|---|
| [米制香水成片](round11/REPORT.md) | 3.19 秒 | **2.52 秒** | 1080p、128 spp。原先 8 秒的样本和视频探针重叠 |
| [手机并排 / 镜头特写](round11/meter.png) | 6.37 / 4.56 秒 | **5.32 / 3.62 秒** | 共测试四个米制机位，最小 SSIM 0.999426 |
| [改灯预览](round7/REPORT.md) | 398.75 ms | **14.23 ms** | 已有采集，降低约 2–2.5 dB |
| [高质量改灯](round7/phone.png) | 398.75 ms | **47.40 ms** | 已有采集，相对独立参考的 PSNR 变化小于 0.009 dB |
| [动画双槽](round8/REPORT.md) | 玻璃 169.43 ms | **155.29 ms** | 12 帧，全部 720 对输出一致 |
| [折射玻璃 / 焦散](round9/REPORT.md) | 511 / 458 ms | **409 / 401 ms** | 640 × 360、128 spp 热运行。默认 256 spp 较慢约 1–2.5% |
| [可选的提前收敛](round12/REPORT.md) | 玻璃 754 / 焦散 609 ms | **717 / 497 ms** | 256 spp，自适应。全图 PSNR 最多下降 0.020 dB，默认关闭 |

[玻璃和焦散局部差异](round12/detail.png) · [真实故障与恢复图](round10/recovery.png) · [8192 spp 评分与限制](round10/REPORT.md) · [队列限流](round6/REPORT.md) · [米制三轮明细](round11/measurements.csv)

## 前五轮

在固定机位为产品比较 27 种灯光时，含采集和写盘，原版 4.132 秒，原型 0.379 秒，**10.89×**。每张图的 PSNR 和 SSIM 都提高了。普通单帧还没有达到通用 10 倍，收益取决于光源数量、材质和目标画质。

![27 种灯光的逐张参考](round4/compare80.png)

| 任务 | 实测 | 适用范围 |
|---|---|---|
| [批量改灯](round4/REPORT.md) | 4131.74 → 379.48 ms，**10.89×** | 一次 80 spp 采集，26 次调整。对照为 27 张 64 spp，双方固定 Metal NN |
| [65 灯单帧](round2/REPORT.md) | 原版 126.81 → 32.48 ms，**3.90×**。Cycles 191.37 → 32.48 ms，**5.89×** | 原版 32 spp、Cycles 8 spp、原型 6 spp。四个种子，双方参考的四项指标均达标 |
| [改几何和材质](round1/REPORT.md) | 移动物体 18.22 → 10.07 ms。材质加调灯 18.15 → 7.69 ms | 5.9 万三角形，480 × 270、2 spp，抽查 30 对像素相同 |
| [玻璃、焦散和刻线](round3/REPORT.md) | 16 spp 预览 44–50 ms，OIDN 高质量 95–102 ms | 后者多用约 50 ms，PSNR 高 0.96–1.59 dB |
| [毫米场景](round5/REPORT.md) | 耳机原图 1089.51 → 699.57 ms，同种子 CPU 对照 29.30 → 74.36 dB | 960 × 540、128 spp，修复自交导致的地面条纹 |

[多灯与原版](round2/confirm.png) · [同一参考下的 Cycles 对比](round2/cycles_auto.png) · [连续五次改灯](round1/batch.png) · [玻璃和刻线](round3/compare.png) · [耳机地面](round5/product.png)

## 怎样使用

代码在 `explore/renderer-core`，基于 `v0.2-dev` 的 `11d87b0`。开发分支、主检出和原有 PR 均未合并或改写。Studio 已接入 `710ae9a`。内核分支另在 `4e2b04e` 增加可选的漫反射提前收敛试验，默认关闭。前五轮保留当时的 `4affb04` 数据。新旧版比较使用同一套 Studio 镜头、几何和采样配置。

在 CLI、HTTP 或 MCP 服务启动前设 `NB_RENDER_CORE=1` 即可使用普通渲染入口。原型以 Metal 为主。灯组接口从 Rust 的 `render_hdr_grouped` 或随附的交互示例进入。示例在仓库根目录编译后可直接读取一组编辑。

```sh
cargo build --release -p neoblender-render --example relight_batch
NB_DENOISER=metal-nn NB_WRITE_EXR=1 target/release/examples/relight_batch bench/core/dial.nb target/relight 640 360 80 bench/core/edits.jsonl
```

在 Agent 会话中需要快速选灯时可去掉示例的降噪器覆盖，改在 64 spp 采集。定稿可以为单条编辑加 `"quality":true`，或调用 `frame.relight_quality(&gains)`。对指定设备的长参考图使用 `render_pathtrace_gpu_only`，失败显式报错。普通调用仍保留 CPU 回退。

把最后一个参数改成 `-` 即可让 Agent 在同一进程内按行发送 JSON。组名见首行响应，每次编辑都相对最初的采集。可以调整已有灯的强度、颜色、开关、曝光和显示变换。分组缓冲不保留未发光通道的信息，极端增益、移动灯具、修改几何或材质应重新采集。分组只支持 Metal 全帧，最多 8 个自定义组，另有世界和自发光。普通渲染仍可走原入口。启动成本要单算，实测一次分层 EXR 新进程首次采集 1.04 秒。

## 主要实现和边界

- Metal 保留硬件求交，支持复用和 refit。CPU 并行 BVH 构建和四路遍历借鉴 [Rattle](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/examples/ray_tracer/fast/src/plan.rt)，保留 LICENSE、NOTICE 和修改说明。26.2 万三角形建树 96.82 → 24.65 ms。NEON 遍历单独收益约 1–4%。没有移植 x86 压缩或把上游的数学证明延伸到 Rust。
- 密集点光源使用空间概率分布和按高光加权的候选重选。相邻像素复用和玻璃路径引导作为实验开关。未默认复用跨帧历史。20 盏面光源的 64 spp 基本持平，略慢约 1.7%。在 65 灯首轮测试中，32 spp 同时间预算 PSNR 增加 4.88 dB，SSIM 从 0.92965 升至 0.96148。最高档 Cycles 64 spp 的对照未通过。
- 自动测试核对 BVH 覆盖、遮挡、光源概率、候选重选积分、白炉能量、分组求和与场景缩放。对比超过 52 万条射线时，常规遮挡无分歧。终点恰好压在表面时仍有 1208 条浮点边界差异。独立读回 28 通道 EXR，灯组和与未降噪线性图的最大归一化误差为 5.95 × 10⁻⁷。
- 常规库测试通过 135 项，11 项标记为手动。另在锁内通过 7 项 Metal 专项、8 项 CPU/GPU 一致性检查和动画配对审计。锁与参考评测脚本的 15 项单测通过。工作区格式检查及按仓库 CI 参数的 Clippy 通过。CUDA 仅验证无工具链时的编译路径。未租用云端 GPU。
- 动画批处理曾出现约 44.5 dB 的一致性失败，未查明根因。第八轮已加强跨队列命令完成检查。不能据此判定之前的偶发问题已消失。
- 同一台 Mac mini M4 Pro，20 核 GPU，常规单帧 640 × 360。计时前先查进程再取共享锁，兼容 flock 和 shlock，期间和结束时复查，完成即放锁。已检测的竞争和 CPU 回退都作废。原版和原型都遇到过 Metal Hang，限制在途批量和分段生成高采样参考降低了失败成本，仍需检查实际设备。Cycles 使用 Blender 5.3 的 Metal 和 OIDN，跨引擎材质与光源存在转换误差，写盘扣时使用近似值。

下一步继续缩小触发 Metal Hang 的条件，关注高采样折射和焦散的实际收益。画面线负责新版 Cycles 同画质复测，上面前五轮的多灯数字仅适用于当时的灯阵。

[本机复现命令](../../bench/core/README.md) · [性质测试](../../bench/core/CONTRACT.md) · [授权说明](../../THIRD_PARTY_NOTICES.md)
