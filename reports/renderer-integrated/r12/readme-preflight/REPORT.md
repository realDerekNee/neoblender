# README 场景在 Mac mini 上的预检

**6/6 个工程可打开，4/4 个留出有可用的 Cycles 参考预算，两个大场景的 1 样本试渲均完成，独占复核通过 0/2。** 只用于安排资源。对这六个文件未运行 NeoBlender、未导出图像、未按内容调参。

Mac mini M4 Pro，64 GiB 统一内存，Blender 5.3.0（02f0899d78e3），Metal。读取场景库中[散列固定的原件](sources.json)，不启用文件脚本、不保存改动。每项用干净的后台 Blender 进程，在 FIFO 锁内运行。打开时间从读取文件开始，排除进程启动。

## 文件与内存

| 场景 | 文件设定尺寸 | 帧 | 打开秒 | 打开峰值 GiB | 外部图像缺失 | 缺失链接库 | 试渲进程峰值 GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Barcelona Pavilion](barcelona-pavilion-open.json) | 1280x720 | 1 | 0.086 | 0.30 | 1 | 0 | 1.23 |
| [Lone Monk](lone-monk-open.json) | 1440x1080 | 4 | 0.141 | 0.57 | 0 | 0 | 2.00 |
| [Racing car](racing-car-open.json) | 4508x2480 | 7 | 0.172 | 0.66 | 0 | 0 | 6.53 |
| [Scanlands](scanlands-open.json) | 2350x1000 | 0 | 0.518 | 0.93 | 0 | 0 | 4.55 |
| [Spring](spring-open.json) | 1002x500 | 5 | 1.248 | 1.23 | 0 | 0 | — |
| [Junk Shop](junk-shop-open.json) | 2000x1000 | 1 | 0.308 | 1.05 | 0 | 0 | — |

Barcelona Pavilion 中 Mies-BCN_M11.jpg 对应的外部文件 water bump.jpg 未找到，Blender 报告的引用数为 1。
定稿前要核实该资源是否参与画面，保留相同输入。检查没有自动替换或重映射贴图。

峰值为 Blender 进程的 ru_maxrss。它不能覆盖全部 Metal 分配、其他进程或 NeoBlender 构建加速结构的峰值。[运行前内存](memory.txt)中空闲页约 17.1 GiB，已有约 904 MiB 交换占用。现阶段只能确认打开和下表实际完成的试渲。尚不能保证 64 GiB 可以跑完两个大场景的全量参考与集成版配对。

### 兼容性与容量风险

- Barcelona Pavilion 的图像数据块名为 Mies-BCN_M11.jpg，实际引用 water bump.jpg。检查[原 ZIP 目录](barcelona-inventory.json)只找到前者，不能断定二者可以替代。此次未改文件。
- [Racing car](racing-car-cost.log) 的 Agfa Agfacolor Vista 400 外观在本机不可用，Blender 自动设为 None。原文件另有旧版界面区域警告。定稿前需记录两端实际使用的色彩变换。
- [Scanlands](scanlands-cost.log) 的两次试算都报告材质闭包数量 77 超过 Cycles 上限 64，需在最终版核验实际着色一致性。
- [Spring](spring-cost.log) 的四项毛发可见性驱动警告出现在禁用文件脚本的加载模式下。当前只验证能打开和完成一次渲染，未验证动画与源文件的完全一致性。

两项大场景均在 64 GiB 本机完成一次 Cycles 样本，无内存不足错误。Spring 和 [Junk Shop](junk-shop-cost.log) 的进程峰值分别约为 9.93 和 10.72 GiB。两次都有常驻 Blender 状态变化，整组计时与画面均作废。这里只保留[进程资源观测](memory-only.json)，未在表中采信其性能。下一轮要同时观察系统内存压力、交换和集成版构建峰值。

## 参考预算

| 场景 | 实际试渲尺寸 | 每次样本 | 首次秒 | 第二次秒 | 512 样本排期粗估，秒 |
|---|---:|---:|---:|---:|---:|
| [Barcelona Pavilion](barcelona-pavilion-cost.json) | 1920x1080 | 16 | 2.213 | 1.580 | 51.2 |
| [Lone Monk](lone-monk-cost.json) | 1440x1080 | 16 | 2.091 | 1.164 | 38.2 |
| [Racing car](racing-car-cost.json) | 1920x1056 | 16 | 6.887 | 5.726 | 184.4 |
| [Scanlands](scanlands-cost.json) | 1920x817 | 16 | 7.775 | 5.726 | 185.3 |
| Spring | — | — | — | — | — |
| Junk Shop | — | — | — | — | — |

四项留出统一按原比例适配 1920 × 1080 边界。保留文件的反弹、钳制和光泽过滤。禁用降噪、自适应、合成与序列编辑，固定两个独立种子，每次 16 样本。只检查 Cycles 渲染是否完成，不检查画面。原文件含合成节点时，定稿仍须明确两端共同的取图位置。

四张单份 512 样本参考合计粗估 459.1 秒。实际分票要给场景加载、临时文件写入和安全退出留时间。只按单份计，独立参考的第二组另计。

512 样本只作容量规划，按首次 16 样本秒数加 31 次热态 16 样本秒数估计。不含排队、打开、写盘及交叉核验，分段重启会另有开销。未实测 512 样本，不用于任何性能倍数或认证。大场景各试 1 样本，只检查内存和加载，未据此推算完整耗时。空白项没有有效样本。

最初 Barcelona Pavilion 的一组预估因其他 Blender 进程的状态变化作废，保留在[隔离目录](../discarded/32846-open/barcelona-pavilion-cost.log)。表中数值来自随后一次有独立回执的完整预检。

[原始统计](cost.csv) · [回执校验](checksums.csv) · [预检脚本](open_cycles.py) · 定稿要求（共享目录 `../../../../neoblender-readme-renderer/定稿要的数据.md`）
