# R14 集成决策与冲突

## 必选的物理修复

实际接入五笔，均为干净移植，未发生文本冲突。左侧为审查线提交，右侧为集成分支提交。审查线提供的节点图与随机场景成绩列在[独立复核](audit/verification.json)，不计入本机计时。每笔用稳定 patch-id 对照，并用最终文件树比对审查源端 9256147e 的 crates、Cargo.toml 和 Cargo.lock。

| 来源 | 落地 | 实际处理 |
|---|---|---|
| c865bcca | 4716e3ce | R13 方向性补丁此前只在隔离目录中，故接第一笔。在普通 Metal 的 exit_layer 中跳过已在入口计入的方向性层衰减。严格互易路径保留。 |
| 9256147e | 4c57f2b1 | 将体积采样标志与大坐标命中精度拆开。 |
| bbd24847 | 1f3bc3aa | 普通 production 入口接显式材质节点图与旧式毛发的 Metal 解释器，保留支持范围检查。 |
| 0e9fd7de | ab3feae5 | 保留三角形角点索引，修正凹凸阴影与毛发取样。 |
| 6fbbc60a | 5af3ee1b | 在折叠节点图和毛发方位采样中恢复小灯组提案。 |

**可能抵消的两处改动**。已继承的 384096c2 在实例材质 `huge/base.metal` 中补漫反射和投影次表面出口衰减，普通材质的 4716e3ce 在 `metal_pt.metal` 中消除重复出口衰减。两处编译模板和闭包路径不同。实例版的 exit_layer、compensated_lobe 函数体与 40cff558 逐字相同，普通版提前返回只出现一次。未重复摘取 40cff558 和 6e36967。[核验](audit/safety.json) · [审查分析存档](audit/directional-review.md) · [逐笔预演](audit/preview.log) · [历史 38 笔及新增修复](audit/ports-1458ecdc.csv)

## 八条主线

按内核、Studio、焦散、视频降噪、体积、真实场景、视频加速、超大场景顺序独立用 merge-tree 预演。表内的文件冲突是候选与基线的冲突。没有把它们写入工作树，不以偏向一侧的自动解冲代替回归。每行记录保留哪一侧及理由。分支间可能共享提交。

- [首次清单及逐文件处理](intervals/initial/REVIEW.md)有 12 条新增记录、61 处预演文件冲突，含 [Git 原始诊断](intervals/initial/merge-tree.txt)。普通增量需要同机独立构建在内部十项逐项无退步，缺证据不启用。
- 1458ecdc 在采集入口统一核验构建特性和活动合成器的输入通道。此前 Junk Shop 按有合成器的固定假设处理。现按工程实际开关和连接检查，关闭合成器的工程直接读回 Combined。无法表示的输入直接拒绝。无场景名、机器、时间或单项成绩分支。

## 单独送审的候选

| 分支 | 预演 | 结论 |
|---|---|---|
| [体积 49cee2ae](candidates/explore-volume-integrated-r11-49cee2ae/state.json) | 以 895895fe 为基准，3 笔材料，0 个渲染文件，0 冲突 | 已有单次散射和烟雾插值。原线在 Mac Studio 发现 8bcefdb 手机 F36 方差补采两次均慢且误差大，714e8fb 舞台 F60 烟带两次误差都大，已撤下。未合入材料分支。 |
| [体积最终复核 23bb481a](candidates/explore-volume-integrated-r11-23bb481a/state.json) | 4 笔材料，0 个渲染文件，0 冲突 | 27 组中边缘补采 14 组、烟带 19 组耗时或误差越线。原线已撤回，两项均不接。 |

## 第二次同步及实测中发现的接口冲突

[台北 07:21 复核](intervals/second/REVIEW.md)新增 21 条记录，分支间去重前为 250 条待审记录，仍有 61 处文件冲突。该次未移动代码，只在远端跟踪引用上逐个预演。

| 组合 | 证据 | 处理 |
|---|---|---|
| 手机避险开关和降噪设备 | 关闭显式核心后，默认 OIDN 先选 CPU。追踪输出为 metal，降噪为 oidn-quality。种子 365 上限 128、阈值 0.019，平均实采 35.25，追踪约 445 ms，降噪约 585 ms。[请求](stills/phone_dark/auto0.019-128-365/request.json)和[同次回执](stills/phone_dark/auto0.019-128-365/record.json)。 | 保留安全开关。指定 NB_OIDN_DEVICE=metal，在采集与读回双重检查 oidn-quality-metal，拒绝混用和联合预滤。首票碰到外部 ffmpeg 76082 也独立失效，不能出分。 |
| 实例导出与真实场景灯光节点 | Monster 的 Light controlled falloff 强度由节点驱动，bench/huge/instanced.py 第 647 行拒绝。票 95947 在导出阶段停止，未提交 Neo 追踪。[原始错误](huge/monster/capture/run.log)。 | 计时前读取实际 Cycles 输出节点。遇到连接的光强或实例不支持的世界输入时，统一调用同一构建中的 production，保留平滑光照衰减、原始传输控制、贴图还原与交叉核验。需要活动合成器而不能表示的工程明确失败。未按场景 ID 选程序。 |
| 换槽与 GPU 恢复 | 第三次额外换槽在第 9 帧失效。 | 不把前两次通过视作稳定性证明。提前终止余下测试，独立票只补未执行部分，原失败保留。 |

## 发布前设备风险复核

读取内核线 67c6949d 的 reports/renderer-core/round168，核对 64678280 的 Junk Shop 复现以及真实场景设备恢复。对其检查时的本分支 ba3f65a0，本机复核 15 个 Git 对象及 7 个校验值通过。[原版复核](audit/core168.log)与新的采集规则分列。原记录提到两个真实场景默认走实例入口，本次导出问题暴露后增加了按节点自动选择入口的规则。

- Junk Shop 75433 为基于 84a1fb14 另打两份补丁的 bounded-v2，2160 × 1080，8 样本，26713，A 组换序再运行，36 段行偏移，两项实验均关。本版没有该行偏移补丁和 NB_TRIAL_VECTOR_SUPPORT。实例程序只准本机 target/int14 下的受核验版本，种子固定 17431，统一取消先前计划的 8 档，保留 32 和可选 12。原始导出相同，预跑 76247 已走过三帧，但仍共享部分追踪代码，不能据一次成功断言风险为零。
- Monster 57564 和 Classroom 42086 来自 production160，分别为 360²、种子 42 和 640 × 360、种子 4523，都是 128 样本、显式核心。新入口只准本机 target/int14/production，高 1080，关闭显式核心，禁用试验调度，拒绝上述种子、档位和 152、352 探索档。R8 手机显式对照和雾中限幅不运行。
- 出现 Hang、Metal 恢复、回退、重试或外部作业就保留证据，跳过该票，绝不借用旧时间。

## 参考图去重

工作区入口保留原采集脚本、已渲染的 EXR 和失败票据。音箱在 R14 的合成入口用[像素复核](replay/rc14/pixels14.py)，来解决不同分块的单精度全图均值恰好相等的问题。额外核验不同偏移、原始文件和解码后线性 RGB，单精度与双精度两道离群检查必须同时通过。相同像素只改 alpha、缺段、重叠、非有限数、异常暗帧仍被[测试](references/speaker_light/reducer-test.log)拒绝。供制作参考图的分支复用。

## 08:00 后冻结检查

| 发生分歧的位置 | 复核 | 决定 |
|---|---|---|
| 集成首档和焦散线 3981e353 的事故记录 | [Spring 请求](audit/spring-request.json)与本机实例程序 SHA 完全一致，输入也与[工程快照](audit/spring-control.json)一致。第 5 帧，2164 × 1080，32 样本，种子 17431，三次，PID 38114。[故障](audit/spring-hang.log)出现在原版。 | 禁止所有实例工程派发该档，已知和留出统一 12，Cycles 仍为 32。production 未触发此故障，在相同入口规则下使用 32。停用双向审验写入[离线断言](audit/hang-guard.json)。 |
| 水景与香水 | [水景](audit/water-request.json)为 g14a，3072、42、级联；[香水](audit/perfume-request.json)为 g14c，160、0.010、2027。[四个事件](audit/caustics3981.md)分别归档。 | 两个实验程序均未合入。连同潜在风险一起移出定稿配方。香水从 240 试起，三颗种子和 200% 不变。水景保留光路和 Cycles 8192 原档，Neo 普通波前 256，171、353、7919。换种子是为了避开旧组合，不能与旧档直接对比。 |
| 真实场景五笔与 R10 | [5603fd1e](candidates/explore-production-r29-integrated-5603fd1e/inspection.csv)直接基于 b01d63c0，无冲突。依次核对 ef3aa97d 法线、a28834e1 光滑玻璃出口轮盘、80946530 原图纹理和椭圆灯、35466ba1 凹凸蓝通道、5603fd1e 次表面直接光。 | 首轮隔离目录缺 quiet，补上后缺 target。补齐目录后[单独 86/86](candidates/explore-production-r29-integrated-5603fd1e/complete.log)，再叠首帧两项也[86/86](candidates/explore-production-r29-integrated-5603fd1e/plus-first-frame.log)。没有该组物理审查与本机十项完整回归，五笔暂缓，未默认启用。 |
| 教室随机种子和现有计时入口 | 首帧线 50287 在渲染后遇到 settings changed，原日志无法区分种子、采样和其他设置。production/cycles.py 已记录种子动画；huge/project.py 没做同样处理。 | 新[种子检查](replay/rc14/seed14.py)在加载后仅静音 cycles.seed 的动画曲线，保留场景的其余动画。计时、两个独立参考都要留下逐帧的样本数、种子、帧号。继续执行原先的前后设置比较，不放松任何光路验收。 |

首帧两项可以干净试套到 b01d63c0，也能在真实场景五笔之后试套。[本机完整分析](CANDIDATES.md)包括原版自身波动和慢项。单独 CPU 通过和同分支改动不涉及某个入口，都不能抵扣十项实测要求。
