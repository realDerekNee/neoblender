# 冻结前候选复验

## 首帧线的曝光和颜色转标量

依据首帧线[移植说明](../../first-frame/r11/PORT.md)。两项修复作为一个候选，源为 e8c77394 的集成曝光适配器和 acf0ff2e 到 ae4b13f9 的材料差分。按取用命令重组的合并补丁与发布物逐字节一致，[SHA-256 为 76a305d3…69704b](candidates/bistro/input.sha256)。基线 b01d63c0。正向试套、隔离副本反向检查和[三项胶片测试](candidates/bistro/film.log)均通过。[候选 release 构建](candidates/bistro/build.log)单独保留，与实际计时程序隔离。胶片在线性输出边界仅乘一次增益，视图 EV 仅用于显示。已有发光贴图抽样保留。

[本机工厂场景](candidates/bistro/ab-monster/before/run.log)中，RGBA 直接接粗糙度或金属度，原版两块都烘成了绿色 (0,223,0)，[候选](candidates/bistro/ab-monster/after/run.log)均为灰度 (192,192,192)。底色和显式分出的绿色通道保持不变。Bistro 的曝光系数 5 来自原线记录，本机没有拿该工程计分。

### 覆盖范围

在固定集成入口检查了四个公开工程的原始设置。下表的连接数统计所有加载的材质，包含不一定对成片有贡献的节点。不能用它推算最终有多少受影响的像素。

| 工程 | 实际分流 | 胶片系数 | 直接 RGBA → 粗糙度或金属度 |
|---|---|---:|---:|
| [Monster](candidates/bistro/ab-monster/scope-monster.json) | production | 1 | 16 |
| [Classroom](candidates/bistro/ab-monster/scope-classroom.json) | production | 1 | 0 |
| [Spring](candidates/bistro/ab-monster/scope-spring.json) | instanced | 1 | 13 |
| [Junk Shop](candidates/bistro/ab-monster/scope-junk.json) | instanced | 1 | 66 |

instanced 使用 bench/huge/bridge 的材料解析器，首帧补丁仅改 bench/production 的烘焙入口和 production 例程。不能声称它修复了实例工程里这类连接。三款产品、体积、焦散和影片均不经此烘焙路径。静态路径分析不能替代十项成对测量。

### 本机独立换序

先前的[检查票 48246](candidates/bistro/batch.log)在派发前遇 ffmpeg 51125，已排除。另开一张 Monster 本地回归票 [51535](candidates/bistro/ab-monster/ticket.log)，持锁 183 秒。只在本票内比较两个变体。两边各从 .blend 重新导出两次，顺序 A、B、B、A。A 为集成基线，B 为候选。按原始工程控制，1080 × 1080，32 样本，种子 17431，每次首帧后取两张热帧中位数。高样本参考交叉核验 40.418 dB。以下时间用于判断改动成本，不报相对 Cycles 倍数。

| 项目 | 原版 A | 候选 B | 改动后 |
|---|---:|---:|---:|
| 导出中位数 | 16.729 秒 | 16.657 秒 | −0.43% |
| 首帧中位数 | 5,582.73 ms | 5,483.49 ms | −1.78% |
| 热帧中位数 | 3,523.17 ms | 3,541.17 ms | **+0.51%** |
| 第一次对照的线性噪声 | 11.165520% | 11.165468% | −0.000052 个百分点 |

[四组实测](candidates/bistro/ab-monster/pair-4.json) · [解码像素和回执复核](candidates/bistro/ab-monster/verified-ab.json)。首组只有图集中的 3 张贴图和相应输出变化，34,489 个像素不同。换序后两次 B 的浮点输出一致。A 的两次输入文件、程序和种子相同，但第二次噪声升至 11.250725%，偏差从 −0.211% 到 −0.741%，变化集中在图下部。未出现明确设备错误、CPU 回退或重试。原版自身波动大于首组差异，不能据此断言候选稳定改善 Monster。

归档说明：两个候选的采集签名对应本机原文件。Git 归档统一日志行尾，并在候选 classroom14.py 的末尾去掉一个空行。核对该份本机签名时需在归档文本末尾补一个换行。定稿采集与计时程序的签名不做这种转换。

### Classroom 的种子复核

本机[独占票 55080](candidates/bistro/ab-classroom/ticket.log)加载后确实找到一条 cycles.seed 动画曲线。仅本进程静音该曲线。[渲染前逐次记录](candidates/bistro/ab-classroom/seed-check.json)三次均为 32 样本、17431、帧 1，[渲染后的原始设置校验](candidates/bistro/ab-classroom/cycles/run.log)全部通过。未改变采样数、几何动画、光泽过滤和反弹控制。先前首帧线报错只记录了设置不同，不能仅凭其日志反推唯一原因。

候选第一组 A 与 B 的浮点 RGB 逐位相同，线性噪声均为 6.582041%。换序至 B3 时监测到 5 个外部 ffmpeg 进程，立即退锁。整票作废，不重排，不能使用前半张票的耗时。[只读像素结果](candidates/bistro/ab-classroom/untimed.json) · [作废证据](candidates/bistro/ab-classroom/B3/trace/run.log)

### 首帧线回执交叉检查

冻结前读到的[首帧线 08:15 记录](candidates/bistro/port-0815.txt)含四景十组。按集成线的[线性噪声公式逐组复算](candidates/bistro/external-recomputed.json)，Monster 首组从 11.165520% 到 11.165468%，该线热帧增加 0.11%。手机种子 2027 从 4.169232% 到 4.169487%，两边走相同的产品程序，不能把微小波动归因于本补丁。香水两组、音箱三组无变化，不能抵扣香水 200% 目检。该线的 Classroom 和 Spring 在产生有效配对前均已退出。这些外部记录用于检查一致性，不计入本机独立回归和定稿计时。

### 准入决定

**本轮保留首帧纠偏为独立候选。** 0.51% 的额外热帧成本在这类纠偏的允许范围内。未满足的是本机全十项逐项不退的证据要求。Monster 有本机完整对照，Classroom 仅有图像诊断，另八项未形成集成线自己的合格前后对照，首帧线的原始图可以复核，不能替代本机全套。冻结版中的 production 仍可能漏读非单位胶片曝光，直接颜色转粗糙度或金属度仍有读错通道的风险。实例材质入口需单独核查。四项留出不用于作此决定。
