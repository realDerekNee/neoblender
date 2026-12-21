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
