# R18 接续清单

R17 只在隔离副本测量，保留 R14 已交付两版及 R15、R16 审计。先核对集成工作树、磁盘、FIFO 和是否已有本任务。使用集成分支，其他分支只读。

## 下一轮增加 Mac Studio 场景线

DK 在 R17 采集期间指定从 R18 开始加入 `explore/lagging-scenes-hard`。这条线负责 Scanlands 和 Racing car，起点为 MacBook 的 `explore/lagging-scenes` 上的 `66709ca864ab3d800aba69f7796d7a34fe72cc6a`。R17 没有把这条线加入当前受测版本，也没有提前打开新留出。

1. 先按原顺序核对八条线和仍待验的纠偏分支。随后同时 fetch `explore/lagging-speed`、`explore/lagging-scenes`、`explore/lagging-scenes-hard`。记录三条远端实取 SHA。若第三条尚未推送，保留待验证。
2. 用 `git merge-base --is-ancestor` 核对上述起点与双方的祖先关系。先审查公共历史和 MacBook 线，再用 `git rev-list --reverse --topo-order origin/explore/lagging-scenes-hard --not origin/explore/lagging-scenes` 查 Mac Studio 独有提交。对已移植过的同义提交再核对稳定 patch-id 和最终源码，尤其是世界光、AO、倒角、分层合成及相机策略，只应用一次。若历史改写，先重建真实分叉点。
3. 仅在隔离索引和构建中逐笔试套，逐处记冲突。先用合成工程证明已修正出错的 GPU 调度，再恢复实景。不能在旧版直接重放 R17 的 Scanlands、Spring 故障路径。Racing car 需完整保留两层和每层的样本覆盖。
4. 继续同机、同工程控制、同一高样本参考的十项逐笔对照，另测四个已知开发目标。纠偏允许报告实际开销，优化不得使通用场景变慢变差。任何缺证据的开关保留隔离。达标前不放展示图。新四景按 [R16 留出登记](../r16/HOLDOUT.md) 封存，最终冻结后才打开。

## 已拉取但不改变本轮基线的变动

见 [R17 第二次分支核对](pending-refs.csv)。MacBook 场景线从 51ef4738 到 0c02129a，增加 7 笔，提速线从 0e86a630 到 79a4157b 增加 1 笔。均只在临时索引检查，未写入默认渲染器。提速线独立诊断另列于 [R1 对照](SPEED-R1.md)。不要把新线自报或其他机器的速度填进这份表。

## 已知风险

- 先查[中断记录](incidents.csv)。音箱两个档、焦散、实例输出、动画双槽均有设备故障，须先有针对性的修复与无故障对照，严禁在当前故障组合反复排队。雾中限幅和 R8 手机显式内核对照仍禁跑。
- 六秒片要逐帧保留同一版本、同一工程的计时输出和线性信息。R17 的 Cycles 帧 13 遇到系统合成进程触发的设备恢复，不能把 13 帧拼进其他候选或外推。旧版高度不稳定的双槽专项不再启动。
- Mac mini 的系统卷空间紧张。先看余量，再决定是否有足够的工作空间，不能动其他人的数据或历史交付。按场景分票，锁龄最多 570 秒。
