# R18 分支、冲突与取舍

所有树均在私有 Git 索引生成。本轮工作树分支只保存报告、候选补丁和复核代码。未改默认渲染器。下列「保留」仅指进入隔离测试。

## 取样顺序与依赖

- 按[原八线及纠偏线清单](branches.csv)顺序取快照。首次取样时 Studio 线尚不可见。前两条 Mac 线按[逐笔补丁](changes.csv)入隔离树，15 个变化全部干净，所得 `seeds` 为 `52e9a98d`。
- 随后取到提速线 `351158b8`、场景线 `df64e10c`、Studio 线 `6e4a5f63`。[二次核对](late.csv)记录完整 SHA、稳定 patch-id 和来源。后两者的真实合并基点为 `66709ca8`，Studio 独有 5 笔。先取 MacBook 两线独有变化，再处理 Studio。世界光、图层组合、AO 与倒角的公共历史只引入一次。
- 第一组诊断从 seeds 继续，用本地分批、嵌套凹凸、距离灯、静态 BOX 顶点位移、Hosek 天空和 Quadratic 强度处理。第二组从 **seeds 重新派生**，以新上游的相机、嵌套凹凸、距离曲线、波前分批为准，仅在缺口上补本地代码。两套灯光数据布局和两套波前调度互斥。
- [文件级清单](reconciliation.csv)各列为阶段、来源、路径、处理方式、内容是否改变和最终 SHA-256。[各树](stages.csv)与[本地补丁链](local.csv)给出父树和产物，不能把 stages 文件当作单一线性提交历史。

## 逐处处理

|来源|冲突位置|处理|
|---|---|---|
|054c410f、20bea509|通用 Metal 库与发光面队列|补丁直接应用。编译发现诊断条件先移动了 stage 字符串，后续检查再借用失败。仅把模式改为借用，保留诊断时禁用预编译库的条件。351158b8 为说明文件。|
|990e65b3、df64e10c|相机导出、有限距离灯、贴图|直接应用。使用上游重建的辅助图、Smoother Step 范围灯和准确的贴图错误。旧的本地输入封装不叠加。|
|9410b46f|instanced.metal 一处|保留透明、丝绒、卡通等加权法线，次表面只累计没有参与散射的权重。|
|9410b46f|instanced.rs 一处|保留重建辅助图、请求通道和噪声辅助图标记。仅在带辅助图的扩展 Combined 上做辐射匹配，保留原始输出。|
|ec82d9a2|instanced.rs 一处|一起记录 film_ao、wave_bands 和 submission_ms。波前按活动行分批，队列地址相对分批，像素和采样索引保持全图坐标。|
|0a2b85db|instanced.rs 三处|分别保留 noisy_guides 选择、请求的两个辅助图通道和重建输出。仅显式噪声辅助图使用 denoise_camera_film，保留未滤通道及报告字段。|
|3c54175d|instanced.rs 四处|介质图生成、Principled 活性分析、透明项合成、指令数测试均保留 MacBook 版本。|
|3c54175d|instanced.metal、guides.rs、pipeline.rs 各一处|保留现有相机足迹、噪声辅助图约定和阴影特化条件。|
|3c54175d|material_nodes.metal 四处|保留足迹定义、坐标模式、局部坐标偏移及凹凸步长的同一套实现。该提交整体待验，不单取加大命令预算的部分。|
|6e4a5f63|live_film.py、plain_output.py 各一处|保留现有 AO 显式请求及仅 Combined 的通道集。|
|6e4a5f63|instanced.rs、instanced.metal 各一处|统一 Combined 判定。传播透明深度到阴影遍历，未请求 AO 时仍给采样器保留原维度。|
|本地补齐|长路径、软化灯和几何|非波前也按行限制，回放分析保留 mode，延迟可见性仍覆盖全图。时间戳开关提前到分批计算前。二次衰减沿用原生距离平方，Smooth 只做软化比值，同步作用于采灯和命灯。静态非彩色 BOX 复用 production 的位移语义并分离实例共享顶点。|
|本地补齐|天空、CPU 与测试|用 Hosek XYZ 系数求方向辐射，系数来源及许可随 [补丁](series/hardSky.patch)。重放 R17 缓存布局测试和 R16 CPU 粗糙度修补。|

## 调度检查

405 高合成相机。每个对照 12 样本、种子 17431、三帧。全局和透明路径分别切为 19 带，七阶段波前和长路径各 5 带，四组最大绝对差均为 0。长路径最长单次提交从 18.78 ms 降至 6.25 ms。首张合成票误把多阶段断言套到单阶段，撤票后按真实深度重新核验，波前仍验证活动路径非空。

[单阶段](evidence/rowRay/global-test.json) · [透明](evidence/rowRay/alpha-test.json) · [波前](evidence/bandsWave/global-test.json) · [长路径](evidence/bandsLong/global-test.json)
