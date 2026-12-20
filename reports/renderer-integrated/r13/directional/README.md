# 从两条材质路径区分手机追踪成本

## 产品档的额外出射项

本轮手机使用场景保存的钳制、光泽过滤和深度。[运行日志](../stills/phone_dark-qualify/auto0.023-128-365/run.log)显示 reference=false、reciprocal=true、filter_glossy=true，Shader 有互易计算能力。单个闭包是否使用互易模型还取决于 transport.directional。pathtracer/transport.rs 在有保存参数、未启用严格档时把它置为 1。metal_pt.metal 的 build_closure 按此选择方向性模型。

1. R7 移植 8cc86471 让 Rust 的 compensated_lobe 对方向性闭包提前返回，跳过后续 exit_layer。Metal 的同名函数和采样分支也做了保护，5a346b4a 将条件整理为 use_directional。
2. 原 2227d767 的 Metal 累加仍在 compensated_lobe 返回以后无条件乘 exit_layer。d4b69a44 上见 1734、1774 行。即使方向性材质已经按其模型求值，仍可能再乘一个出射系数，并在有清漆或介电层时运行 16 点积分。CPU 的对应路径没有这个乘法。
3. [修补](directional.patch)在 exit_layer 入口对方向性闭包直接返回 1，统一保护调用点，保留严格档与原生互易模型的计算顺序。不改钳制、深度、采样、灯槽、材质数据布局和着色器缓存。只修改通用 Metal 路径。超大场景的独立模板和其它后端需另做验证。

从 d4b69a44 归档到本树 .integrate/directional13，实际套用并[构建完成](isolated.log)。[文件指纹](candidate.sha256)固定候选，未替换目标程序。使用 [CPU 检查](../replay/directional_test13.py)提取改动前后的 Metal 函数体，替换地址空间限定与表查询，分别编译 NB_REF 为 0、1 的测试。合成输入中，10240 个方向性调用有 3658 个在旧版得到非 1 系数，修补后全部返回 1。模拟查表从 71168 次降为 0。其余 30720 次新旧结果和调用次数相同。见[结果](dispatch.json)。这些数字验证分支行为，不能换算为场景速度或亮度。

本机独立 Metal 命令行工具报告[组件缺失](product.log)，Rust 构建也不会编译运行期的 Metal 源码。尚未在 Metal 上验证补丁、实景能量或耗时。按十项不回退要求，保留独立候选，默认程序未改，R13 全部成绩仍来自原版。复现入口为 [隔离构建](../replay/build_directional13.sh)。

## 严格档的另一处成本

内核线 1b7d97bd 在相同输入、种子和上限下对拍，三颗种子追踪中位数 59.20 → 136.97 ms，集成约慢 2.31 倍。两边实采约 3.52。固定 4 样本分段诊断中，着色 65.70 → 120.01 ms，求交 27.20 → 18.14 ms，阴影 12.58 → 7.39 ms。分析来自原线[实测](execution.csv)和[分段探针](profile.csv)，未计入本轮项目成绩。

严格档在 34e58f45 移除了 fixed_exit_factors 的共享路径。R6 联合透过率要求给下层积分加上清漆透过权重。当前预先计算的介电层均值没有这个权重，不能直接重用。速度内核线 R165 正在验证加权重用与固定槽共享，本文的方向性修补对严格档不生效，不能拿 2.31 倍作为它的收益。两处需分别对拍。

## 版本交接

两张对拍票均在独占预检退出，没有 GPU 结果。候选 CPU 产品档和严格档 45/45、6/6，见[候选验证](GPU.md)。独立的实例管线编译 huge/base.metal，入口和 material_nodes.metal 与 40cff558 一致。diffuse_cover 分支在 K_DIFFUSE 上保留一次出射项。将普通路径提前返回套入实例模板会漏掉这层，已用[反例测试](cover-check.json)拒绝。本次不重复摘取皮肤修复。

后续 R10 五笔按 DK 指示一并接入，普通路径从 c865bcca 获取本补丁。R13 时间全部作历史记录。新版本的定稿状态以[新目录](../../r14/FINAL.md)为准。
