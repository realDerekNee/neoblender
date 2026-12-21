# R15 回归记录

冻结提交为 `730e21b470ff72d2b7300ad3cab7bb2e7bd7b24b`。在 `a91bb5fd` 的渲染源上重建并先做测试，再提交冻结清单。两者的渲染器、桥和基准源码相同。七个新产物均与 FREEZE-2 的 SHA-256 一致，见[二进制核对](binary-check.csv)。这项检查只能说明版本一致，耗时取自新票。

|检查|本轮结果|证据|
|---|---|---|
|Rust 工作区，不过滤用例|741 通过，1 失败，53 默认跳过|[完整记录](workspace.log)|
|默认跳过的用例|53 个名称全部在本轮独立运行时通过|[逐项映射](supplements.csv)|
|Python 各组|主组 318 项，体积 5 项，兼容 6 项，采集和验收 14 项，各组通过|[主组](python-final.log) · [体积](python-volume9-recheck.log) · [兼容](compat-tests.log) · [验收](delivery-recheck.log)|
|CPU 产品档和物理档|各 45/45，另各 6/6|[产品](post-r10/cpu-product-common.csv) · [物理](post-r10/cpu-physics-common.csv)|
|Metal 产品档和物理档|各 45/45，另各 6/6|[产品](post-r10/metal-product-common.csv) · [物理](post-r10/metal-physics-common.csv) · [小灯](post-r10/metal-product-needle.csv)|
|动画和切换|动画回归通过，连续三次切换通过|[动画](core-animation.log) · [第 1 次](switch-0.log) · [第 2 次](switch-1.log) · [第 3 次](switch-2.log)|
|本轮体积线候选|隔离验证了覆盖率与钳制运算的顺序，1/1|[输出](port-unit.log) · [验证脚本](check-port.py)|

## 冻结版的失败

`crates/neoblender-render/src/lib.rs:710` 的 `tests::gpu_matches_cpu_in_a_window` 在默认配置下只有 **36.8 dB**，要求高于 38 dB。相同设备裁窗与全图裁切先通过，失败发生在跨 CPU 和 GPU 的 RGBA 对照。比较的是 160×120 图中从 (37,29) 起的 61×45 区域，固定 16 样本、种子 9、无降噪。单独关闭 core 和 wavefront 仍[复现](window-fusion.log)。改用[场景控制](window-scene.log)或[物理参考](window-strict.log)各自通过。原版保留该失败。另在隔离副本中定位到互易能量计算的宽度选择，见[设备差异与补丁](window/REPORT.md)。

首次执行采集器测试时，签署前尚无 delivery.sha256，两个用例报 FileNotFoundError。保留[首次记录](delivery-tests.log)。生成清单后的 14 项均通过。Metal 检查点和恢复测试的重试由测试主动注入故障，见[专项日志](metal-correctness.log)，与正式场景计时隔离。雾中限幅与已知 Hang 的显式路径不作故障复现。

[验证脚本](verify-tests.py)逐行读取本轮日志，按测试名核对，输出[可机读摘要](test-summary.json)。各工序重叠用例没有加总。物理测试走独立 FIFO 票，采集器每次计分还检查 CPU、Metal 和两个档位的全部检查名及通过位。真实项目的历史参考交叉检查只用于验证收敛性，见[记录](reference-check.json)。本轮实际比较使用本轮重新生成的参考。

## 计时结束后的独立测试

|对象|结果|范围|
|---|---|---|
|[运动与时序](motion/REPORT.md)|加速 0/17，时序降噪 17/17，均无 CPU 回退|17 帧运动物体，不能认证六秒片|
|[部分覆盖](candidate/REPORT.md)|12 组改善，24 组逐位相同|三条路径，未计时|
|[CPU 原始宽度修补](window/REPORT.md)|原裁窗 40.164 dB，渲染库 397 通过，0 失败，51 默认跳过|相对原渲染库只改变 1 项结果。修补版全工作区因独占条件丢失未完成|
|修补版 CPU 物理回归|产品档和物理档各 45/45 和 6/6|[同一输入与图像哈希](qa-crop/physical.json) · [产品档](qa-crop/cpu-product-common.csv) · [物理档](qa-crop/cpu-physics-common.csv)|

独立测试的 head 字段指源代码基线。执行程序摘要及差异补丁另列，不将不同构建的结果计入冻结版成绩。
