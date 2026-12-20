| 设备 | R6 产品档 | 对应小灯 | R6 物理档 | 对应小灯 | 物理审查 R1 |
|---|---:|---:|---:|---:|
| CPU | [45/45](post-r6/cpu-product-common.csv) | [6/6](post-r6/cpu-product-needle.csv) | [45/45](post-r6/cpu-physics-common.csv) | [6/6](post-r6/cpu-physics-needle.csv) | [45/45](physics/cpu-reference.csv) |
| METAL | [45/45](post-r6/metal-product-common.csv) | [6/6](post-r6/metal-product-needle.csv) | [45/45](post-r6/metal-physics-common.csv) | [6/6](post-r6/metal-physics-needle.csv) | [45/45](physics/metal-reference.csv) |

上述通用测试使用审查线指定的标准输入，单列 R6 原生默认和物理档。它们不能代替每个 .blend 场景下的线性回放或速度测量。

[video-denoise](physics/motion/video-denoise/summary.json) 诊断序列有 17/17 帧达到逐帧 PSNR 基线，相邻误差差分 RMS 为基线的 0.953 倍，通过 17 帧全过且 RMS 比不超过 1.10 的标准。

[video-10x](physics/motion/video-10x/summary.json) 诊断序列有 0/17 帧达到逐帧 PSNR 基线，相邻误差差分 RMS 为基线的 1.817 倍，未通过 17 帧全过且 RMS 比不超过 1.10 的标准。
