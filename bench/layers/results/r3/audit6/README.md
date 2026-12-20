# R6 移植复测

`explore/render-layers` 在 `1635e9f` 上依序应用 `1134121`、`cb431ae`、`01944c2`、`c28a1dc`、`38f31e5`。临时工作树无冲突，业务分支快进至 `46328e7`。本机用审查线 `8f882a93` 工具直接构建该提交，识别为 `native-r6`，见 [探针记录](manifest.json)。Cycles 来自审查线 R6 标准目录的双种子输入，验收程序再次校验了各档计划。

| 实测 | 物理档 | 产品档 |
|---|---:|---:|
| [公共物理检查](checks.csv) | 45 / 45 | 45 / 45 |
| [小灯](needle.csv) | 6 / 6 | 6 / 6 |
| [Cycles 场景均值](cycles.csv) | 9 / 9 | 9 / 9 |
| [固定样本空间检查](cycles.csv) | 7 / 9 | 7 / 9 |
| [能量](energy.csv) | 通过 | 通过 |

两个档位的互易误差均低于 0.1% 上限。清漆、介电层、金属、粗玻璃依次为 0.00001026%、0.00001017%、0.00000930%、0.00002728%。

两档分别实跑，`port2` 为 26.3147%，`port60` 为 6.7561%，逐项上限均为 5%。[固定预算总验收](summary.csv) 退出码为 1，`port_check.py` 的移植回归通过。本线没有在这次复测中补跑 16384 spp 收敛。两项仍按未过处理。

2026-12-20 14:23:41 至 14:24:06，同一 FIFO 时段依次执行 [物理](physics.json)、[产品](product.json) 和 [不钳制对照](control.json)。批量包装器只调整排队边界，使用官方 `execute(..., parent_lease=True)`。离开队列后评分。以下是用同一套工具分档排队的等价复现命令。请在工具副本上执行。

```sh
export R6=/Users/dereknee/Documents/flowith-space/neoblender-physics-audit/r6
TOOLS="$R6/tools/bench/physics"
python3 "$TOOLS/accept.py" --repo . --ref 46328e7 --profile both --cycles-from "$R6/standard" --out target/check-46328e7
python3 "$TOOLS/port_check.py" --out target/check-46328e7
```
