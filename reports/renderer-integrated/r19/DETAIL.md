# 引导降噪的细节复核

**R18 撤回 Lone Monk 的同画质认证。Racing car 与 Barcelona Pavilion 均保留。** R19 同一批固定框对 Lone Monk 仍只通过 2/8，不能以整图噪声更低记分。[更正表](r18-review.csv)覆盖旧报告中三项的认证状态。旧轮的原始记录和定稿均未改动。

[固定规则](DETAIL-PLAN.md)与[坐标](windows19.json)先于逐框复核提交到集成分支 `a8da0903`。每张表中一行是同一个种子、同一个固定框，四列依次是 Cycles 256 的两个独立种子、同票 Cycles 32 和引导降噪 Neo。请把原图切到 100% 查看。按 8 位显示图的 RGB 平均绝对误差判定，以下差额等于 Neo 减 Cycles，正数越线。黑灰缺图格没有用于计算。

## R18 更正

|项目|票|逐框通过|最大差额，显示级|更正后的同质成绩|
|---|---:|---:|---:|---|
|[Racing car](detail-r18-raceC.png)|28033|8/8|−1.174|保留 1.273×|
|[Barcelona Pavilion](detail-r18-barcaC.png)|24729|8/8|−0.092|保留 1.088×|
|[Lone Monk](detail-r18-loneC.png)|25813|2/8|+1.050|撤回|
|[Scanlands](detail-r18-scanlands.png)|30933|缺配对|—|原票中断，继续无分|

## R19 独立复测

|项目|票|逐框通过|最大差额，显示级|判定|
|---|---:|---:|---:|---|
|[Racing car](detail-r19-raceC.png)|84855|仅首颗 4/4|−1.819|第二颗设备恢复，整票弃用|
|[Barcelona Pavilion](detail-r19-barcaC.png)|83918|8/8|−0.793|本票 Cycles 线性偏差越线，不能认证|
|[Lone Monk](detail-r19-loneC.png)|82284|2/8|+0.840|整图通过，细节失败|
|[Scanlands](detail-r19-scanlands.png)|65133|缺配对|—|动态提交仅完成 Neo 诊断|

### Lone Monk 的失败位置

|框|R18 种子 17431|R18 种子 7927|R19 种子 17431|R19 种子 7927|
|---|---:|---:|---:|---:|
|高窗|+1.010|+0.959|+0.670|+0.646|
|屋瓦|+1.047|+1.050|+0.840|+0.814|
|门廊|−0.759|−0.783|−0.884|−0.932|
|前景推车|+0.072|+0.023|+0.041|+0.012|

R19 种子 17431 的屋瓦，Cycles 为 3.659，Neo 为 4.499。门廊的改善不能抵消瓦片、高窗和前景偏差。这个测试能指出哪里离参考更远，单凭误差不能断定成因都是降噪。

[自适应诊断](detail-r19-adaptiveLone.png)仅 4/8。[同一份末帧标准处理](detail-r19-standardLone.png)为 2/8，[简化预滤](detail-r19-tailLone.png)为 3/8。三组均无分。滤波和采样成本分别见 [FILTER.md](FILTER.md)、[CAMERA.md](CAMERA.md)。

## 复核

[每框明细及源图散列](detail-boxes.csv) · [汇总与四列图散列](detail-results.csv) · [取图及逐像素核对](detail19.py) · [独立复算](audit_panels19.py) · [验收逻辑](detail_gate19.py)。正本按两倍绝对误差的整数和比较。独立复算只读四列 PNG 和表格，无须原始浮点缓冲。主表使用同一检查，缺任何框或种子均不得出分。
