"""Print the current uniform-camera crop report from integer products and linear scores."""
from pathlib import Path
from statistics import median
import csv

ROOT = Path(__file__).resolve().parent
with (ROOT / "matched-boxes.csv").open() as f:
    rows = list(csv.DictReader(f))
labels = dict(shadow="柔影", lower_left="左下圆角", lower_mid="底面弧线",
              lower_right="右下圆角", upper_left="左上轮廓", fabric="受光织纹",
              dark_weave="暗部织纹", emitter="发光条")
seeds = ["365", "2027", "7919", "1709", "8867", "3209"]
names = list(dict.fromkeys(r["name"] for r in rows))
index = {(r["arm"], r["seed"], r["name"]): r for r in rows}
assert len(names) == 12 and len(rows) == len(index) == 288


def passed(row):
    c, n, ref = (int(row[k + "_dot"]) for k in ("cycles", "neo", "reference"))
    return 100*n >= min(90*ref, 100*c - 2*ref)


print("# 统一相机下的音箱细节")
print("""
[六张原尺寸对比图](UNIFORM.md) · [坐标预登记](PLAN.md) · [全部计分明细](matched-boxes.csv)

A 为统一入口原配置，D 为单漫反射、预编译和三项细节开关全开。所有成对数值均按 Neo / 同票 Cycles 排列。前四框来自统一包，下八框是本线预先登记的线性检查区。只在这八框中另外评分线性 RMSE。

每颗种子、每个框分别判。误差须不高于同票 Cycles。投影下限取 90% 和 Cycles 减 2 个百分点中的较小值。投影按整数点积判断，舍入仅用于展示。这里的双门列表示显示图的 RMSE 和投影同时通过。

## 六颗种子的中位数和达标次数

| 区域 | A 显示 RMSE | D 显示 RMSE / Cycles | D 线性 RMSE / Cycles | A → D 投影通过 | D 双门 |
|---|---:|---:|---:|---:|---:|""")
for name in names:
    a, d = ([index[k, s, name] for s in seeds] for k in ("A", "D"))
    med = lambda r, key: median(float(q[key]) for q in r)
    linear = f"{med(d, 'linear'):.6f} / {med(d, 'linear_cy'):.6f}" if name in labels else "—"
    print(f"| {labels.get(name, name)} | {med(a, 'neo_rmse'):.3f} | "
          f"{med(d, 'neo_rmse'):.3f} / {med(d, 'cycles_rmse'):.3f} | {linear} | "
          f"{sum(map(passed,a))} → {sum(map(passed,d))} | {sum(r['passed']=='True' for r in d)}/6 |")

for seed in seeds:
    print(f"\n## D · 种子 [{seed}](matched-{seed}.png)\n")
    print("| 区域 | 线性 RMSE | 显示 RMSE | 投影 | 下限 | 投影达标 | 双门通过 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name in names:
        row = index["D", seed, name]
        linear = (f"{float(row['linear']):.6f} / {float(row['linear_cy']):.6f}"
                  if name in labels else "—")
        sharp = passed(row)
        assert str(sharp) == row["sharpness_pass"]
        ok = sharp and int(row["neo_sse"]) <= int(row["cycles_sse"])
        assert str(ok) == row["passed"]
        floor = min(.9, float(row["cycles_projection"]) - .02)
        print(f"| {labels.get(name, name)} | {linear} | "
              f"{float(row['neo_rmse']):.3f} / {float(row['cycles_rmse']):.3f} | "
              f"{float(row['neo_projection']):.2%} / {float(row['cycles_projection']):.2%} | "
              f"{floor:.2%} | {'是' if sharp else '否'} | {'是' if ok else '否'} |")
