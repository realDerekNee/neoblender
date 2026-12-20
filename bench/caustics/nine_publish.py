"""Finalize only fully validated configurations. Keep every single-seed miss in the ledger."""
import contextlib
import io
import sys
from datetime import datetime

from nine_validation import ledger
from nine_controls import report, names as plain
from nine_score import read, ROOT, inspect, criteria
from nine_board import summary, names, label, control
from nine_confirm import seeds


def make(repeats):
    with contextlib.redirect_stdout(io.StringIO()):
        inspect()
        table=ledger()
        report("r9d",repeats,("default",))
    picks={}
    all_configs=read(ROOT/"compare.csv")
    for n in names:
        group=[r for r in table if r["scene"]==n]
        choices=[r for r in group if r["matched_x"]]
        if choices:
            point=min(choices,key=lambda r:r["median_ms"])
            picks[n]=(point["setting"],list(seeds))
        else:
            # A single charted image is not a matched holdout result.
            co=next(r for r in group if r["screen_x"])
            picks[n]=(co["setting"],[42])
    (ROOT/"picks.txt").write_text("".join(n+" "+cfg+" "+" ".join(map(str,s))+"\n" for n,(cfg,s) in picks.items()))
    summary(picks,ROOT)
    sel=read(ROOT/"summary.csv")
    ctr=read(ROOT/"controls-summary.csv")
    tickets=read(ROOT/"queue.csv")
    now=datetime.now().strftime("%Y-%m-%d %H:%M")
    passed=[v for v in sel if v["x"]]
    hit=[label[v["scene"]] for v in passed if float(v["x"])>=10]
    start=["# 玻璃与焦散 R9 · 1080p 验证","",
           f'{now} PST　|　Mac mini M4 Pro，20 核 GPU　|　`explore/renderer-caustics`　|　渲染代码 `ab54a395`',"",
           f'**{len(passed)}/4 景通过三种子复验，{len(hit)}/4 景达到同画质 10×。** '
           +("达到目标的场景为"+"、".join(hit)+"。" if hit else "")
           +"实验开关全部保持默认关闭。未修改通用路径的默认抽样策略。","",
           "![四景速度对比](speed.png)","",
           "| 场景与并排图 | 上轮已报 | R8 旧配置复测 | Cycles 自适应 | R9 首帧中位 | R9 同画质 | 三次范围 | 距 10× 的时间差 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sel:
        n=r["scene"]
        base=f'| [{label[n]}]({n}.png) | {float(r["previous_x"]):.2f}× | {float(r["baseline_x"]):.2f}× | {float(r["cy_ms"])/1e3:.3f} s |'
        if not r["x"]:
            start.append(base+" — | 未确认 | — | — |")
            continue
        lag=float(r["extra_ms"])
        delta=("需再省 " if lag>0 else "余量 ")+str(round(abs(lag)))+" ms"
        start.append(base+f' {float(r["median_ms"])/1e3:.3f} s | **{float(r["x"]):.2f}×** | {float(r["min_x"]):.2f}–{float(r["max_x"]):.2f}× | {delta} |')
    start += ["","上轮和 R8 复测列是种子 42 的单帧，R9 列只统计同一配置在 101、353、587 上全部通过的三张。时间已含 BVH、场景上传、库和管线准备、路径追踪、读回和 OIDN，不含应用启动、排队和写盘。每张新开进程，保留操作系统缓存。分母为 Neo 实测首帧。分子沿用上轮冻结的同机 Cycles 自适应首帧，威士忌上限 512，其余 1536。本轮未重计 Cycles，也没有 CPU 补图。","",
        "[首批筛选与 27 帧对照](screen/README.md) · [最终配置与各项最差余量](summary.csv) · [复验表](validation.csv) · [全部逐帧结果](compare.csv) · [分阶段计时](profile.csv) · [图像和参考哈希](quality.csv)","",
        "## 画质验收","",
        "两边都与同一份未降噪的固定样本参考比较。威士忌用独立两半交叉 40.222 dB 的 12,288 spp 参考，其余三景用 8192 spp。全图 PSNR、SSIM、边缘、主体和第二局部五项逐一核对。水杯还要逐条通过 18 个亮带边缘的 10%–90% 宽度检查，绝对误差最多 1 px。表中每列分别取三个验证种子的最小余量，除 SSIM 外均为 dB。","",
        "| 场景 | 样本上限 | 全图 | SSIM | 边缘 | 主体 | 第二局部 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for r in passed:
        start.append(f'| {label[r["scene"]]} | {r["cap"]} | '+" | ".join(format(float(r[m]),"+.7f" if m=="ssim" else "+.4f") for m in criteria)+" |")
    start+=["","[第一轮名单](holdouts-r9d-1.txt)仅按种子 42 的合格首帧排序后冻结。第一轮威士忌 8.05×，香水 7.74×。钻戒 1408 档种子 101 和 353 的全图分别低 0.015 和 0.035 dB，切面也略低。水杯 640 档种子 101 在 x=1261 的下侧宽 1.019 px，587 的杯壁低 0.016 dB。两个档都只通过 1/3，未列为确认速度。","",
        "后续补档沿用这三个种子，属于看过首轮结果的复测。要求筛选帧与三张验证帧均过线，多个合格档取三次首帧中位数最小者。没有替换不利的种子。失败和中断的组都保留在[逐组记录](validation.csv)。图片用三张中按耗时居中的一张，未确认的场景只显示筛选帧。",""]
    water=next((r for r in passed if r["scene"]=="water"),None)
    if water:
        start.append(f'水杯 {water["cap"]} 档三张合计 54/54 条边合格，最差绝对宽度误差 {float(water["peak_px"]):.4f} px。')
    else:
        start.append("水杯没有取得三种子都合格的新档位，先前的 10.55× 保留为历史单帧。")
    start+=["[逐种子逐边的宽度、峰值和偏差](water-edges.csv)","","## 追踪成本","",
        "| 场景 | R8 → R9 追踪 ms | 变化 | R9 平均 spp | R8 → R9 ns/样本 |",
        "|---|---:|---:|---:|---:|"]
    for r in passed:
        a,b=float(r["trace_base"]),float(r["trace_ms"])
        start.append(f'| {label[r["scene"]]} | {a:.0f} → {b:.0f} | {(b/a-1)*100:+.1f}% | {float(r["mean_spp"]):.1f} | {float(r["baseline_ns"]):.2f} → {float(r["ns"]):.2f} |')
    start+=["","- 威士忌的主要收益来自减少实际追踪的光路。对未发生漫反射的连续玻璃链按存活概率计权，再让稳定接收区提早停止。R8 原配置平均 306.34 spp。单样本成本反而升高。相同 320 上限下，单改相机采样排序前后的追踪分别为 4054.82 与 4055.63 ms，输出哈希相同，没有计作提速。",
        "- 香水上轮首帧含 607 ms 编库，本轮 R8 原配置命中缓存。跨轮速度变化不能全部归因于算法。钻戒的高折射率切面仍受噪点限制。",
        "- 尝试了每盏矩形灯各取一个样本，在直采和 BSDF 撞灯处一致调整 MIS。威士忌 256 上限每样本 13.81 ns，杯底仍低 0.34 dB。不会默认启用。",
        "- 按实际相机逆 CDF 交换重叠样本，288 上限的威士忌杯底余量转正但全图下降 0.82 dB。香水 640 档瓶身提升 0.98 dB，倒影下降 0.69 dB。钻戒单列验证。五项分别过门槛才算合格。",
        "","## 非玻璃默认入口","",
        "![手机、音箱、教室、Monster 并排图](defaults.png)","",
        f"新旧构建清除焦散参数，均不设 `NB_RENDER_CORE`。每景每版本 {repeats} 个进程，每个进程连续三帧。首帧和后两帧分开统计，中位数以毫秒计。取各进程第三帧比较原图，表中为组间最大差异。教室和 Monster 用相同已有快照与本分支读入器，未引入其他分支的额外材质特性。","",
        "| 场景 | 分辨率 / spp | R8 → R9 首帧 | R8 → R9 热帧 | 热帧变化 | 差异像素 | 最大色阶差 |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for r in ctr:
        start.append(f'| {plain[r["scene"]]} | {r["w"]}×{r["h"]} / {r["spp"]} | {float(r["r8_cold"]):.1f} → {float(r["new_cold"]):.1f} | {float(r["r8_warm"]):.1f} → {float(r["new_warm"]):.1f} | {float(r["warm_pct"]):+.2f}% | {int(r["diff_pixels"]):,} | {int(float(r["peak"]))} |')
    start+=["","首帧含系统编译缓存的影响。短测不能证明所有场景零减速。所有新增实验都限制在显式开启的 studio 路径，并且默认关闭。没有按场景名判断是否走优化。","",
        "[逐进程原始时长和哈希](controls-frames.csv) · [配对差值](controls.csv) · [回归汇总](controls-summary.csv)","",
        "## 设备、排队与复核","",
        f'- [本线 FIFO 回执](queue.csv)共 {len(tickets)} 次持锁，最长 {max(int(t["elapsed_sec_rounded"]) for t in tickets)} 秒。队列等待未计入渲染。全部为本机 Metal，单工作树仅一个排队进程。独占冲突弃样，未中断其他进程。',
        "- 13:17:11 PST，额外的手机 R8 显式内核对照触发 Metal Hang，退出 76，已登记停用。未重试或追查。未报告显式内核整组速度。该次排在四个默认对照和首轮三种子测试之后。",
        "- 初版的玻璃链开关与已有通用开关重名，误走通用入口的一帧不计成绩。R9d 使用独立的 `NB_CAUSTICS_VNDF_CHAIN`。脚本 52 项、渲染单元 20 项、白炉等物理 9 项通过。没有重跑完整物理矩阵。",
        "- 代码、配置和报告随独立分支提交。固定测试集保留的四景未读取、未渲染。没有合入 dev。"]
    (ROOT/"README.md").write_text("\n".join(start)+"\n")
    print("finished",now,"paired",repeats,"receipts",len(all_configs))


if __name__=="__main__":
    make(int(sys.argv[1]))
