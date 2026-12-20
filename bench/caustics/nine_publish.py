"""Rebuild the annotated December 20 R9 report from the pinned experiment.
For new trials use nine_score, nine_validation and nine_controls separately.
"""
import contextlib
import io
import sys
from datetime import datetime

from nine_validation import ledger
from nine_controls import report, names as plain
from nine_score import read, ROOT, inspect, criteria
from nine_board import summary, names, label, width_sheet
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
    # Narrative observations below refer to these exact runs. Do not
    # silently attach them to later experiments or incomplete receipts.
    assert repeats==2 and len(all_configs)==83
    assert [config.split("-")[-2] for config,_ in picks.values()]==["304","752","1216","704"]
    assert all(len(ss)==3 for _,ss in picks.values())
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
    start += ["","上轮与 R8 复测列是种子 42 的单帧，R9 列只统计同一配置在 101、353、587 上全部通过的三张。时间已含 BVH、场景上传、库和管线准备、路径追踪、读回和 OIDN，不含应用启动、排队和写盘。每张新开进程，保留操作系统缓存。分母为 Neo 实测首帧。分子沿用上轮冻结的同机 Cycles 自适应首帧，威士忌上限 512，其余 1536。本轮未重计 Cycles，也没有 CPU 补图。","",
        "[首批筛选与 27 帧对照](screen/README.md) · [Cycles 原始对照](cycles.csv) · [逐张独立复算](selected.csv) · [最终配置](picks.txt) · [各项最差余量](summary.csv) · [复验表](validation.csv) · [全部逐帧结果](compare.csv) · [分阶段计时](profile.csv) · [图像和参考哈希](quality.csv)","",
        "## 画质验收","",
        "两边都与同一份未降噪的固定样本参考比较。威士忌用独立两半交叉 40.222 dB 的 12,288 spp 参考，其余三景用 8192 spp。全图 PSNR、SSIM、边缘、主体和第二局部五项逐一核对。水杯还要逐条通过 18 个亮带边缘的 10%–90% 宽度检查，绝对误差最多 1 px。表中每列分别取三个验证种子的最小余量，除 SSIM 外均为 dB。","",
        "| 场景 | 样本上限 | 全图 | SSIM | 边缘 | 主体 | 第二局部 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for r in passed:
        start.append(f'| {label[r["scene"]]} | {r["cap"]} | '+" | ".join(format(float(r[m]),"+.7f" if m=="ssim" else "+.4f") for m in criteria)+" |")
    start+=["","[第一轮名单](holdouts-r9d-1.txt)仅按种子 42 的合格首帧排序后冻结。第一轮威士忌 8.05×，香水 7.74×。钻戒 1408 档种子 101 和 353 的全图分别低 0.015 和 0.035 dB，切面也略低。水杯 640 档种子 101 在 x=1261 的下侧宽 1.019 px，587 的杯壁低 0.016 dB。两个档都只通过 1/3，未列为确认速度。","",
        "后续补档沿用这三个种子，属于看过首轮结果的复测。要求筛选帧与三张验证帧均过线，多个合格档取三次首帧中位数最小者。没有替换不利的种子。所有进入验证的配置均列入[逐组记录](validation.csv)。图片用三张中按耗时居中的一张。", "",
        "原尺寸局部复核中，威士忌杯底的细亮线、香水瓶内透射与倒影、钻石的高光切面与戒圈，以及水杯亮带都能辨认。固定参考的水杯亮带本身有颗粒，宽度单独以更高采样的局部图核对。下方为本轮选定的显式开关组合，详细参数见分支内的 `bench/caustics/R9.md`。","",
        "| 场景 | 上限 / 自适应阈值 | 采用的方法 |",
        "|---|---|---|",
        "| 威士忌 | 304 / 0.015 | 条件存活计权、接收区独立停采、包内排序、双坐标微表面法线采样与灯平面排除 |",
        "| 香水 | 752 / 0.010 | 条件存活计权、包内排序和已有的细界面偏移 |",
        "| 钻戒 | 1216 / 0.008 | 非镜面玻璃减少闲置随机维度、带权重归一化的滤镜重叠复用、原平面滤波 |",
        "| 水杯 | 704 / 0.006 | 延用 1440² 光子图、四点通量沉积及渐进核宽，增加相机样本 |",
        "", "## 水杯逐边复核",""]
    water=next((r for r in passed if r["scene"]=="water"),None)
    if water:
        half_a,half_b=width_sheet(water["setting"])
        start.append(f'水杯 672 档在种子 101 仍有一条边偏宽 1.008 px。{water["cap"]} 档对预设的 131,072 spp 局部参考，三张合计 54/54 条边合格，最差绝对宽度误差 {float(water["peak_px"]):.4f} px。')
        start.extend(["", "![三种子逐边偏差](widths.png)", "",
            f"参考也有抽样波动。只用 65,536 spp 的前半和后半单独重算，分别为 {half_a}/54 和 {half_b}/54。这是参考敏感性检查。正式判定仍用预先固定的两半线性合成图。",""])
    else:
        start.append("水杯没有取得三种子都合格的新档位，先前的 10.55× 保留为历史单帧。")
    start+=["[逐种子逐边的宽度、峰值和偏差](water-edges.csv)","","## 追踪成本","",
        "| 场景 | R8 → R9 追踪 ms | 变化 | R9 平均 spp | R8 → R9 ns/样本 |",
        "|---|---:|---:|---:|---:|"]
    for r in passed:
        a,b=float(r["trace_base"]),float(r["trace_ms"])
        start.append(f'| {label[r["scene"]]} | {a:.0f} → {b:.0f} | {(b/a-1)*100:+.1f}% | {float(r["mean_spp"]):.1f} | {float(r["baseline_ns"]):.2f} → {float(r["ns"]):.2f} |')
    start+=["","- 威士忌的主要收益来自减少实际追踪的光路。对未发生漫反射的连续玻璃链按存活概率计权，再让稳定接收区提早停止。R8 原配置平均 306.34 spp。单样本成本反而升高。相同 320 上限下，单改相机采样排序前后的追踪分别为 4054.82 与 4055.63 ms，输出哈希相同，没有计作提速。",
        "- 香水上轮首帧含 607 ms 编库，本轮 R8 原配置命中缓存。跨轮速度变化不能全部归因于算法。R9 的四个入选设置在复验时库加载均约 3 ms，降噪约 295–303 ms。水杯另有约 1337 ms 光子预处理。",
        "- 尝试了每盏矩形灯各取一个样本，在直采和 BSDF 撞灯处一致调整 MIS。威士忌 256 上限每样本 13.81 ns，杯底仍低 0.34 dB。不会默认启用。",
        "- 用相机滤镜的实际概率分布重用重叠区域的光路。威士忌 288 档杯底余量转正但全图比 Cycles 低 0.82 dB。香水 640 档瓶身高 0.98 dB，倒影低 0.69 dB。两项均淘汰。",
        "- 钻戒 1216 档带归一化的光路复用通过，有限样本下比值估计有偏。另一组不复用的 1536 档为 7.24×，只差约 7 ms。不能从这点差距认定此估计器有稳定速度优势。后续要降的是多层玻璃交点和着色成本，同时保留边缘余量。",
        "","## 非玻璃默认入口","",
        "![手机、音箱、教室、Monster 并排图](defaults.png)","",
        f"新旧构建清除焦散参数，均不设 `NB_RENDER_CORE`。每景每版本 {repeats} 个进程，每个进程连续三帧。首帧和后两帧分开统计，中位数以毫秒计。取各进程第三帧比较原图，表中为组间最大差异。教室和 Monster 用相同已有快照与本分支读入器，未引入其他分支的额外材质特性。","",
        "| 场景 | 分辨率 / spp | R8 → R9 首帧 | R8 → R9 热帧 | 热帧变化 | 差异像素 | 最大色阶差 |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for r in ctr:
        start.append(f'| {plain[r["scene"]]} | {r["w"]}×{r["h"]} / {r["spp"]} | {float(r["r8_cold"]):.1f} → {float(r["new_cold"]):.1f} | {float(r["r8_warm"]):.1f} → {float(r["new_warm"]):.1f} | {float(r["warm_pct"]):+.2f}% | {int(r["diff_pixels"]):,} | {int(float(r["peak"]))} |')
    start+=["","反序复测后手机两组新旧配对最低为 83.39 dB，教室最低为 100.16 dB。R9 手机同一构建两次出图也有 1820 个像素不同。音箱两组热帧分别慢 0.11% 和 0.20%，绝对差约 3–5 ms，两边帧时范围重叠。首帧含系统编译缓存的影响。短测不能证明所有场景零减速。所有新增实验都限制在显式开启的 studio 路径，并且默认关闭。没有按场景名判断是否走优化。","",
        "[逐进程原始时长和哈希](controls-frames.csv) · [配对差值](controls.csv) · [回归汇总](controls-summary.csv)","",
        "## 设备、排队与复核","",
        f'- 共核对 {len(all_configs)} 张有完整回执的玻璃场景图和 16 个默认回归进程的 48 帧计时。[本线 FIFO 回执](queue.csv)共 {len(tickets)} 次持锁，最长 {max(int(t["elapsed_sec_rounded"]) for t in tickets)} 秒。队列等待未计入渲染。全部为本机 Metal，单工作树仅一个排队进程。独占冲突弃样，未中断其他进程。',
        "- 13:17:11 PST，额外的手机 R8 显式内核对照触发 Metal Hang，退出 76，已登记停用。未重试或追查。未报告显式内核整组速度。该次排在四个默认对照和首轮三种子测试之后。",
        "- 初版的玻璃链开关与已有通用开关重名，误走通用入口的一帧不计成绩。R9d 使用独立的 `NB_CAUSTICS_VNDF_CHAIN`。脚本 52 项、渲染单元 20 项、白炉等物理 9 项通过。没有重跑完整物理矩阵。",
        "- 已从原始 PNG 重新计算 16 张入选帧和 4 张 Cycles 对照，校验参考、成图与二进制摘要，并从原始首帧时间重新计算倍数。代码、配置和报告随独立分支提交。固定测试集保留的四景未读取、未渲染。没有合入 dev。"]
    start[2:2] = ['> 研发档案，限分支内分析。Cycles 用的是冻结计时，本文的跨轮倍数仅供参考。正式 README 仅使用集成版在同一台 Mac mini、同一批次实测并通过验收的结果。', ""]
    (ROOT/"EXPERIMENT.md").write_text("\n".join(start)+"\n")
    (ROOT/"README.md").write_text('# 玻璃与焦散 R9 · 历史实验\n\n> 研发档案，限分支内分析。Cycles 用的是冻结计时，本文的跨轮倍数仅供参考。正式 README 仅使用集成版在同一台 Mac mini、同一批次实测并通过验收的结果。\n\n[实验记录、并排图与冻结计时](EXPERIMENT.md) · [手机 Metal Hang 停用说明](../r10/METAL-HANG.md)\n')
    from nine_verify import verify
    verify()
    print("finished",now,"paired",repeats,"receipts",len(all_configs))


if __name__=="__main__":
    make(int(sys.argv[1]))
