"""Draw the two matched BLAS command prefixes from the verified CSV. Standard library only."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from html import escape
import math
from pathlib import Path
import re

W, H = 1536, 1120
LEFT, RIGHT = 288, 838
INK, TEXT, SUBTLE = "#122940", "#334a60", "#51667a"
BLUE, GREEN, RED = "#2255ab", "#007663", "#be3428"
GRID, PALE = "#d9e2e9", "#f3f6f9"
SCENES = (("monster", "mask", "Monster", "面罩 · 第 2 片", "BRVRDRS"),
          ("junk-shop", "pipes", "Junk Shop", "近景管道 · 第 1 片", "BRVRDR"))
OPS = {"B": "全部新建", "R": "全部复用", "V": "只换顶点缓冲",
       "D": "只换加速结构", "S": "只换临时缓冲"}
NAMES = {"Chrome", "WindowServer", "Finder", "Swift", "FFmpeg", "桌面", "其他", "其他渲染工具"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        table = list(csv.DictReader(stream))
    result = []
    for scene, label, title, subtitle, modes in SCENES:
        tickets = []
        for suffix in ("a", "quiet"):
            rows = [r for r in table if r["ticket"] == label + "-" + suffix]
            check(len(rows) == (len(modes) if suffix == "a" else 34), "incomplete probe")
            check([int(r["index"]) for r in rows] == list(range(len(rows))), "missing command")
            check("".join(r["mode"] for r in rows[:len(modes)]) == modes, "different allocation order")
            for r in rows:
                check(r["scene"] == scene and r["label"] == label and r["triangles"] == "8192"
                      and r["included"] == "True" and r["status"] == "4" and not r["reason"]
                      and r["clock_anchor"] == "已交叉核对", "unverified source, command or clock")
                ms = Decimal(r["duration_ms"])
                stop = suffix == "a" and r is rows[-1]
                check(0 < ms and (ms >= 100) == stop and r["limited"] == str(stop)
                      and r["state"] == ("触限停止" if suffix == "a" else "完成"), "guard mismatch")
                check(abs((int(r["gpu_end_ns"])-int(r["gpu_start_ns"])) - 10**6*ms) <= 2, "changed clock")
                check(0 <= int(r["utilization_pct"]) <= 100, "invalid utilization")
                submissions = []
                for event in filter(None, r["external_submissions_ms"].split(" | ")):
                    name, offset = event.split(" +")
                    check(name in NAMES and 0 <= Decimal(offset) <= ms, "invalid client event")
                    submissions.append(name)
                check(r["external_overlap"] == ("有" if submissions else "未观测到"), "missing event")
                r.update(ms=ms, groups=list(dict.fromkeys(submissions)))
            tickets.append(rows[:len(modes)])
        for key in ("vertices_sha256", "export_sha256", "executable_sha256"):
            values = {r[key] for ticket in tickets for r in ticket}
            check(len(values) == 1 and re.fullmatch("[0-9a-f]{64}", values.pop()), "source identity changed")
        pairs = list(zip(*tickets))
        check(all(Decimal(".33") < r["ms"] < 140 for pair in pairs for r in pair), "outside plotting range")
        check(pairs[-1][1]["ms"] < 2, "update headline")
        result.append((title, subtitle, pairs))
    return result


def xpos(ms):
    return LEFT + (RIGHT-LEFT)*math.log(float(ms)/.33)/math.log(140/.33)


def fmt(ms):
    return str(ms.quantize(Decimal(".001"), rounding=ROUND_HALF_UP))


def plot(scenes):
    title = "首票触限的两条构建命令，错峰后均低于 2 ms"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           'role="img" aria-labelledby="title desc">', f'<title id="title">{title}</title>',
           '<desc id="desc">Monster 面罩和 Junk Shop 近景管道的逐命令 GPU 构建时长。'
           '蓝色圆点代表首票，绿色菱形代表低负载入场对照，虚线为 100 毫秒限时。外部提交仅为时间记录。</desc>',
           '<style>text{font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",'
           '"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}'
           '.num{font-family:"SFMono-Regular",Menlo,Consolas,monospace}</style>']
    add = out.append

    def rect(x, y, width, height, color, radius=0):
        add(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="{radius}" fill="{color}"/>')

    def text(x, y, value, size=17, color=INK, weight=400, align="start", mono=False):
        add(f'<text x="{x:.2f}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{align}" class="{"num" if mono else "label"}">{escape(str(value))}</text>')

    def line(x1, y1, x2, y2, color=GRID, width=1, dash="none"):
        add(f'<line x1="{x1:.2f}" y1="{y1}" x2="{x2:.2f}" y2="{y2}" stroke="{color}" '
            f'stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def point(x, y, first, size=5):
        if first:
            add(f'<circle cx="{x:.2f}" cy="{y}" r="{size}" fill="{BLUE}" stroke="white" stroke-width="1"/>')
        else:
            add(f'<path d="M{x:.2f} {y-size-1}l{size+1} {size+1} -{size+1} {size+1} -{size+1} -{size+1}Z" '
                f'fill="{GREEN}" stroke="white" stroke-width="1"/>')

    rect(0, 0, W, H, "#ffffff")
    rect(0, 0, W, 6, INK)
    text(46, 45, "NeoBlender    /    Metal BLAS 构建诊断", 18, BLUE, 650)
    text(W-46, 45, "Apple M5 Max     ·     每片 8,192 个三角形     ·     4 张独立票", 17, SUBTLE, 500, "end")
    text(44, 98, title, 37, INK, 650)
    text(46, 137, "两次使用相同的顶点切片与程序，按执行顺序配对。首票触限即停，只画两票都执行的命令。", 18, TEXT)
    point(1041, 90, True, 7)
    text(1058, 96, "首票", 18, BLUE, 650)
    point(1130, 90, False, 7)
    text(1146, 96, "错峰低负载入场", 18, GREEN, 650)
    line(1317, 89, 1350, 89, RED, 2.6, "6 4")
    text(1361, 96, "100 ms 限时", 18, RED, 650)
    text(1033, 137, "横轴为对数刻度，右侧列出实测毫秒数。", 17, SUBTLE)

    def panel(y, name, subtitle, pairs):
        top, step = y+87, 44
        bottom = top+len(pairs)*step
        line(46, y, W-46, y, "#9fb1c4", 1.3)
        text(46, y+36, name, 26, INK, 700)
        text(225, y+35, f"{subtitle}   /   前 {len(pairs)} 条", 18, TEXT, 500)
        counts = [sum(bool(r[k]["groups"]) for r in pairs) for k in range(2)]
        text(W-46, y+35, f"观测到同窗提交的命令     首票 {counts[0]} / {len(pairs)}     错峰 {counts[1]} / {len(pairs)}",
             16, SUBTLE, 500, "end")
        rect(42, y+49, W-84, 38, PALE, 4)
        text(66, y+74, "序号", 15, SUBTLE, 500, "middle")
        text(108, y+74, "资源操作", 15, SUBTLE, 500)
        text(958, y+74, "首票 ms", 16, BLUE, 600, "end")
        text(1071, y+74, "错峰 ms", 16, GREEN, 600, "end")
        text(1171, y+74, "负载（首票 / 错峰）", 15, SUBTLE, 500, "middle")
        text(1252, y+74, "同窗提交的外部客户端", 15, SUBTLE, 500)
        rect(42, bottom-step, W-84, step, "#fff4ee")
        for tick in (.5, 1, 2, 5, 10, 20, 50, 100):
            x = xpos(tick)
            text(x, y+74, tick, 15, RED if tick == 100 else SUBTLE, 600 if tick == 100 else 400, "middle", True)
            line(x, top, x, bottom, RED if tick == 100 else GRID, 1.7 if tick == 100 else 1,
                 "6 4" if tick == 100 else "none")
        for i, (a, b) in enumerate(pairs):
            cy = top+step*i+step//2
            mode = a["mode"]
            ax, bx = xpos(a["ms"]), xpos(b["ms"])
            add("<g><title>" + escape(f'{name} #{i+1}，{OPS[mode]}。' + " ".join(
                f'{label} {r["ms"]} ms，外部提交（相对开始时刻，ms）{r["external_submissions_ms"] or "未观测到"}。'
                for label, r in (("首票", a), ("错峰", b)))) + "</title>")
            line(46, cy+step//2, W-46, cy+step//2, "#e5ebf0")
            text(66, cy+6, f"{i+1:02}", 16, SUBTLE, 500, "middle", True)
            rect(107, cy-12, 25, 24, "#e5edf4", 4)
            text(119.5, cy+6, mode, 16, TEXT, 600, "middle", True)
            text(145, cy+6, OPS[mode], 17, INK, 500)
            line(ax, cy-6, bx, cy+6, "#a4b4c4", 2.5)
            point(ax, cy-6, True, 6)
            point(bx, cy+6, False, 6)
            if a["ms"] >= 100:
                add(f'<circle cx="{ax:.2f}" cy="{cy-6}" r="9" fill="none" stroke="{RED}" stroke-width="1.7"/>')
            text(958, cy+6, fmt(a["ms"]), 18, RED if a["ms"] >= 100 else BLUE, 650, "end", True)
            text(1071, cy+6, fmt(b["ms"]), 18, GREEN, 600, "end", True)
            text(1157, cy+6, a["utilization_pct"]+"%", 16, BLUE, 500, "end", True)
            text(1171, cy+6, "/", 16, "#899bad", 400, "middle")
            text(1185, cy+6, b["utilization_pct"]+"%", 16, GREEN, 500, "start", True)
            marked = [(j,r) for j,r in enumerate((a,b)) if r["groups"]]
            if not marked:
                text(1252, cy+6, "—", 17, "#8293a2")
            for idx, (j, r) in enumerate(marked):
                baseline = cy + (idx*19-9 if len(marked) == 2 else 0)
                point(1256, baseline, j == 0)
                text(1270, baseline+5, "、".join(r["groups"]), 14, TEXT, 500)
            add("</g>")
    panel(165, *scenes[0])
    panel(586, *scenes[1])
    rect(42, 965, W-84, 125, PALE, 8)
    text(64, 999, "读图说明", 17, INK, 650)
    text(181, 999, "设备负载取距命令中点最近的全设备采样。错峰表示入场时负载较低，期间可能变化。", 16, TEXT)
    text(181, 1031, "同窗提交按左侧符号区分两票，按客户端类别合并。横线表示未观测到，采样可能漏掉短事件。", 16, TEXT)
    text(181, 1063, "提交时间落在命令窗口内，无法据此判定抢占或耗时原因。此图只核对构建命令，不推算渲染速度。", 16, TEXT)
    text(W-67, 1063, "来源  commands.csv", 15, SUBTLE, 500, "end")
    add("</svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="BLAS evidence directory")
    folder = parser.parse_args().directory.resolve(strict=True)
    svg = plot(read(folder / "commands.csv"))
    target = folder / "compare.svg"
    check(not target.is_symlink() and (not target.exists() or target.stat().st_nlink == 1), "unsafe output")
    target.write_text(svg, encoding="utf-8")
