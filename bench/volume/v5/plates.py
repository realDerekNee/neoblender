"""Display the actual RGB codes with matched nearest-neighbour crops."""

from edition import current as output_folder
from pathlib import Path
import sys, csv
from references import names, root, base, key
from variants import film
from evidence import plate
from audit import crops
from sequence_report import studies

labels = dict(
    phone="手机光束",
    stage="舞台烟雾",
    perfume="香水",
    lantern="九棱玻璃灯",
    kite="菱形晶体",
    crescent="凹月玻璃",
    rose_feet="异形瓶",
)
regions = {
    "phone": [(838, 284, "镜头上沿"), (1084, 743, "底部反光")],
    "stage": [(101, 46, "光束入烟的亮峰"), (300, 862, "左侧烟与金属底座")],
    "perfume": [
        (553, 293, "左侧掠射与透明间隙"),
        (1108, 281, "右上瓶肩"),
        (1031, 472, "瓶身窄高光"),
        (969, 887, "底部反光"),
    ],
    "lantern": [(795, 752, "玻璃灯下缘"), (1140, 580, "右侧边缘")],
    "kite": [(264, 902, "底座左缘"), (765, 328, "晶体折面")],
    "crescent": [(598, 530, "原红色折面"), (1165, 902, "底部反射")],
    "rose_feet": [(951, 482, "液体右侧"), (1098, 852, "瓶脚反光")],
}


def row(n, cur, ref, region, desc=None):
    x, y, text = region
    if desc is not None:
        text = desc
    out = []
    for tag, p in [("prev", film / n / cur.name), ("now", cur), ("ref", ref)]:
        q = base / f"crop-{n}-{cur.stem}-{x}-{y}-{tag}.png"
        crops(p, (x, y, ""), 320, 178).save(q)
        note = {
            "prev": text,
            "now": f"帧 {int(cur.stem)+1}   ·   x {x}    y {y}",
            "ref": "Cycles 2048 spp  /  无降噪",
        }[tag]
        out.append((q, note, None))
    return out


def proof(out, n, version):
    ref = root / "hero" / n / "reference-2048.png"
    cur = base / version / n / "035.png"
    rows = [row(n, cur, ref, b) for b in regions[n]]
    plate(
        out / (n + "-200.png"),
        labels[n] + "   /   局部对照  200%",
        "1920 × 1080 原图 · 近邻放大，未调色   |   三栏输入一致",
        ["上一轮", "本轮", "Cycles 高采样"],
        rows,
        (640, 356),
    )
    plate(
        out / (n + "-full.png"),
        labels[n] + "   /   原始尺寸",
        (
            "左右两栏保留 1920 × 1080 原始像素。上一轮留出样例本轮已作为回归样例。"
            if n in studies
            else "左右两栏均保留 1920 × 1080 原始像素。第 36 帧，同一场景与相机。"
        ),
        ["NeoBlender", "Cycles 2048 spp"],
        [[(cur, "本轮", None), (ref, "无降噪 · 线性合成后 AgX", None)]],
    )


def locate(out, n, quality):
    q = [r for r in quality if r["scene"] == n and r["version"] == "R5"]
    q = sorted(q, key=lambda a: -abs(float(a["worst"])))[:3]
    picks = []
    for rec in q:
        f = int(rec["frame"])
        x = max(0, min(1600, int(rec["x"]) - 154))
        y = max(0, min(902, int(rec["y"]) - 83))
        p = base / output_folder / n / f"{f-1:03d}.png"
        text = f"最差 12 px  块   {rec['channel']}   {float(rec['worst']):+.2f}"
        picks.append(row(n, p, root / "hero" / key(n, f) / "reference-2048.png", (x, y, text)))
    plate(
        out / (n + "-worst.png"),
        labels[n] + "   /   抽测中偏差最大的区域",
        "每帧取 12 × 12 像素分块的 RGB 均值差，按最差通道绝对值排序，显示前三帧。200% 最近邻。",
        ["上一轮", "本轮", "Cycles 高采样"],
        picks,
        (640, 356),
    )


def p10(out):
    choices = [
        ("lantern", (795, 752, "九棱玻璃灯  ·  下缘反射")),
        ("kite", (264, 902, "菱形晶体  ·  底座反射")),
        ("perfume", (553, 293, "香水  ·  左肩")),
    ]
    plate(
        out / "boundary-only.png",
        "光源命中   /   只切换边界处理",
        "同一输入与采样预算，单独检查边界过程。200% 最近邻，其他采样改动未加入中栏。",
        ["旧局部缩放", "逐段重放", "Cycles 高采样"],
        [
            row(n, base / "fwd" / n / "035.png", root / "hero" / n / "reference-2048.png", r)
            for n, r in choices
        ],
        (640, 356),
    )


def highlights(out):
    shots = [
        ("stage", (118, 46, "舞台  /  亮烟")),
        ("perfume", (553, 293, "香水  /  透明间隙")),
        ("lantern", (795, 752, "九棱玻璃灯  /  下缘")),
        ("kite", (264, 902, "菱形晶体  /  底座")),
    ]
    plate(
        out / "highlights.png",
        "折射、掠射与亮烟    /    第五轮",
        "1920 × 1080 原始输出，200% 最近邻   ·   光位、材质和几何不变",
        ["上一轮", "当前成片配方", "Cycles 高采样"],
        [
            row(n, base / output_folder / n / "035.png", root / "hero" / n / "reference-2048.png", r)
            for n, r in shots
        ],
        (640, 356),
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for arg in sys.argv[2:]:
        if arg == "boundary":
            p10(out)
        elif arg == "highlights":
            highlights(out)
        elif arg == "worst":
            data = list(csv.DictReader((out / "quality.csv").open()))
            for n in names:
                locate(out, n, data)
        else:
            proof(out, arg, output_folder)
