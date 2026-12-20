"""Make declared 2x nearest-neighbour crops. Never rescale colour or edit individual pixels."""

from locations9 import *
from evidence import plate, load
from tempfile import TemporaryDirectory


def hero(n, i):
    return root / "hero" / key(n, i) / "reference-2048.png"


def old(n, i):
    folder = {"perfume": "pilot/take", "phone": "pilot-4096-96/study", "stage": "pilot-48-0/study"}[n]
    return base8 / folder / n / f"{i-1:03d}.png"


def new(n, i, tag):
    return base / tag / "study" / n / f"{i-1:03d}.png"


def render_crops(dst, title, caption, labels, groups, w, h):
    results = []
    with TemporaryDirectory(dir=base) as tmp:
        for j, (x, y, entries) in enumerate(groups):
            assert len(entries) == len(labels)
            row = []
            for k, (p, note) in enumerate(entries):
                dest = Path(tmp) / f"{j}-{k}.png"
                with Image.open(p) as im:
                    assert im.width >= x + w and im.height >= y + h
                    im.convert("RGB").crop((x, y, x + w, y + h)).resize(
                        (2 * w, 2 * h), Image.Resampling.NEAREST
                    ).save(dest)
                row.append((dest, note, None))
            results.append(row)
        plate(dst, title, caption, labels, results, (2 * w, 2 * h))


def glass_crops(out, nb, cy):
    n = "perfume"
    plan = [
        (
            i,
            base / "cy-96-100" / str(i) / "oidn.png",
            base / cy / str(i) / "mix.png",
            new(n, i, nb),
            hero(n, i),
        )
        for i in sites
    ]
    rows = []
    for i, *paths in plan:
        entries = []
        for p in paths:
            a, _ = match(i, "glints", p)
            entries.append((p, f"第 {i} 帧    {a['count']} 峰    命中 {a['hit']} / {a['ref']}"))
        rows.append((905, 389 if i == 6 else 470, entries))
    labels = [
        "Cycles 原生降噪 · 上限 96",
        "Cycles 降噪 ＋ 局部补采",
        "NeoBlender · 第九轮",
        "Cycles · 2048 参考",
    ]
    render_crops(
        out / "sparkle-200.png",
        "香水  /  玻璃边的细闪",
        "200% 逐像素放大    ·    数字取固定竖边窄窗    ·    2048 参考半径 1 像素内一对一匹配",
        labels,
        rows,
        194,
        155,
    )
    rows = []
    for i, x, y, where in [(6, 720, 690, "瓶身"), (31, 1170, 426, "右侧反光"), (36, 640, 325, "左肩")]:
        rows.append(
            (
                x,
                y,
                [
                    (p, f"第 {i} 帧    {where}")
                    for p in [old(n, i), base / cy / str(i) / "mix.png", new(n, i, nb), hero(n, i)]
                ],
            )
        )
    render_crops(
        out / "glass-200.png",
        "香水  /  瓶身与折面",
        "200% 逐像素放大    ·    保留各自原有的纹理和噪声",
        ["NeoBlender · 第八轮", *labels[1:]],
        rows,
        244,
        135,
    )


def products(out, phone, stage, phone_cap=1024, stage_cap=64):
    rows = []
    for n, i, x, y, name in [
        ("phone", 16, 1075, 350, "金属侧键"),
        ("phone", 31, 858, 178, "镜头上缘"),
        ("stage", 60, 296, 58, "逆光亮烟"),
        ("stage", 36, 1162, 96, "音箱和烟束"),
    ]:
        stock = base / "ladder" / f'{n}-{i:02d}-{phone_cap if n=="phone" else stage_cap:04d}-100.png'
        tag = phone if n == "phone" else stage
        entries = [(p, f"第 {i} 帧    {name}") for p in [stock, old(n, i), new(n, i, tag), hero(n, i)]]
        rows.append((x, y, entries))
    render_crops(
        out / "products-200.png",
        "手机与舞台  /  反光边缘和亮烟",
        "200% 逐像素放大    ·    同一机位    ·    只裁取 1080p 原始帧",
        ["Cycles 自适应 ＋ 降噪", "NeoBlender · 第八轮", "NeoBlender · 第九轮", "Cycles · 2048 参考"],
        rows,
        212,
        148,
    )


def crescent(out, tag_new="new64"):
    # Uniformly spaced seeds, specified before checking results. No ranking by error.
    rows = []
    for j in (16, 24, 32, 39):
        seed = 1237 + 3343 * j
        paths = [base / tag / "windows" / f"crescent-792-{seed}.png" for tag in ("control", tag_new)]
        entries = [(p, f"种子 {seed}") for p in paths]
        with Image.open(hero("crescent", 36)) as im:
            g = base / "crescent-reference.png"
            im.crop((734, 674, 862, 802)).save(g)
        entries.append((g, "第 36 帧"))
        rows.append((0, 0, entries))
    render_crops(
        out / "crescent-200.png",
        "凹月  /  不同种子",
        "200%    ·    每组 512 样本    ·    参考图固定    ·    在中央 12 × 12 像素内计量",
        ["第八轮", "第九轮", "Cycles · 2048 参考"],
        rows,
        128,
        128,
    )


def run(out, nb, cy, phone, stage, phone_cap=1024, stage_cap=64):
    out.mkdir(exist_ok=True, parents=True)
    glass_crops(out, nb, cy)
    crescent(out)
    products(out, phone, stage, int(phone_cap), int(stage_cap))


if __name__ == "__main__":
    run(Path(sys.argv[1]), *sys.argv[2:])
