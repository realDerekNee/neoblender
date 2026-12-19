"""No grades. Full-film RGB measurements accompany reduced diagnostic panels."""

from evidence import root, metrics, score, pixels, plate, table, load, np
from pathlib import Path
import sys

dest = Path(sys.argv[1])
dest.mkdir(exist_ok=True, parents=True)


def curves():
    folder = root / "steps/stage"
    items = [("8", "8 步"), ("16", "16 步"), ("24", "24 步"), ("warm", "40 步"), ("64", "64 步")]
    costs = {r["name"]: r["total"] for r in load(folder / "cost.jsonl")}
    ref = root / "hero/stage/reference-2048.png"
    allrows = []
    for k, label in items:
        p = folder / (k + ".png")
        allrows.append(
            dict(
                steps=40 if k == "warm" else int(k),
                spp=64,
                ms=costs[k],
                to_64steps_db=score(p, folder / "64.png")["psnr"] if k != "64" else "",
                **score(p, ref),
            )
        )
    table(dest / "steps.csv", allrows)

    def panel(i, box):
        k, label = items[i]
        return (
            folder / (k + ".png"),
            f"{label}    /    {costs[k]:.0f} ms    /    {allrows[i]['psnr']:.2f} dB",
            box,
        )

    rows = []
    for xy in [(1253, 122), (278, 592)]:
        rows.append([panel(i, xy) for i in (0, 2, 4)] + [(ref, "2048 spp   ·   无降噪", xy)])
    plate(
        dest / "integration.png",
        "01    /    烟雾积分步数",
        "舞台第 36 帧     ·     1920 × 1080 原始像素裁切     ·     毫秒与 PSNR 均取整帧     ·     仅改变步数上限",
        ["NeoBlender   /   64 spp", "成片积分设置   /   64 spp", "NeoBlender   /   64 spp", "Cycles"],
        rows,
        (604, 385),
    )


def media():
    folder = root / "nested/perfume"
    costs = {r["name"]: r["total"] for r in load(folder / "cost.jsonl")}
    names = ["no_air", "no_liquid", "no_indirect", "no_guide", "warm"]
    file = lambda k: folder / (k + ".png")
    view = [
        [
            (file("no_air"), "只关闭瓶外薄雾", None),
            (file("no_liquid"), "去掉瓶内介质并取消外雾挖空", None),
            (file("warm"), "瓶外雾、玻璃与液体共存", None),
        ]
    ]
    plate(
        dest / "nesting.png",
        "02    /    外雾和液体各自贡献了什么",
        "同一盏瓶外面光     ·     同一玻璃、吸管、内壁与相机     ·     1920 × 1080 渲染后等比缩小     ·     NeoBlender 128 spp",
        ["关闭外雾", "只留外雾", "嵌套介质"],
        view,
        (960, 540),
    )
    ref = root / "hero/perfume/reference-2048.png"
    if not ref.is_file():
        return
    roi = np.s_[410:844, 736:1208]
    rows = []
    for k in names:
        a, b = pixels(file(k))[roi], pixels(ref)[roi]
        rows.append(
            dict(
                variant=k,
                ms=costs[k],
                bottle_db=metrics(a, b)["psnr"],
                bottle_rgb_bias=" / ".join(f"{v:.3f}" for v in ((a - b) * 255).mean(axis=(0, 1))),
                **score(file(k), ref),
            )
        )
    table(dest / "nesting.csv", rows)
    plates = []
    for box in [(686, 334), (724, 680)]:
        items = []
        for i in (2, 3, 4):
            k = names[i]
            items.append(
                (file(k), f"128 spp    /    {costs[k]:.0f} ms    /    {rows[i]['psnr']:.2f} dB", box)
            )
        plates.append(items + [(ref, "2048 spp    ·    无降噪", box)])
    plate(
        dest / "indirect.png",
        "03    /    玻璃折射与间接散射",
        "香水第 36 帧     ·     原始像素裁切     ·     毫秒与 PSNR 均取 1920 × 1080 整帧",
        ["直接散射", "两次反弹", "两次反弹与方向引导", "Cycles"],
        plates,
        (640, 374),
    )


if __name__ == "__main__":
    if "smoke" in sys.argv:
        curves()
    if "glass" in sys.argv:
        media()
