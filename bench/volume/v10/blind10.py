"""One unlabeled 2x plate. Draw a fresh independent permutation per row. Persist it only with the key."""

import secrets, json
from metric10 import *

films = ["phone", "perfume", "stage"]
labels = ["手机", "香水", "舞台"]


def windows(n, row):
    # Expand around this release's worst 208x144 area, without subpixel shifts.
    left = int(row["worst_x"])
    top = int(row["worst_y"])
    core = (min(1536, max(0, left - 88)), min(824, max(0, top - 56)), 384, 256)
    other = {"phone": (800, 170), "perfume": (714, 624), "stage": (790, 308)}[n]
    # Avoid duplicating the main field in the second panel.
    if abs(core[0] + 64 - other[0]) < 220 and abs(core[1] - other[1]) < 212:
        other = {"phone": (938, 468), "perfume": (1056, 282), "stage": (48, 592)}[n]
    return [core, (*other, 256, 256)]


def make(rows, dest):
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    plate = dest / "blind-200.png"
    answer = dest / "ANSWER.md"
    ticket = dest / "proof" / "blind.json"
    ticket.parent.mkdir(exist_ok=True)
    # Nothing in output file names, per-row widths or ancillary chunks depends on the side.
    assert not any(p.exists() for p in (plate, answer, ticket))
    pairs = []
    draw = []
    for n in films:
        shots = [r for r in rows if r["scene"] == n]
        assert len(shots) == 13 and len(set(key(r) for r in shots)) == 13
        row = min(shots, key=lambda r: (float(r["margin_detail"]), int(r["frame"])))
        _, i = key(row)
        ref = cycles[n, i]
        arr = [load(row["path"], row["sha256"]), load(ref["path"], ref["sha256"])]
        crops = windows(n, row)
        order = secrets.randbits(1)
        pairs.append(
            dict(scene=n, frame=i, windows=crops, first=order, hashes=[row["sha256"], ref["sha256"]])
        )
        draw.append(arr)
    canvas = np.full((3 * 512 + 2 * 20, 2 * (1280 + 8) + 32, 3), 24, dtype="u1")

    def parts():
        for j, pair in enumerate(pairs):
            for side in [0, 1]:
                y = j * 532
                x = side * (1288 + 32)
                src = draw[j][side ^ pair["first"]]
                for box in pair["windows"]:
                    tile = at(src, *box)
                    yield (x, y), tile
                    x += 2 * tile.shape[1] + 8

    for (x, y), tile in parts():
        h, w = tile.shape[:2]
        canvas[y : y + 2 * h, x : x + 2 * w] = tile.repeat(2, 0).repeat(2, 1)
    Image.fromarray(canvas).save(plate)
    with Image.open(plate) as pic:
        assert not pic.info and pic.mode == "RGB"
        pixels = np.asarray(pic)
    for (x, y), tile in parts():
        h, w = tile.shape[:2]
        crop = pixels[y : y + 2 * h, x : x + 2 * w]
        assert all(np.array_equal(crop[dy::2, dx::2], tile) for dx in (0, 1) for dy in (0, 1))
    text = [
        "# 第十轮盲看答案",
        "",
        "请先在 100% 显示比例看完匿名图，记录每行的选择和信心。左右两侧各有两个局部，中间最宽的空隙分隔左右。图像已经按原始像素放大两倍，无需再次放大。",
        "",
        "每一行各自独立抽签。行内的两个区域共用同一种排列。只比较输出，未对任何一侧单独调色、锐化或重采样。",
        "",
        "<details><summary>完成盲看后展开身份</summary>",
        "",
        "| 行 | 场景 | 帧 | 左 | 右 | 两个原生区域的左上角 |",
        "|---|---|---:|---|---|---|",
    ]
    engines = ["NeoBlender", "Cycles 通过档"]
    for j, p in enumerate(pairs):
        a = p["first"]
        boxes = " 和 ".join(f"({x}, {y})" for x, y, w, h in p["windows"])
        text.append(f"| {j+1} | {labels[j]} | {p['frame']} | {engines[a]} | {engines[1-a]} | {boxes} |")
    text += [
        "",
        "</details>",
        "",
        "每支片取对两份独立参考的细节分最小余量最低的一帧。宽窗为本轮误差最大窗口及周边，窄窗补充另一处产品细节。均为 1080p 开发帧，读者判断未计入数字验收。",
        "",
        "对应匿名图 SHA-256 为 `" + sha(plate) + "`。",
    ]
    answer.write_text("\n".join(text) + "\n")
    ticket.write_text(
        json.dumps(dict(columns=engines, layout=pairs, plate=sha(plate)), ensure_ascii=False, indent=2) + "\n"
    )
    print("blind pixel check OK", pixels.shape, sha(plate))


if __name__ == "__main__":
    make(read(Path(sys.argv[1])), Path(sys.argv[2]))
