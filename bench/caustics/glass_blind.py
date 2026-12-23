"""Unlabelled native crops, with a separate answer key. No scaling or postprocess."""

import random

from glass_report import (
    base,
    candidate,
    configs,
    folder,
    get,
    label,
    muted,
    openpng,
    out,
    read,
    regions,
    sheet,
    size,
    text,
)


def generate(hd, revised=False):
    r = random.Random(23019 + int(hd))
    order = [0, 0, 1, 1]
    r.shuffle(order)
    dims = (672, 382) if hd else (438, 276)
    width, height = dims
    board, dr = sheet(width * 2 + 84, 176 + 4 * (height + 57))
    text(dr, (28, 19), ("1080p" if hd else "原尺寸") + "     /     A 与 B", 27, bold=True)
    text(dr, (28, 68), "每行各有一张 Cycles 8192 和一张候选图。原像素裁剪，顺序按行打乱。", 18, muted)
    for j, col in enumerate("AB"):
        text(dr, (28 + j * (width + 26), 105), col, 22, bold=True)
    key = []
    for i, n in enumerate(configs):
        w = 1920 if hd else size(n)[0]
        path = base / str(w) / n
        ref = folder(n, w) / "ref.png"
        if not ref.exists():
            ref = folder(n, w) / "full.png"
        roi = regions(n, w)[int(n == "water")]
        x = min(w - width, max(0, (roi[0] + roi[2] - width) // 2))
        y = min(w * 9 // 16 - height, max(0, (roi[1] + roi[3] - height) // 2))
        v = 146 + i * (height + 57)
        text(dr, (28, v), label[n], 17, muted)
        cand = candidate(n, w)
        if revised and n == "ring":
            cand = f"studio.t-p5-3072-6-42-{1 if hd else 2}"
        trial = out / get(read(path), cand)["png"]
        for j, image in enumerate((ref, trial)):
            board.paste(
                openpng(image).crop((x, y, x + width, y + height)),
                (28 + (order[i] ^ j) * (width + 26), v + 35),
            )
        key.append(f"| {label[n]} | {'AB'[order[i]]} | {'BA'[order[i]]} | {cand} |")
    name = "blind-hd" if hd else "blind-native"
    board.save(base / (("revised-" if revised else "") + name + ".png"))
    return key


if __name__ == "__main__":
    page = ["# 原像素 A/B 对照答案"]
    for hd, heading in ((False, "原尺寸"), (True, "1080p")):
        page.extend(
            [
                "",
                "## " + heading,
                "",
                "| 场景 | Cycles | 候选 | 候选版本 |",
                "|---|---|---|---|",
                *generate(hd),
            ]
        )
    if (base / "revised.csv").is_file():
        for hd, heading in ((False, "原尺寸"), (True, "1080p")):
            page.extend(
                [
                    "",
                    "## " + heading + " · 钻戒另测 0.006",
                    "",
                    "| 场景 | Cycles | 候选 | 候选版本 |",
                    "|---|---|---|---|",
                    *generate(hd, True),
                ]
            )
    (base / "blind-key.md").write_text("\n".join(page) + "\n")
