"""Re-evaluate the frozen R10 regions and track same-seed variation across two orders."""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

D = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
TRIALS = {"phone": ("rawPhone", "activePhone", "repeatPhoneC"),
          "stage": ("rawStage", "activeStageB", "repeatStage"),
          "perfume": ("rawPerfume", "activePerfume", "repeatPerfume")}
W, H = 208, 144


def image(tag, name):
    with Image.open(D / "images" / tag / (name + ".png")) as im:
        assert im.size == (1920, 1080)
        return np.asarray(im.convert("RGB"), dtype=np.int16)


def rmse(diff):
    return float(np.sqrt(np.mean(np.square(diff, dtype=np.float64))))


def tiles(diff):
    s = np.square(diff, dtype=np.int32).sum(2)
    s = np.pad(s, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    x, y = np.meshgrid(np.unique(np.r_[0:1920-W:32, 1920-W]), np.unique(np.r_[0:1080-H:32, 1080-H]))
    u = s[y+H, x+W] + s[y, x] - s[y+H, x] - s[y, x+W]
    i = np.unravel_index(u.argmax(), u.shape)
    return u, int(x[i]), int(y[i]), float(np.sqrt(u[i] / (W * H * 3)))


def quantify():
    with (D / "proof/windows.csv").open() as f:
        windows = {r["scene"]: r for r in csv.DictReader(f)}
    detail, variation = [], []
    for n, names in TRIALS.items():
        win = windows[n]
        x, y = int(win["frozen_x"]), int(win["frozen_y"])
        for tag in names:
            t = image(tag, "ref0")
            a = image(tag, "base")
            base = tiles(a - t)[0]
            for label in ("base", "edge", "shaft"):
                b = image(tag, label)
                diff = b - t
                u, xx, yy, worst = tiles(diff)
                change = np.abs(b - a).max(2)
                item = dict(scene=n, frame=win["frame"], trial=tag, build=label,
                            frozen_x=x, frozen_y=y, frozen_rmse=rmse(diff[y:y+H, x:x+W]),
                            worst_x=xx, worst_y=yy, worst_rmse=worst,
                            total_tiles=u.size, improved_tiles=int((u < base).sum()),
                            worse_tiles=int((u > base).sum()), max_change=int(change.max()),
                            changed_gt1=int((change > 1).sum()), changed_gt3=int((change > 3).sum()),
                            body_rmse=rmse(diff[690:814, 720:964]) if n == "perfume" else "",
                            stage_left_rmse=rmse(diff[640:712, 64:80]) if n == "stage" else "")
                detail.append(item)
        a, b = names[1:]
        assert np.array_equal(image(a, "ref0"), image(b, "ref0"))
        for label in ("base", "edge", "shaft"):
            first, second = image(a, label), image(b, label)
            delta = np.abs(first - second).max(2)
            same = dict(scene=n, build=label, repeated_pixels_differ=int((delta > 0).sum()),
                        repeated_gt1=int((delta > 1).sum()), max_change=int(delta.max()),
                        within_rmse=rmse(first - second))
            for order, tag in enumerate((a, b)):
                d = image(tag, label) - image(tag, "base")
                same[f"to_base_rmse_{order+1}"] = rmse(d)
            variation.append(same)
    return detail, variation


if __name__ == "__main__":
    for name, data in zip(["detail", "variation"], quantify()):
        with (D / (name + ".csv")).open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
