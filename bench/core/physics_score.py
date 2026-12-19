"""Check raw and denoised linear radiance against the physics audit's point lights."""

import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import brentq
from score import csvout

root = Path(sys.argv[1]).resolve()
dest = root / "physics-p7"
rev = sys.argv[2]
sources = dest / rev
archive = root.parent / "physics-audit/r1/evidence.zip"
labels = ["scaleRaw", "noDimRaw", "scaleBeauty", "noDimBeauty"]


def pixels(data, shape):
    a = np.frombuffer(data, dtype="<f4").reshape(shape).astype(float)
    assert np.isfinite(a).all() and (a >= 0).all()
    return a


def check_fixes(gpu):
    rows = []
    for backend in ["cpu", "metal"] if gpu else ["cpu"]:
        path = sources / backend
        for key, case in json.loads((path / "inputs.json").read_text())["cases"].items():
            img = pixels((path / (key + ".f32")).read_bytes(), (case["h"], case["w"], 3))
            if key.startswith(("meters", "millimeters")):
                v = img.mean(axis=(0, 2))
                lo, hi = np.interp([0.1, 0.9], v, np.arange(len(v)))
                value = hi - lo
                r = 128 * 100 / 36 * 0.05 * abs(0.5 - 1 / int(key[-1]))
                u = brentq(lambda x: (math.asin(x) + x * math.sqrt(1 - x*x)) / math.pi - 0.4, 0, 1)
                ideal, tol, unit = 2*r*u, 0.75 if r else 1.5, "px"
            elif key == "clearChannel":
                value = np.max(abs(img.mean(axis=(0, 1)) - [1, 0, 0]))
                ideal, tol, unit = 0, 0.005, "max abs"
            else:
                assert key == "matched"
                value = img.mean()
                ideal, tol, unit = 1, 0.01, "linear"
            rows.append({
                "device": backend, "case": key, "value": round(value, 6), "expected": round(ideal, 6),
                "tolerance": tol, "unit": unit, "passed": abs(value-ideal) <= tol
            })
    csvout(dest / "fixes.csv", rows)
    assert all(r["passed"] for r in rows), rows


def irradiance(c):
    h, w = c["h"], c["w"]
    y, x = np.mgrid[:h, :w]
    cam = c["camera"]
    step = cam["position"][2] * cam["sensor_width_mm"] / cam["lens_mm"] / w
    x, y = (x + 0.5 - w/2) * step, (h/2 - y - 0.5) * step
    rgb = np.zeros((h, w, 3))
    rho = np.array(c["objects"]["p"]["material"]["base_color"])
    for light in c["lights"]:
        a, b, z = light["kind"]["position"]
        r2 = (x-a)**2 + (y-b)**2 + z*z
        rgb += rho * z * light["energy"] * np.array(light["color"]) / (4*math.pi**2*r2[..., None]**1.5)
    return rgb


def sweep(full):
    rows = []
    with zipfile.ZipFile(archive) as z:
        for label in labels:
            base = ".audit/" + label + "/renderer-core/"
            inputs = json.loads(z.read(base + "inputs.json"))["cases"]
            if full:
                folder = sources / label
                assert json.loads((folder / "inputs.json").read_text())["cases"] == inputs
            for key, c in inputs.items():
                truth = irradiance(c)
                for variant in ["audit", rev] if full else ["audit"]:
                    if variant == "audit":
                        data = z.read(base + key + ".f32")
                    else:
                        data = (folder / (key + ".f32")).read_bytes()
                    linear = pixels(data, truth.shape)
                    err = 100 * (linear.mean(axis=(0, 1)) / truth.mean(axis=(0, 1)) - 1)
                    worst = max(abs(err))
                    rows.append({
                        "source": variant, "type": "raw" if label.endswith("Raw") else "beauty",
                        "rho": c["objects"]["p"]["material"]["base_color"][0],
                        "dim": 4 if label.startswith("scale") else 0,
                        "seed": c["seed"], "r_pct": round(err[0],6), "g_pct": round(err[1],6),
                        "b_pct": round(err[2],6), "worst_pct": round(worst,6), "pass_1.5pct": worst <= 1.5,
                    })
    csvout(dest / "linearity.csv", rows)
    if full:
        differences = []
        for label, control in zip(labels[::2], labels[1::2]):
            for p in sorted((sources / label).glob("*.f32")):
                left = np.fromfile(p, "<f4").reshape(-1, 3).astype(float)
                right = np.fromfile(sources / control / p.name, "<f4").reshape(-1, 3).astype(float)
                delta = abs(left - right)
                differences.append({
                    "case": p.stem, "mode": label, "changed": int(np.count_nonzero(delta.max(1))),
                    "max_abs": float(delta.max()), "worst_channel_mean_pct": float(100 * np.max(
                        abs(left.mean(0) - right.mean(0)) / right.mean(0)))
                })
        assert len(differences) == 18
        csvout(dest / "switch.csv", differences)
        assert all(v["worst_channel_mean_pct"] < 0.01 for v in differences), differences
    return rows


def render(rows):
    im = Image.new("RGB", (1460, 910), "#101923")
    painter = ImageDraw.Draw(im)
    fg, soft, alert, aqua = "#eff6ff", "#b0c2d1", "#ffc078", "#61e6ca"
    def text(x, y, message, size=24, color=fg, bold=False, anchor="lm"):
        font = ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc", size, index=int(bold))
        painter.text((x,y), message, fill=color, font=font, anchor=anchor)
    text(46, 62, "暗部停采复查", 43, bold=True)
    text(1410, 63, "32 盏点光源   /   192 × 192   /   160 spp 上限", 24, aqua, anchor="rm")
    text(46, 126, "固定反照率与光功率的乘积。每栏显示三个种子中，线性 RGB 各通道均值误差绝对值的最大值。", 24, soft)
    text(46, 190, "反照率", 22, soft)
    text(180, 190, "设置", 22, soft)
    text(470, 190, "原始光照", 27, bold=True)
    text(963, 190, "降噪结果", 27, bold=True)
    for j, r in enumerate((0.69, 0.71, 0.8)):
        y = 246 + 181*j
        painter.rounded_rectangle((30,y-30,1425,y+137), 12, fill="#192938")
        text(48, y+51, f"{r:.2f}", 31, bold=True)
        for k,(name,source,dim) in enumerate([("审查版  DIM=4","audit",4),("审查版  DIM=0","audit",0),("修复版  DIM=4",rev,4)]):
            yy = y + 53*k
            text(182, yy, name, 23, aqua if k == 2 else fg)
            for x,kind in [(470,"raw"),(963,"beauty")]:
                vals = [q["worst_pct"] for q in rows if q["type"]==kind and q["source"]==source and q["rho"]==r and q["dim"]==dim]
                assert len(vals)==3
                v=max(vals)
                color = alert if v>1.5 else aqua if k==2 else "#83b4e4"
                painter.rectangle((x,yy-10,x+round(93*v),yy+10), fill=color)
                text(x+438, yy, f"{v:.3f}%", 23, color, anchor="rm")
                xx=x+round(93*1.5)
                painter.line((xx,yy-19,xx,yy+19),width=2,fill=soft)
    text(46, 812, "竖线为 1.5% 验收线。0.80 是高亮度对照组。0.69 和 0.71 两组采用同一低亮度。", 23, soft)
    text(46, 858, "修复版忽略原有 DIM 请求。每个输入都比对了开启和关闭时的线性浮点输出。", 23, soft)
    im.save(dest / "compare.png")


full = not set(sys.argv[3:]) & {"cpu", "fixes"}
check_fixes("cpu" not in sys.argv[3:])
if "fixes" in sys.argv[3:]:
    raise SystemExit(0)
table = sweep(full)
if full:
    render(table)
print("physics checks", len(table), "point light trials")
