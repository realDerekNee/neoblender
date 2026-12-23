"""Score each engine against itself. Compare its reference separately to the other engine."""

import argparse
import csv
import json
import math
import statistics as stats
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import uniform_filter

ROOT = Path("target/production")
SCENES = {
    "classroom": "Classroom",
    "monster": "Monster Under the Bed",
    "flat": "Italian Flat",
    "fur": "Animal Fur",
}


def quality(a, b):
    x, y = [np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0 for im in (a, b)]
    if x.shape != y.shape:
        raise ValueError("film mismatch")

    def mean(t):
        return uniform_filter(t, (7, 7, 1))

    def psnr(sq):
        return -10 * math.log10(max(float(np.mean(sq)), 1e-16))

    mx, my = mean(x), mean(y)
    xx, yy, xy = [v * 49 / 48 for v in (mean(x * x) - mx * mx, mean(y * y) - my * my, mean(x * y) - mx * my)]
    sim = (2 * mx * my + 0.01**2) * (2 * xy + 0.03**2) / ((mx * mx + my * my + 0.01**2) * (xx + yy + 0.03**2))
    err = (x - y) ** 2
    energy = np.mean((y - my) ** 2, axis=2)
    hi = energy >= np.quantile(energy, 0.9)
    return np.array([psnr(err), sim[3:-3, 3:-3].mean(), psnr(err[hi])])


def read(path):
    return json.loads(path.read_text())


def sheet(path, rows, title, heads):
    font = "/System/Library/Fonts/Hiragino Sans GB.ttc"

    source_height = rows[0][1][0][0].height
    if source_height > 540:

        def preview(im):
            return im.resize((round(im.width * 360 / im.height), 360), Image.Resampling.LANCZOS)

        rows = [(title, [(preview(im), caption) for im, caption in cols]) for title, cols in rows]
    scale = max(1, rows[0][1][0][0].height // 180)

    def text(x, y, label, size=17, fg="#e6ebf3", bold=False):
        draw.text(
            (x * scale, y * scale),
            label,
            fill=fg,
            font=ImageFont.truetype(font, size * scale, index=int(bold)),
        )

    w = max(im.width for _, cols in rows for im, _ in cols)
    h = rows[0][1][0][0].height // scale
    w = (w + scale - 1) // scale
    count = len(heads)
    board = Image.new(
        "RGB", ((48 + (w + 14) * count) * scale, (101 + len(rows) * (h + 79) + 36) * scale), "#12181f"
    )
    draw = ImageDraw.Draw(board)
    text(24, 13, title, 26, bold=True)
    for j, head in enumerate(heads):
        text(24 + j * (w + 14), 61, head, 18, "#64dfc0" if j == 0 else "#bdccdf", True)
    for i, (name, cols) in enumerate(rows):
        y = 97 + i * (h + 79)
        text(24, y - 1, name, 16, "#b4c1ce")
        for j, (im, label) in enumerate(cols):
            x = 24 + j * (w + 14)
            assert im.height == h * scale
            board.paste(im, (x * scale + (w * scale - im.width) // 2, (y + 28) * scale))
            size = 15
            while size > 8 and ImageFont.truetype(font, size * scale).getlength(label) > (w - 4) * scale:
                size -= 1
            text(x, y + h + 32, label, size)
    note = "缩览，按原尺寸评分" if source_height > 540 else "原图 1:1"
    text(
        24,
        board.height // scale - 32,
        f"M5 Max    /    Metal    /    AgX    /    热帧中位数    /    {note}，质量分数各对自己的参考",
        15,
        "#a3b7c4",
    )
    board.save(path)


def passes_gate(q, gate):
    """Require all three coordinates. A tie qualifies, an invalid metric never does."""
    return bool(np.isfinite(q).all() and np.isfinite(gate).all() and np.all(q >= gate))


def reference_noise(a, b):
    """Estimated display MSE of the average of two equal independent halves.

    Diagnostic only. AgX(mean) need not equal mean(AgX) and may be clipped.
    """
    if a.shape != b.shape or a.size == 0:
        raise ValueError("incompatible split references")
    delta = np.asarray(a, np.float32) - np.asarray(b, np.float32)
    return float(np.mean(delta**2, dtype=np.float64) * 0.25)


def independent_mse(im, a, b):
    """Cross-product estimate of display error vs two independent references."""
    x = np.asarray(im.convert("RGB"), np.float32)
    return float(np.mean((x - a) * (x - b), dtype=np.float64))


def proposal(record):
    return (
        record.get("light_sampling", "auto"),
        record.get("sun_sampling", "off"),
        record.get("cubic_ribbons", False),
    )


def reference_gate(
    repeat_db,
    neo_a_db,
    neo_b_db,
    cycles_a_db,
    cycles_b_db,
    stable_upper_mse,
    *,
    cycles_stable_mse=0.0,
):
    """The repeat only qualifies the references. Compare timed films on each."""
    return bool(
        np.isfinite(
            [
                repeat_db,
                neo_a_db,
                neo_b_db,
                cycles_a_db,
                cycles_b_db,
                stable_upper_mse,
                cycles_stable_mse,
            ]
        ).all()
        and repeat_db > 40
        and neo_a_db >= cycles_a_db
        and neo_b_db >= cycles_b_db
        and 0 <= stable_upper_mse <= max(0.25, cycles_stable_mse)
    )


def check_transport(record, expected=None):
    """Legacy references predate profiles. Only the source setting can use them."""
    profile = record.get("profile", "scene")
    if record.get("region"):
        raise ValueError("a diagnostic crop cannot enter the full-frame gate")
    if "profile" not in record and "controls" not in record:
        if expected and expected[0] != "scene":
            raise ValueError("legacy source reference cannot score a modified setting")
        return expected or ("scene", None)
    if profile != record.get("applied_profile") or profile not in (
        "scene",
        "physical",
        "audit",
        "no-indirect",
        "no-glossy",
    ):
        raise ValueError("transport profile not applied")
    direct, indirect, glossy = record["source_controls"]
    controls = [
        direct,
        0 if profile in ("physical", "no-indirect") else indirect,
        0 if profile in ("physical", "no-glossy") else glossy,
    ]
    if profile == "audit":
        controls = [0, 0, 0]
        depth = record.get("transport_depth")
        if (not isinstance(depth, list) or len(depth) != 2 or type(depth[0]) is not int
                or depth[0] < 0 or depth != [depth[0]] * 2):
            raise ValueError("missing or truncated audit glossy depth")
    if record["controls"] != controls or not np.isfinite(controls).all():
        raise ValueError("effective clamp or filter differs from request")
    if expected and (profile != expected[0] or expected[1] is not None and controls != expected[1]):
        raise ValueError("mixed transport settings in score")
    return profile, controls


def require_audit_pair(reference, trial):
    for record in (reference, trial):
        check_transport(record, ("audit", [0, 0, 0]))
    if trial["transport_depth"] != reference["transport_depth"]:
        raise ValueError("mixed audit bounce limits")


def require_audit_parts(record, parts):
    """Prevent a resumed reference from inheriting the profile of its final part."""
    if len(parts) != record["parts"] or not parts:
        raise ValueError("incomplete audit reference")
    for i, part in enumerate(parts):
        require_audit_pair(record, part)
        if part["part"] != i or any(part[k] != record[k] for k in ("name", "tag", "parts", "spp", "height", "width")):
            raise ValueError("mixed audit reference parts")


def score(tag, ref, dest, split_check=False, scenes=None):
    dest.mkdir(exist_ok=True, parents=True)
    records, panels, comparisons = [], [], []
    for name, title in SCENES.items():
        if scenes and name not in scenes:
            continue
        root = ROOT / name
        cycles = root / tag if (root / tag / "cycles_32.json").exists() else root / "r1"
        homes = {"cycles": cycles, "neo": root / tag}
        seeds = {}
        sampling = {}
        transport = None
        for e, folder in homes.items():
            evidence = read(folder / f"{e}_{ref}r.json")
            transport = check_transport(evidence, transport)
            if (
                not evidence["ref"]
                or evidence["spp"] * evidence.get("chunks", 1) != ref
                or evidence.get("denoise", False)
            ):
                raise ValueError(f"invalid reference in {folder}")
            sampling[e] = proposal(evidence)
            seeds[e] = set(evidence.get("seeds", [evidence["seed"]]))
            if "seeds" in evidence and (
                len(seeds[e]) != evidence["chunks"] or len(evidence["seeds"]) != len(seeds[e])
            ):
                raise ValueError(f"repeated reference in {folder}")
        refs = {e: Image.open(d / f"{e}_{ref}r.png") for e, d in homes.items()}
        cross = quality(refs["neo"], refs["cycles"])
        scores = {}
        estimates = {}
        residuals = {}
        for e, folder in homes.items():
            if split_check:
                a, b = [
                    np.asarray(Image.open(folder / f"{e}_{ref}r.{k}.png").convert("RGB"), np.float32)
                    for k in ("a", "b")
                ]
                residuals[e] = reference_noise(a, b)
            for file in sorted(folder.glob(e + "_*.json")):
                if ".p" in file.stem:
                    continue
                data = read(file)
                if data["ref"] or len(data["ms"]) < 3:
                    continue
                transport = check_transport(data, transport)
                if proposal(data) != sampling[e]:
                    raise ValueError(
                        f"candidate and reference use different proposals or curve bases: {file}"
                    )
                img = Image.open(file.with_suffix(".png"))
                if data["height"] != refs[e].height or img.size != refs[e].size or data["seed"] in seeds[e]:
                    raise ValueError(file)
                if split_check:
                    estimates[e, data["spp"]] = independent_mse(img, a, b)
                q = quality(img, refs[e])
                m = stats.median(data["ms"][1:])
                scores[e, data["spp"]] = (img, q, m, data)
        if ("cycles", 32) not in scores or not any(e == "neo" for e, _ in scores):
            raise ValueError(f"missing baseline or trial for {name}")
        gate = scores["cycles", 32][1]
        best = {}
        for (e, spp), (img, q, m, data) in scores.items():
            raw = passes_gate(q, gate)
            ok = raw
            if split_check:
                estimate = estimates[e, spp]
                ok = raw and 0 < estimate <= estimates["cycles", 32]
            if ok and (e not in best or m < best[e][1]):
                best[e] = (spp, m)
            records.append(
                dict(
                    scene=name,
                    engine=e,
                    width=img.width,
                    height=img.height,
                    spp=spp,
                    ref_spp=ref,
                    seed=data["seed"],
                    profile=transport[0],
                    controls=data.get("controls", ""),
                    light_sampling=data.get("light_sampling", ""),
                    adaptive=data.get("adaptive", ""),
                    core_pack=data.get("core_pack", ""),
                    first_ms=data["ms"][0],
                    file_to_png_ms=data.get("file_to_png_ms", ""),
                    warm_ms=m,
                    psnr=q[0],
                    ssim=q[1],
                    detail=q[2],
                    passes_raw_gate=raw,
                    reference_noise_mse=residuals.get(e, ""),
                    independent_mse=estimates.get((e, spp), ""),
                    meets_self_threshold=ok,
                    sun_sampling=data.get("sun_sampling", ""),
                    cubic_ribbons=data.get("cubic_ribbons", ""),
                    reference_status="self_only",
                    ref_pair_psnr=cross[0],
                    ref_pair_ssim=cross[1],
                    times=data["ms"],
                    denoiser=data.get("denoiser", "OIDN"),
                    load_ms=data.get("load_ms", ""),
                )
            )
        print(name, "ref gap", cross.round(4), "gate", gate.round(4), "self convergence", best)
        # Show the cheapest measured self-qualified setting. Even if the
        # individual noise targets match, cross-engine fidelity can still fail.
        chosen = []
        selected = {}
        for e in ["neo", "cycles"]:
            if e in best:
                n = best[e][0]
            else:
                n = max(s for engine, s in scores if engine == e)
            selected[e] = n
            im, q, ms, _ = scores[e, n]
            flag = "" if e in best else "  未达标"
            timing = f"{ms:.1f} ms · " if "neo" in best else ""
            chosen.append((im, f"{n} spp · {timing}{q[0]:.2f} dB{flag}"))
        a, b = [np.asarray(x.convert("RGB"), np.int16) for x in (refs["neo"], refs["cycles"])]
        delta = Image.fromarray(np.minimum(255, np.abs(a - b) * 3).astype("uint8"))
        chosen.append((delta, "两引擎参考图 RGB 绝对差 ×3"))
        caption = f"{title}    ·    参考图 SSIM {cross[1]:.4f}"
        caption += f"      原图 {cross[0]:.2f} dB，仅检查自身收敛"
        comparisons.append((caption, chosen))
        cols = []
        for e in ["neo", "cycles"]:
            img, q, m, _ = scores[e, selected[e]]
            flag = "未达标" if e not in best else ""
            cols.append((img, f"{selected[e]} spp · {q[0]:.2f} dB · {q[1]:.4f} {flag}"))
        cols.extend(
            [(refs["neo"], f"NeoBlender   /   {ref} spp"), (refs["cycles"], f"Cycles   /   {ref} spp")]
        )
        panels.append(
            (
                f"{title}    ·    {img.width} × {img.height}        两张参考图之间  {cross[0]:.2f} dB    SSIM {cross[1]:.4f}",
                cols,
            )
        )
    with (dest / f"{tag}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    sheet(
        dest / f"{tag}-gate.png",
        comparisons,
        f"第 {tag[1:]} 轮   /   各自收敛门槛与画面差异",
        ["NeoBlender    最快通过或最高采样", "Cycles    最快通过", "亮处表示差异较大"],
    )
    sheet(
        dest / f"{tag}.png",
        panels,
        f"NeoBlender    /    第 {tag[1:]} 轮    ·    收敛对照与独立参考",
        ["NeoBlender    候选", "Cycles    候选", "NeoBlender    参考", "Cycles    参考"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("round")
    p.add_argument("reference", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--split-check", action="store_true", help="also require matching independent split error")
    p.add_argument("--scenes", nargs="+", choices=list(SCENES))
    args = p.parse_args()
    score(args.round, args.reference, args.out, args.split_check, args.scenes)
