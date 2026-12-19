"""Audit animation frame order and two-slot parity on an idle Mac."""

import contextlib
import csv
import io
import sys
from pathlib import Path
from statistics import median

import quiet
from score import sheet

out = Path(sys.argv[1]) / "round8"
binary = sys.argv[2]
out.mkdir(parents=True, exist_ok=True)
header = "queue,run,case,width,height,spp,zero_copy,frames,serial_ms,batch_ms,changed_frames,max_delta,worst_psnr"
rows = []
for n in range(3):
    for mode in ["normal", "overlap"] if n % 2 == 0 else ["overlap", "normal"]:
        folder = out / mode
        opts = ["NB_ANIM_OVERLAP=1", "NB_ANIM_GPU_PIPELINE=overlap"] if mode == "overlap" else []
        args = [
            "NB_RENDER_CORE=1",
            *opts,
            f"NB_CORE_AUDIT_DIR={folder}",
            binary,
            "--ignored",
            "core_animation_audit",
            "--test-threads=1",
            "--nocapture",
        ]
        for _ in range(4):
            data = io.StringIO()
            with contextlib.redirect_stdout(data):
                rc = quiet.main(args.copy())
            if rc != 75:
                break
        text = data.getvalue()
        (out / f"{mode}_{n}.log").write_text(text)
        if rc:
            raise RuntimeError((rc, text[-300:]))
        entries = [line.split("AUDIT,")[1] for line in text.splitlines() if "AUDIT," in line]
        assert len(entries) == 10
        rows.extend([f"{mode},{n},{line}" for line in entries])
        (out / "timing.csv").write_text("\n".join([header, *rows]) + "\n")


result = []
for mode, case, direct in sorted({(r.split(",")[0], r.split(",")[2], r.split(",")[6]) for r in rows}):
    records = [
        r
        for r in csv.DictReader([header, *rows])
        if (r["queue"], r["case"], r["zero_copy"]) == (mode, case, direct)
    ]
    assert len(records) == 3
    result.append(
        [
            mode,
            case,
            direct,
            records[0]["spp"],
            sum(int(r["frames"]) for r in records),
            median(float(r["serial_ms"]) for r in records),
            median(float(r["batch_ms"]) for r in records),
            sum(int(r["changed_frames"]) for r in records),
            max(int(r["max_delta"]) for r in records),
        ]
    )
with (out / "speed.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(
        [
            "queue",
            "case",
            "zero_copy",
            "spp",
            "compared_frames",
            "serial_12_ms",
            "batch_12_ms",
            "changed_frames",
            "max_delta",
        ]
    )
    writer.writerows(result)
pictures = []
for case, direct, title in [
    ("motion", "false", "金属 4 spp"),
    ("history", "true", "历史复用 8 spp"),
    ("glass", "true", "玻璃 16 spp"),
]:
    pics = [
        (out / mode / f"{case}_{direct}_7_{variant}.png", caption)
        for mode, variant, caption in [
            ("normal", "serial", f"{title}   ·   顺序"),
            ("normal", "batch", "双槽批处理"),
            ("overlap", "batch", "双槽跨队列"),
        ]
    ]
    pictures.append(pics)
sheet(out / "frames.png", "第 8 帧   /   动画顺序与批处理对照", pictures)
