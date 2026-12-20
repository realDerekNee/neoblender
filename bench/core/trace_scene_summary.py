"""Summarize independent frames and their local risks, never use reference pixels during rendering."""

import sys
from pathlib import Path
from statistics import median

import product_metal as pm
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from trace_amber_reference import blocks
from trace_closeup import stat
from trace_detail_gate import WINDOW, base, cameras, image, stripe
from trace_flux import refs
from trace_general import PRODUCTS
from trace_matrix import LABELS, NAMES
from trace_room_grid import SEEDS, WIDTH, img

ROUNDS = (153, 155, 156, 158, 159, 160)


def frozen(root):
    sources = {
        PRODUCTS[0]: {
            f.stem.split("_")[-1]: image(f).astype(float)
            for n in range(142, 145)
            for f in (root / f"round{n}/cycles").glob("phone_dark_*.f32")
        },
        PRODUCTS[1]: {k: v.astype(float) for k, v in cameras(root).items()},
        **{
            k: {s: img(root / f"round149/cpu/{k}_128_{s}.f32", w) for s in SEEDS}
            for k, w in WIDTH.items()
        },
    }
    assert [len(t) for t in sources.values()] == [9, 3, 3, 3]
    return sources


def evaluate(root, rounds):
    truth = refs(root)
    targets = frozen(root)
    local = targets[PRODUCTS[1]]
    raw_ref = truth.mean(0)
    cy_width = [stripe(a)["width"] for a in local.values()]
    bounds = [
        min(stat(blocks(a[WINDOW]), blocks(t))[1] for a in local.values())
        for t in truth
    ]
    cache = {}
    output = []
    details = []
    for n in rounds:
        d = root / f"round{n}"
        for r in read(d / "cases.csv"):
            k = r["scene"]
            if k not in targets:
                continue
            path = Path(r["path"])
            assert pm.digest(path) == r["sha"]
            key = (k, r["sha"])
            if key not in cache:
                a = image(path).astype(float) if k in PRODUCTS else img(path, WIDTH[k])
                pairs = {t: stat(a, b) for t, b in targets[k].items()}
                q = {
                    "passed": sum(abs(v) <= 2 and e <= 6 for v, e in pairs.values()),
                    "count": len(pairs),
                    "max_energy": max(abs(v) for v, _ in pairs.values()),
                    "max_linear": max(e for _, e in pairs.values()),
                }
                if k == PRODUCTS[1]:
                    b = a[WINDOW]
                    rel = base(b) / base(raw_ref)
                    errors = [stat(blocks(b), blocks(t))[1] for t in truth]
                    edge = stripe(a)
                    q.update(
                        {
                            "mean_max": max(abs(stat(b, t)[0]) for t in truth),
                            "block": stat(blocks(b), blocks(raw_ref))[1],
                            "worst_ratio": max(
                                e / c for e, c in zip(errors, bounds, strict=True)
                            ),
                            "shape_min": min(rel),
                            "shape_max": max(rel),
                            "gaps": edge["gaps"],
                            "cv": edge["cv"],
                            "width_min": edge["width"] / max(cy_width),
                            "width_max": edge["width"] / min(cy_width),
                        }
                    )
                    q["local"] = bool(
                        q["mean_max"] <= 2
                        and q["worst_ratio"] <= 1
                        and min(rel) >= 0.7
                        and max(rel) <= 1.3
                        and edge["gaps"] == 0
                        and edge["cv"] <= 0.16
                        and q["width_min"] >= 0.75
                        and q["width_max"] <= 1.25
                    )
                cache[key] = q, pairs
            q, pairs = cache[key]
            record = {
                "round": n,
                **{f: r[f] for f in ("scene", "seed", "mode", "sha")},
                "applicable": r["applicable"],
                "display_valid": r["display_changed"] in ("", "0"),
            }
            for t, (v, e) in pairs.items():
                details.append(
                    record
                    | {
                        "target": t,
                        "energy": v,
                        "linear": e,
                        "pass": abs(v) <= 2 and e <= 6,
                    }
                )
            if k == PRODUCTS[1]:
                raw = path.with_suffix(".raw")
                if r["raw"]:
                    assert pm.digest(raw) == r["raw"]
                    q = q | {
                        "self": stat(
                            image(path)[WINDOW].astype(float),
                            image(raw)[WINDOW].astype(float),
                        )[0]
                    }
                    q["local"] = q["local"] and abs(q["self"]) <= 2
            output.append(record | q)
    return output, details


def tables(root, rounds, d):
    body = []
    entries = []
    data = []
    for n in rounds:
        folder = root / f"round{n}"
        items = read(folder / "impacts.csv")
        data.extend({"round": n, **r} for r in items)
        lines = (folder / "matrix.md").read_text().splitlines()
        if not body:
            body = lines[:2]
        body.extend(f"| {n} · " + line[2:] for line in lines[2:])
        for code, label in LABELS.items():
            rows = [r for r in items if r["mode"] == code]
            if rows:
                entries.append((n, label, rows))
    save(d / "all-impacts.csv", data)
    (d / "matrix-all.md").write_text("\n".join(body) + "\n")
    h = len(entries) * 65 + 289
    panel, draw, label = canvas(1710, h)
    label(32, 46, "每项改动在六个场景的整帧耗时变化", 36, FG, True)
    label(
        32,
        96,
        "相对各自对照的中位变化，单位为 %     /     负值更快，正值更慢     /     单批筛查，不代表同画质倍数",
        21,
        SOFT,
    )
    label(34, 153, "轮次    优化", 22, SOFT, True)
    for i, name in enumerate(NAMES.values()):
        label(472 + 220 * i, 153, name, 22, FG, True, "mm")
    for j, (n, title, rows) in enumerate(entries):
        y = 182 + 65 * j
        label(33, y + 27, str(n), 18, SOFT)
        label(108, y + 27, title, 22, FG, True)
        for i, k in enumerate(NAMES):
            subset = [r for r in rows if r["scene"] == k]
            x = 472 + 220 * i
            if any(r.get("display_valid", "True") != "True" for r in subset):
                label(x, y + 28, "导出不符", 18, GOLD, False, "mm")
                continue
            if not subset or subset[0]["applicable"] != "True":
                label(
                    x,
                    y + 28,
                    "未触发" if subset else "无有效数据",
                    18,
                    SOFT,
                    False,
                    "mm",
                )
                continue
            mark = "*" if any(r["equal"] != "True" for r in subset) else ""
            if any(r["control_consistent"] != "True" for r in subset):
                mark += "!"
            v = median(float(r["pct_ms"]) for r in subset)
            quiet = abs(v) < 2
            color = SOFT if quiet else MINT if v < 0 else GOLD
            fill = "#172330" if quiet else "#0e3436" if v < 0 else "#3a2b22"
            draw.rounded_rectangle((x - 105, y, x + 105, y + 56), radius=5, fill=fill)
            label(x, y + 28, f"{v:+.2f}" + mark, 23, color, True, "mm")
    label(
        32,
        h - 70,
        "* 成片字节有变化。 ! 首尾成片不同。灰色只表示绝对变化小于 2%，不代表统计显著性。",
        20,
        SOFT,
    )
    label(
        32,
        h - 33,
        "两种缩减场景仅作兼容性测试。轮次之间配置有变化，具体毫秒数、开关生效范围和质量另列。",
        20,
        SOFT,
    )
    panel.save(d / "all-scenes.png")


def main(root, rounds):
    d = root / f"round{max(rounds)}"
    tables(root, rounds, d)
    q, pairs = evaluate(root, rounds)
    save(d / "held-pairs.csv", pairs)
    fixed = [
        "self",
        "mean_max",
        "block",
        "worst_ratio",
        "shape_min",
        "shape_max",
        "gaps",
        "cv",
        "width_min",
        "width_max",
        "local",
    ]
    save(d / "held-quality.csv", [{**dict.fromkeys(fixed, ""), **r} for r in q])
    print("checked", len(q), len(pairs))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), tuple(map(int, sys.argv[2:])) or ROUNDS)
