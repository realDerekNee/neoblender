"""Build a local inspection page from one Studio batch. Original PNGs only."""
import argparse
import csv
import hashlib
import html
import json
import math
import os
import statistics
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
NAMES = {"spring": "Spring", "junk-shop": "Junk Shop", "classroom": "Classroom",
         "monster": "Monster", "phone_dark": "Phone", "perfume_glass": "Perfume",
         "barcelona-pavilion": "Barcelona Pavilion", "lone-monk": "Lone Monk",
         "racing-car": "Racing car", "scanlands": "Scanlands", "speaker_light": "Speaker"}
PRODUCT_CAPS = {"phone_dark": 256, "perfume_glass": 128, "speaker_light": 128}
ROLES = ("cycles", "main", "candidate")
STATES = {"stopped": "中止", "incomplete": "未完成", "diagnostic": "仅诊断", "blocked": "无法测量"}


def load(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def median(items):
    values = list(items)
    return statistics.median(values) if values else None


def evidence(values):
    """Keep the sampling and timing receipts, leaving local machine paths out."""
    if isinstance(values, dict):
        return {k: evidence(v) for k, v in values.items() if k not in ("missing_inputs", "camera_log")}
    if isinstance(values, list):
        return [evidence(v) for v in values]
    if isinstance(values, str) and values.startswith("/"):
        return Path(values).name
    return values


def directory(work, name, notes):
    path = (work / notes.get("path", name)).resolve()
    if not path.is_relative_to(work.resolve()) or path == work.resolve():
        raise ValueError(f"{name}: expected a directory in this batch's work folder")
    return path


def check_registration(scene, target, doc, source):
    if not doc:
        return
    # Historical score-only fixtures omit the scene ID. Never use an alias
    # or promote an unregistered image on the strength of a directory name.
    if doc.get("scene", source.name) != scene:
        raise ValueError(f"{scene}: wrong scene in summary")
    product = scene in PRODUCT_CAPS
    if ("rounds" in doc) == product or ("rows" in doc) != product:
        raise ValueError(f"{scene}: unexpected worker summary")
    cap = PRODUCT_CAPS.get(scene, 96)
    if (doc.get("cap", cap) != cap
            or doc.get("target", target) != target or doc.get("size", target["res"]) != target["res"]
            or doc.get("seeds", target["seeds"]) != target["seeds"]):
        raise ValueError(f"{scene}: different registration or sample cap")
    for i, row in enumerate(doc.get("rounds", doc.get("rows", [])), 1):
        order = row["order"]
        if len(set(order)) != len(order) or not set(order) <= set(ROLES):
            raise ValueError(f"{scene}: unexpected worker order")
        if "scene" in doc:
            idx = i-1 if product else 0
            if idx >= len(target["seeds"]) or row["seed"] != target["seeds"][idx]:
                raise ValueError(f"{scene}: unexpected seed in round {i}")
        for role, arm in row.get("arms", {}).items():
            label = f"{scene}-000-{i}-{role}"
            if role not in order or arm.get("role", role) != role or arm.get("ticket", label) != label:
                raise ValueError(f"{scene}: mismatched worker in round {i}")


def film(source, candidates, size):
    """Only use original PNGs from the selected round. A partial file is local to its arm."""
    result = {}
    for path, expected, verified, caption in candidates:
        if not path.is_file():
            continue
        if path.resolve() != path or not path.is_relative_to(source):
            raise ValueError("unexpected image path")
        try:
            with Image.open(path, formats=["PNG"]) as image:
                if list(image.size) != size or image.mode not in ("RGB", "RGBA"):
                    raise ValueError("unexpected image format")
                image.verify()
            with Image.open(path) as image:
                image.load()
            with path.open("rb") as handle:
                sha = hashlib.file_digest(handle, "sha256").hexdigest()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            result = {"problem": "图像损坏或尺寸不符"}
            continue
        if expected is not None and expected != sha:
            result = {"problem": "图像哈希不符"}
            continue
        confirmed = verified and expected is not None
        result.update(source=str(path.relative_to(source)), sha256=sha, verified=confirmed,
                      caption=caption if confirmed else "仅诊断，未核验对照 · " + caption)
        return result
    return result


def selected_films(source, scene, doc, target, notes, meta):
    projects = scene not in PRODUCT_CAPS
    samples = doc.get("rounds" if projects else "rows", [])
    seeds = target["seeds"]
    index = notes.get("round", 1)
    if type(index) is not int or index < 1 or index > (2 if projects else len(seeds)):
        raise ValueError(f"{scene}: invalid round")
    seed = notes.get("seed", seeds[0 if projects else index-1])
    if type(seed) is not int or seed not in seeds:
        raise ValueError(f"{scene}: unregistered seed")
    if not projects:
        if "round" in notes and seeds[index-1] != seed:
            raise ValueError(f"{scene}: conflicting round and seed")
        index = seeds.index(seed) + 1
    row = samples[index-1] if index <= len(samples) else {}
    meta.update(shown=index if projects else seed, shown_round=index, shown_seed=row.get("seed", seed))
    if "scene" not in doc or "cap" not in doc:
        return
    # Products append a row after the entire triplet, display and checks.
    # On failure only the next expected seed may have unrecorded PNGs.
    partial = doc.get("status") in ("incomplete", "stopped")
    if not row and (projects or not partial or index != len(samples)+1):
        return
    folder = source / (f"round-{index}" if projects else str(seed))
    for role in ROLES:
        if (role == "main" and meta["blocked"]) or (row and role not in row["order"]):
            continue
        valid = bool(row and role in meta["rows"][index-1]["values"])
        view = target["view"]
        if projects:
            arm = row["arms"].get(role)
            if arm is None:
                continue
            dest = folder / role
            saved = arm.get("png_sha256")
            options = [(dest / "frame.png", saved, valid, view + " · 末帧")]
            if role == "candidate" and not valid:
                for i in (1, 0):
                    options.append((dest / f"partial-{i}.png", None, False, f"中止前第 {i+1} 帧，视图未核验"))
            if scene in ("classroom", "monster"):
                # Production moves Cycles' original before applying the
                # saved view to all three last frames in a separate lease.
                if role == "cycles":
                    options.append((dest / "worker.png", None, False, view + " · Cycles 原图"))
                else:
                    options.append((dest / "first-AgX.png", None, False, "原生 AgX 首帧，视图未对齐"))
        else:
            options = [(folder / (role+".png"), row.get("png_sha256", {}).get(role), valid, view + " · 末帧")]
            if role != "cycles":
                dest = folder / ("main" if role == "main" else f"embedded-{seed}")
                options.append((dest / f"{scene}_{doc['cap']}spp.png", None, False, "原生 AgX 末帧，视图未对齐"))
        meta["images"][role] = film(source, options, target["res"])
    if not row and any(meta["images"].values()):
        meta["rows"].append(dict(seed=seed, order=[], values={},
                                 status={role: "incomplete" for role in ROLES}))


def describe(folder, scene, title, target, notes):
    source = directory(folder, scene, notes)
    if (source / "summary.json").is_symlink():
        raise ValueError(f"{scene}: unexpected summary link")
    doc = load(source / "summary.json")
    check_registration(scene, target, doc, source)
    state = STATES.get(doc.get("status"), "未测")
    if notes.get("state") and notes["state"] != state:
        state = (state+" · " if doc.get("status") in STATES else "") + notes["state"]
    metadata = {"scene": scene, "name": title, "size": " × ".join(map(str, target["res"])),
                "frame": target["frame"], "notes": notes.get("notes", ""),
                "state": state, "status": doc.get("status"), "cap": doc.get("cap"), "images": {},
                "rows": [], "extra": notes.get("extra", ""), "focus": notes.get("focus", [.5, .5]),
                "blocked": doc.get("main", {}).get("status") == "blocked",
                "reference": evidence(doc.get("reference")), "target": target}
    projects = "rounds" in doc
    samples = doc.get("rounds" if projects else "rows", [])
    for row in samples:
        entry = {"seed": row["seed"], "order": row["order"], "values": {},
                 "status": {},
                 "gates": evidence(row.get("gates")), "linear_pass": row.get("linear_pass"),
                 "quality": row.get("quality"), "display_ms": row.get("display_ms", row.get("process_ms", {}).get("display"))}
        for role in ROLES:
            if role == "main" and metadata["blocked"]:
                entry["status"][role] = "blocked"
                continue
            if projects:
                arm = row["arms"].get(role, {})
                entry["status"][role] = arm.get("status", "unmeasured")
                if arm.get("status") != "measured":
                    continue
                entry["values"][role] = dict(first=arm["first_ms"], warm=arm["warm_ms"],
                                             process=arm["process_ms"], linear=arm.get("linear"),
                                             spp=arm["controls"].get("actual_mean_spp"),
                                             frames_ms=arm["raw_ms"], controls=evidence(arm["controls"]))
            else:
                if role not in row["order"] or not all(role in row.get(k, {}) for k in
                        ("raw_ms", "warm_ms", "process_ms", "linear", "receipts")):
                    entry["status"][role] = "incomplete"
                    continue
                entry["status"][role] = "measured"
                entry["values"][role] = dict(first=row["raw_ms"][role][0], warm=row["warm_ms"][role],
                                             process=row["process_ms"][role], linear=row["linear"][role],
                                             spp=row["receipts"][role].get("actual_mean_spp"),
                                             frames_ms=row["raw_ms"][role], controls=evidence(row["receipts"][role]))
            clocks = entry["values"][role]
            frames = clocks["frames_ms"]
            if (len(frames) != 3 or not all(math.isfinite(x) and x > 0 for x in [*frames, clocks["process"]])
                    or clocks["first"] != frames[0] or not math.isclose(clocks["warm"], median(frames[1:]))):
                raise ValueError(f"{scene}: invalid {role} clocks")
        metadata["rows"].append(entry)
    selected_films(source, scene, doc, target, notes, metadata)
    metadata["times"] = {role: median(r["values"][role]["warm"] for r in metadata["rows"]
                                       if role in r["values"]) for role in ROLES}
    return metadata


def number(x, scale=1, digits=2):
    return "—" if x is None else f"{x/scale:,.{digits}f}"


def link_image(path, target):
    if not target.exists():
        os.link(path, target)
    if target.is_symlink() or not os.path.samefile(path, target):
        raise RuntimeError(f"stale comparison file {target.name}")


def make(root):
    work = root / "work"
    out = root / "review"
    out.mkdir(exist_ok=True)
    notes = load(root / "review.json")
    targets = load(HERE / "scenes.json")
    targets["speaker_light"] = {"res": [1280, 720], "frame": 0, "view": "AgX",
                                "seeds": [365, 2027, 7919, 1709, 8867, 3209]}
    html_fragments, scores, details = [], [], []
    esc = html.escape
    labels = {"cycles": "Cycles 5.3", "main": "main", "candidate": "候选"}
    csvdata = [["场景", "分辨率", "帧", "轮次", "种子", "运行顺序", "引擎", "采样上限", "实际平均样本数",
                "首帧 ms", "热帧中位 ms", "进程总耗时 ms", "残差噪声 %", "能量偏差 %", "最大通道偏差 %",
                "状态", "说明", "本页图像"]]
    for index, (name, title) in enumerate(NAMES.items()):
        target = targets[name]
        s = describe(work, name, title, target, notes.get(name, {}))
        source = directory(work, name, notes.get(name, {}))
        selection = ""
        if any(s["images"].values()):
            selection = f'　·　第 {s["shown_round"]} 轮　种子 {s["shown_seed"]}'
        opening = f'<div class="title"><h2><span>{index+1:02}</span> {title}</h2><small>{s["size"]}　F{s["frame"]}{selection}　·　{esc(s["state"])}</small></div>'
        figures = []
        for role in ROLES:
            img = s["images"].get(role, {})
            caption = labels[role]
            if "source" in img:
                filename = name + "-" + role + ".png"
                link_image(source / img["source"], out / filename)
                img["file"] = filename
                caption += " · " + esc(img["caption"])
                body = f'<img decoding="async" loading="lazy" src="{filename}" alt="{title} {labels[role]}">'
            else:
                msg = ("该接口不支持本次自适应与引导降噪组合" if role == "main" and s["blocked"]
                       else img.get("problem", "无本轮成片"))
                body = f'<div class="empty">{msg}</div>'
            figures.append(f'<figure><div class="frame">{body}</div><figcaption>{caption}</figcaption></figure>')
        times = "".join('<td>'+number(s["times"][r],1000,3)+'</td>' for r in ROLES)
        scores.append(f'<tr><th><a href="#{name}">{title}</a></th>{times}<td>{esc(s["state"])}</td></tr>')
        measures = []
        for n, row in enumerate(s["rows"] or [dict(seed=None,order=[],values={})], 1):
            for role in ROLES:
                v = row["values"].get(role, {})
                linear = v.get("linear") or {}
                metrics = [v.get(k) for k in ("first","warm","process")] + [linear.get(k) for k in ("noise_pct","bias_pct","worst_pct")]
                status = s["state"]
                if role == "main" and s["blocked"]:
                    status = "该接口不支持"
                elif row.get("status", {}).get(role) == "incomplete":
                    status = "未完成，未计时"
                elif row["seed"] is not None and not v:
                    status = "未测"
                img = s["images"].get(role, {}) if n == s["shown_round"] else {}
                csvdata.append([title,s["size"],s["frame"],n if row["seed"] is not None else None,
                                row["seed"]," / ".join(row["order"]),role,s["cap"],
                                "未知" if v.get("spp") is None else json.dumps(v["spp"]),
                                *metrics,status,s["notes"],img.get("caption", img.get("problem"))])
                if v:
                    measures.append(f'<tr><th>{n} · {row["seed"]} · {labels[role]}</th>'+''.join(f'<td>{number(x)}</td>' for x in metrics)+'</tr>')
        data = ""
        if measures:
            data = '<details><summary>逐轮数据</summary><div class="rail"><table><thead><tr><th>轮次 · 种子 · 版本</th><th>首帧 ms</th><th>热帧 ms</th><th>进程 ms</th><th>噪声 %</th><th>能量 %</th><th>通道最大 %</th></tr></thead><tbody>'+''.join(measures)+'</tbody></table></div></details>'
        x, y = s["focus"]
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("invalid zoom center")
        dims = f'--x:{x};--y:{y}'
        if any(img.get("verified") is False for img in s["images"].values()):
            opening += '<p>仅诊断的图像保留原始视图，不参与画质对照。计时只列通过运行检查的记录。</p>'
        if s["rows"] and any(set(r["values"]) != set(r["order"]) for r in s["rows"]):
            opening += '<p>部分轮次缺少结果。各列中位数按各自完成的轮次计算，不能直接比较。</p>'
        html_fragments.append(f'<section id="{name}" style="{dims}">'+opening+'<div class="strip">'+''.join(figures)+'</div><div class="tools"><button>放大至 200%</button><span>移动指针，同步看细节</span></div><p>'+esc(s["notes"])+'</p>'+data+'</section>')
        details.append(s)
    for key,label in (("zoom","镜头推拉"),("focus","拉焦")):
        entry = notes.get(key, {})
        path = directory(work, key, entry) / "review.png"
        pic = ""
        if path.exists():
            result = load(path.parent / "result.json")
            if path.is_symlink() or result.get("scene") != key or result.get("status") != "needs_manual_review":
                raise ValueError(f"{key}: wrong or incomplete motion sheet")
            link_image(path, out / (key+".png"))
            pic = f'<a href="{key}.png"><img class="motion" loading="lazy" alt="{label}" src="{key}.png"></a>'
        html_fragments.append(f'<section id="{key}"><h2>{label}</h2><p>{esc(entry.get("notes","未测"))}</p>'+pic+'</section>')
    with (out / "scores.csv").open("w", encoding="utf-8-sig") as file:
        csv.writer(file).writerows(csvdata)
    (out / "data.json").write_text(json.dumps(details,ensure_ascii=False,indent=2))
    page = (HERE / "report.html").read_text()
    page = (page.replace("{{scores}}","".join(scores)).replace("{{panels}}","".join(html_fragments))
            .replace("{{versions}}",esc(notes.get("versions",""))).replace("{{intro}}",esc(notes.get("intro",""))))
    (out / "index.html").write_text(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    make(parser.parse_args().batch)
