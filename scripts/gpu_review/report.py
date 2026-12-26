"""Build a local inspection page from one Studio batch. Original PNGs only."""
import argparse
import csv
import html
import json
import os
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ["Spring", "Junk Shop", "Classroom", "Monster", "Phone", "Perfume",
         "Barcelona Pavilion", "Lone Monk", "Racing car", "Scanlands", "Speaker"]
ROLES = ("cycles", "main", "candidate")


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


def describe(folder, scene, title, target, notes):
    source = folder / notes.get("path", scene)
    doc = load(source / "summary.json")
    metadata = {"scene": scene, "name": title, "size": " × ".join(map(str, target["res"])),
                "frame": target["frame"], "notes": notes.get("notes", ""),
                "state": notes.get("state", "未测"), "cap": doc.get("cap"), "images": {},
                "rows": [], "extra": notes.get("extra", ""), "focus": notes.get("focus", [.5, .5]),
                "blocked": doc.get("main", {}).get("status") == "blocked",
                "reference": evidence(doc.get("reference")), "target": target}
    projects = "rounds" in doc
    samples = doc.get("rounds" if projects else "rows", [])
    if projects:
        choice = notes.get("round", 1)
        stem = source / ("round-" + str(choice))
        for role in ROLES:
            metadata["images"][role] = stem / role / "frame.png"
    else:
        choice = notes.get("seed", target["seeds"][0])
        for role in ROLES:
            metadata["images"][role] = source / str(choice) / (role + ".png")
    metadata["shown"] = choice
    for i, row in enumerate(samples):
        entry = {"seed": row["seed"], "order": row["order"], "values": {},
                 "gates": evidence(row.get("gates")), "linear_pass": row.get("linear_pass"),
                 "quality": row.get("quality"), "display_ms": row.get("process_ms", {}).get("display")}
        for role in ROLES:
            if projects:
                arm = row["arms"].get(role, {})
                if arm.get("status") != "measured":
                    continue
                entry["values"][role] = dict(first=arm["first_ms"], warm=arm["warm_ms"],
                                             process=arm["process_ms"], linear=arm.get("linear"),
                                             spp=arm["controls"].get("actual_mean_spp"),
                                             frames_ms=arm["raw_ms"], controls=evidence(arm["controls"]))
            else:
                entry["values"][role] = dict(first=row["raw_ms"][role][0], warm=row["warm_ms"][role],
                                             process=row["process_ms"][role], linear=row["linear"][role],
                                             spp=row["receipts"][role].get("actual_mean_spp"),
                                             frames_ms=row["raw_ms"][role], controls=evidence(row["receipts"][role]))
        metadata["rows"].append(entry)
    metadata["times"] = {role: median(r["values"][role]["warm"] for r in metadata["rows"]
                                       if role in r["values"]) for role in ROLES}
    return metadata


def number(x, scale=1, digits=2):
    return "—" if x is None else f"{x/scale:,.{digits}f}"


def make(root):
    work = root / "work"
    out = root / "review"
    out.mkdir(exist_ok=True)
    notes = load(root / "review.json")
    targets = load(HERE / "scenes.json")
    targets["speaker_light"] = {"res": [1280, 720], "frame": 0, "seeds": [365, 2027, 7919, 1709, 8867, 3209]}
    html_fragments, scores, details = [], [], []
    esc = html.escape
    labels = {"cycles": "Cycles 5.3", "main": "main", "candidate": "候选"}
    csvdata = [["场景", "分辨率", "帧", "轮次", "种子", "运行顺序", "引擎", "采样上限", "实际平均样本数",
                "首帧 ms", "热帧中位 ms", "进程总耗时 ms", "残差噪声 %", "能量偏差 %", "最大通道偏差 %",
                "状态", "说明"]]
    for index, ((name, target), title) in enumerate(zip(targets.items(), NAMES, strict=True)):
        s = describe(work, name, title, target, notes.get(name, {}))
        opening = f'<div class="title"><h2><span>{index+1:02}</span> {title}</h2><small>{s["size"]}　F{s["frame"]}　·　{esc(s["state"])}</small></div>'
        figures = []
        for role in ROLES:
            p = s["images"][role]
            if p.is_file() and p.stat().st_size > 32:
                filename = name + "-" + role + ".png"
                target_path = out / filename
                if not target_path.exists():
                    os.link(p, target_path)
                if not os.path.samefile(p, target_path):
                    raise RuntimeError(f"stale comparison file {filename}")
                body = f'<img decoding="async" loading="lazy" src="{filename}" alt="{title} {labels[role]}">'
            else:
                msg = "该接口不支持" if role == "main" and s["blocked"] else "无本轮成片"
                body = f'<div class="empty">{msg}</div>'
            figures.append(f'<figure><div class="frame">{body}</div><figcaption>{labels[role]}</figcaption></figure>')
        times = "".join('<td>'+number(s["times"][r],1000,3)+'</td>' for r in ROLES)
        scores.append(f'<tr><th><a href="#{name}">{title}</a></th>{times}<td>{esc(s["state"])}</td></tr>')
        measures = []
        for n, row in enumerate(s["rows"] or [dict(seed=None,order=[],values={})], 1):
            for role in ROLES:
                v = row["values"].get(role, {})
                linear = v.get("linear") or {}
                metrics = [v.get(k) for k in ("first","warm","process")] + [linear.get(k) for k in ("noise_pct","bias_pct","worst_pct")]
                status = "该接口不支持" if role == "main" and s["blocked"] else s["state"]
                csvdata.append([title,s["size"],s["frame"],n if row["seed"] is not None else None,
                                row["seed"]," / ".join(row["order"]),role,s["cap"],
                                "未知" if v.get("spp") is None else json.dumps(v["spp"]),
                                *metrics,status,s["notes"]])
                if v:
                    measures.append(f'<tr><th>{n} · {row["seed"]} · {labels[role]}</th>'+''.join(f'<td>{number(x)}</td>' for x in metrics)+'</tr>')
        data = ""
        if measures:
            data = '<details><summary>逐轮数据</summary><div class="rail"><table><thead><tr><th>轮次 · 种子 · 版本</th><th>首帧 ms</th><th>热帧 ms</th><th>进程 ms</th><th>噪声 %</th><th>能量 %</th><th>通道最大 %</th></tr></thead><tbody>'+''.join(measures)+'</tbody></table></div></details>'
        dims = f'--x:{s["focus"][0]};--y:{s["focus"][1]}'
        html_fragments.append(f'<section id="{name}" style="{dims}">'+opening+'<div class="strip">'+''.join(figures)+'</div><div class="tools"><button>放大至 200%</button><span>移动指针，同步看细节</span></div><p>'+esc(s["notes"])+'</p>'+data+'</section>')
        s.pop("images")
        details.append(s)
    for key,label in (("zoom","镜头推拉"),("focus","拉焦")):
        entry = notes.get(key, {})
        path = work / entry.get("path", key) / "review.png"
        pic = ""
        if path.exists():
            if not (out / (key+".png")).exists():
                os.link(path, out / (key+".png"))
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
