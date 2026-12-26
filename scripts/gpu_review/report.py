"""Build a local inspection page from one Studio batch. Original PNGs only."""
import argparse
import csv
import hashlib
import html
import json
import math
import os
import re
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
STATES = {"stopped": "未通过 · 已中止", "incomplete": "未完成", "diagnostic": "仅诊断", "blocked": "无法测量",
          "visual_only": "仅图像诊断"}
BLOCKED = "该接口不支持本次自适应与引导降噪组合"
# Same original evidence as production_visual.py. The report reader requires only Pillow.
CLASSROOM_INCIDENT = "1986ce7853409853a2f62c53f8b94a4fe4b616aa497e5265969265da5a45a39d"
CLASSROOM_PACKAGE = "ad0b976109a1b6d58cdd0ccf7b02b1c9cefa131d22f3e48fe488f68f64b48c38"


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


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def checked_file(path, expected):
    if path.resolve() != path or not path.is_file() or not expected or sha256(path) != expected:
        raise ValueError(f"changed Classroom evidence: {path.name}")


def classroom_lease(source, label, tag):
    folder = source / "tickets" / label
    path = folder / "lease.json"
    if not path.is_file() or path.resolve() != path:
        raise ValueError("missing Classroom lease")
    lease = load(path)
    if lease["ticket"] != label or lease["limit_s"] != 570 or len(lease["commands"]) > 1:
        raise ValueError("unexpected Classroom ticket")
    if not lease["commands"]:
        if lease["valid"] or lease.get("error") != "busy before first command":
            raise ValueError("missing Classroom command")
        return lease, None
    cmd, = lease["commands"]
    if cmd["log"] != tag + ".log":
        raise ValueError("wrong Classroom worker")
    checked_file(folder / cmd["log"], lease["files"].get(cmd["log"]))
    if lease["valid"] and (cmd["rc"] != 0 or lease["device"] or lease["events"] or lease["competitors"]
                           or lease.get("watchdog") or not 0 < lease["held"] < 570):
        raise ValueError("inconsistent Classroom worker exit")
    return lease, cmd


def classroom_visual(work, source, target, doc):
    """Normalize the one-off production triplet, never read its clocks as benchmark samples."""
    prior = work / "classroom-full"
    package = work / "package-fea703ff/checks.json"
    checked_file(package, CLASSROOM_PACKAGE)
    ci = load(package)
    pins = doc["contested_sha256"]
    if hashlib.sha256(json.dumps(pins, sort_keys=True, allow_nan=False).encode()).hexdigest() != CLASSROOM_INCIDENT:
        raise ValueError("unrecognized Classroom incident")
    for name, sha in pins.items():
        checked_file(prior / name, sha)
    old = load(prior / "summary.json")
    arms = doc["arms"]
    same = ("scene", "cap", "source", "inputs", "target", "saved_camera", "reference", "binaries",
            "blender_sha256", "oidn_sha256")
    if (source != work / "classroom-visual" or doc["scene"] != "classroom" or doc["target"] != target
            or doc["visual_only"] is not True or doc["timing_valid"] is not False
            or doc["status"] not in ("stopped", "visual_only") or "rounds" in doc or "rows" in doc
            or any(doc[k] != old[k] for k in same) or ci["status"] != "package_verified"
            or doc["revisions"] != ci["revisions"] or not arms or set(arms) != set(ROLES[:len(arms)])
            or doc["binaries"] != {role: ci["files"][role + "/production"] for role in ROLES[1:]}):
        raise ValueError("wrong Classroom visual scene, build or role")
    seed, = target["seeds"]
    cy = arms["cycles"]
    if (cy["status"] != "visual_only" or cy["timing_valid"] is not False
            or any(cy[ext + "_sha256"] != pins["round-1/cycles/frame." + ext] for ext in ("png", "rgb"))):
        raise ValueError("wrong original Classroom film")
    arms = {k: arms[k] for k in ROLES if k in arms}
    arms["cycles"] = dict(cy, ticket="classroom-000-1-cycles", reason="ffmpeg contention")
    if len(arms) > 1:
        export, _ = classroom_lease(source, "classroom-000-export", "export")
        captured = doc["capture"]["sha256"]
        checked_file(source / "scene.json", captured["scene.json"])
        # The temporary export folder changes. Rebase only the HDR path,
        # exactly as production_visual.verify_capture did before the run.
        before, after = prior / "scene.json", source / "scene.json"
        old_hdr, new_hdr = (json.dumps(load(p)["environment"]["hdri_path"]).encode() for p in (before, after))
        raw = after.read_bytes()
        if (not export["valid"] or doc["capture"]["saved_view"] != old["capture"]["saved_view"]
                or raw.count(new_hdr) != 1 or raw.replace(new_hdr, old_hdr) != before.read_bytes()
                or {**captured, "scene.json": doc["rebased_scene_sha256"]} != old["capture"]["sha256"]):
            raise ValueError("changed Classroom capture")
    finished = True
    for role in ROLES[1:]:
        label = f"classroom-000-1-{role}"
        if role not in arms:
            if (source / "tickets" / label).exists():
                raise ValueError("unreported Classroom attempt")
            finished = False
            continue
        arm = arms[role]
        if (not finished or arm["ticket"] != label or arm["timing_valid"] is not False
                or arm["status"] not in ("incomplete", "visual_only")):
            raise ValueError("unexpected Classroom arm")
        lease, cmd = classroom_lease(source, label, role)
        if cmd:
            program, request = cmd["argv"]
            expected = dict(name="classroom", out=arm["request"]["out"], tag=role + "-1", height=target["res"][1],
                            profile="scene", capture_linear=True, spp=96, seed=seed, ref=False, runs=1, chunks=1)
            if (Path(program).parts[-4:] != (ci["run"], "metal-pair", role, "production")
                    or json.loads(request) != expected or arm["request"] != expected):
                raise ValueError("wrong Classroom production binary or request")
            pair = HERE.parents[2] / "neo-gpu-integration/.integrate" / ci["run"] / "metal-pair"
            if pair.is_dir():
                if Path(program) != pair / role / "production":
                    raise ValueError("different Classroom production path")
                checked_file(pair / role / "production", doc["binaries"][role])
        finished = arm["status"] == "visual_only"
        if finished:
            if not lease["valid"] or not arm.get("preview_sha256"):
                raise ValueError("unverified Classroom production arm")
            checked_file(source / "round-1" / role / "frame.rgb", arm["rgb_sha256"])
    if doc["status"] == "visual_only" or any(a.get("png_sha256") for k, a in arms.items() if k != "cycles"):
        display, _ = classroom_lease(source, "classroom-000-1-display", "display")
        if (not finished or not display["valid"]
                or (doc["status"] == "visual_only" and not all(a.get("png_sha256") for a in arms.values()))):
            raise ValueError("unverified Classroom display")
    return dict(doc, rounds=[dict(seed=seed, order=list(arms), arms=arms)])


def ticket_evidence(work, source, scene, role, arm, doc):
    """Keep failed tickets out of scores even if a worker finished writing a PNG."""
    ticket = arm.get("ticket")
    record = {}
    if role == "cycles" and arm.get("timing_valid") is False:
        record["reason"] = ("外部 ffmpeg 干扰，计时无效" if arm.get("reason") == "ffmpeg contention"
                            else "未通过计时检查")
        if doc.get("visual_only"):
            source = work / ("classroom-full" if scene == "classroom" else scene)
    if not ticket:
        return record
    path = source / "tickets" / ticket / "lease.json"
    if not path.is_file():
        return dict(record, reason="未找到运行票据")
    if path.resolve() != path:
        raise ValueError("unexpected lease link")
    expected = doc.get("contested_sha256", {}).get(str(path.relative_to(source)))
    if expected and sha256(path) != expected:
        raise ValueError("changed original Cycles ticket")
    lease = load(path)
    if lease.get("ticket") != ticket:
        raise ValueError("wrong lease identity")
    record["receipt"] = "work/" + str(path.relative_to(work))
    if lease.get("watchdog") and not lease.get("events"):
        record["reason"] = f'整票超时，持锁 {lease["held"]:.2f} 秒，已预留退出时间'
    elif lease.get("device") or lease.get("events"):
        record["reason"] = "设备报错，已停止"
    elif lease.get("competitors"):
        kinds = {p for _, p in lease["competitors"]}
        record["reason"] = "外部 ffmpeg 干扰，计时无效" if kinds == {"ffmpeg"} else "外部作业干扰，计时无效"
    elif lease.get("valid") is not True:
        record.setdefault("reason", "运行票据未通过检查")
    # A worker can stop at the command limit before the OS reports a GPU event.
    if lease.get("valid") is not True:
        for name, expected in lease.get("files", {}).items():
            if name not in ("post.log", "main.log", "candidate.log", "native.log"):
                continue
            log = path.parent / name
            if not log.is_file() or log.is_symlink() or sha256(log) != expected:
                continue
            if role == "cycles" or (name == "main.log" and role != "main") or (
                    name == "candidate.log" and role != "candidate"):
                # Product workers share a lease. The budget failure of one
                # renderer invalidates its siblings' clocks, not their images.
                if not (lease.get("competitors") or lease.get("events") or lease.get("watchdog")):
                    record["reason"] = "同票其他渲染任务未通过，计时无效"
                continue
            text = log.read_text(errors="replace")
            record["log"] = "work/" + str(log.relative_to(work))
            hit = re.search(r"^NB_REVIEW_LIMIT ms=(\d+(?:\.\d+)?)\b", text, re.M)
            if hit and float(hit[1]) >= 100:
                record["reason"] = f"单条 Metal 命令 {float(hit[1]):,.2f} ms，达到 100 ms 限值，已停止"
                break
            tile = re.search(r"Metal trace tile (\d+) out of budget ([\d.]+) ms", text)
            if tile and float(tile[2]) > 20:
                record["reason"] = f"追踪块 {tile[1]} 用时 {float(tile[2]):.2f} ms，超过 20 ms 限值，已停止"
                break
            texture = re.search(r"texture command out of budget (\d+(?:\.\d+)?) ms", text)
            if texture and float(texture[1]) > 12:
                record["reason"] = f"纹理命令 {float(texture[1]):.2f} ms，超过 12 ms 限值，已停止"
                break
    return record


def product_visual(work, source, scene, doc, row, role):
    """Bind an untimed converted film to its original lease and seed."""
    prior = role in doc["prior_roles"]
    seed = row["seed"]
    root = directory(work, scene, {"path": doc["original"]}) if prior else source
    ticket = f"{scene}-000-{seed}" if prior else f"{scene}-000-visual-{seed}-{role}"
    path = root / "tickets" / ticket
    if row["tickets"].get(role) != str(path.relative_to(work)):
        raise ValueError("mismatched visual ticket")
    proof = ticket_evidence(work, root, scene, role, dict(ticket=ticket), doc)
    expected = (doc["original_sha256"]["leases"][str(seed)] if prior
                else doc.get("leases", {}).get(ticket, {}).get("sha256"))
    if not expected or not (path / "lease.json").is_file():
        return proof, {}
    if expected != sha256(path / "lease.json"):
        raise ValueError("changed visual lease")
    if role not in row["png_sha256"]:
        return proof, {}
    result = dict(linear=row["linear"].get(role), display_psnr_db=row["display_psnr_db"][role],
                  controls=evidence(row["receipts"][role]), prior=prior)
    if result["linear"] and not doc["reference"].get("linear_sha256"):
        raise ValueError("visual metrics without a linear reference")
    return proof, result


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
            sha = sha256(path)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            result = {"problem": "图像损坏或尺寸不符"}
            continue
        if expected is not None and expected != sha:
            result = {"problem": "图像哈希不符"}
            continue
        confirmed = verified and expected is not None
        result.update(source=str(path.relative_to(source)), sha256=sha, verified=confirmed,
                      caption=caption if confirmed else "未通过对照检查，仅诊断 · " + caption)
        return result
    return result


def selected_films(source, scene, doc, target, notes, meta):
    projects = scene not in PRODUCT_CAPS
    samples = doc.get("rounds" if projects else "rows", [])
    seeds = target["seeds"]
    index = notes.get("round", 1)
    if type(index) is not int or index < 1 or index > (2 if projects else len(seeds)):
        raise ValueError(f"{scene}: invalid round")
    if scene == "classroom" and doc.get("visual_only") and index != 1:
        raise ValueError("Classroom visual pass only covers the first round")
    seed = notes.get("seed", seeds[0 if projects else index-1])
    if type(seed) is not int or seed not in seeds:
        raise ValueError(f"{scene}: unregistered seed")
    if not projects:
        if "round" in notes and seeds[index-1] != seed:
            raise ValueError(f"{scene}: conflicting round and seed")
        index = seeds.index(seed) + 1
        if doc.get("visual_only") and index != 1:
            raise ValueError(f"{scene}: visual pass only covers the first seed")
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
            if scene == "classroom" and doc.get("visual_only"):
                options = []
                if saved:
                    options.append((dest / "frame.png", saved, role != "cycles",
                                    view + (" · Cycles 原票末帧" if role == "cycles" else " · 补拍单帧")))
                if arm.get("status") == "visual_only" and arm.get("preview_sha256"):
                    options.append((dest / "first-AgX.png", arm["preview_sha256"], False, "原生 AgX，视图未对齐"))
                img = film(source, options, target["res"])
                if role == "cycles" and "source" not in img:
                    prior = source.parent / "classroom-full"
                    img = film(prior, [(prior / "round-1/cycles/frame.png", saved, False,
                                        view + " · Cycles 原票末帧")], target["res"])
                    img["from_original"] = True
                meta["images"][role] = img
                continue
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
            if doc.get("visual_only") and row:
                valid = bool(meta["rows"][index-1].get("visual", {}).get(role))
                caption = " · 原票末帧" if role in doc["prior_roles"] else " · 补拍单帧"
            else:
                caption = " · 末帧"
            options = [(folder / (role+".png"), row.get("png_sha256", {}).get(role), valid, view + caption)]
            if role != "cycles":
                dest = folder / ("main" if role == "main" else f"embedded-{seed}")
                options.append((dest / f"{scene}_{doc['cap']}spp.png", None, False, "原生 AgX 末帧，视图未对齐"))
        meta["images"][role] = film(source, options, target["res"])
    if not row and any(meta["images"].values()):
        meta["rows"].append(dict(seed=seed, order=[], values={},
                                 status={role: "incomplete" for role in ROLES}))


def annotate_images(work, scene, doc, notes, meta):
    index = meta["shown_round"]
    row = meta["rows"][index-1] if index <= len(meta["rows"]) else {}
    meta["missing"] = {}
    for role in ROLES:
        image = meta["images"].get(role, {})
        report = row.get("evidence", {}).get(role, {})
        if "source" in image:
            image["origin"] = f'{meta["directory"]}/{image["source"]}'
            if role == "cycles" and doc.get("visual_only"):
                # A candidate-only diagnostic copied the contested original.
                # Only attribute the earlier file when the pinned digest agrees.
                path = work / ("classroom-full" if scene == "classroom" else scene) / image["source"]
                expected = doc.get("contested_sha256", {}).get(image["source"])
                if (path.is_file() and path.resolve() == path and expected == image["sha256"]
                        and sha256(path) == expected):
                    image["original"] = "work/" + str(path.relative_to(work))
                    if image.get("from_original"):
                        image["origin"] = image["original"]
            if report.get("reason"):
                image["caption"] += " · " + report["reason"]
            elif image["verified"] and (doc.get("visual_only") or doc.get("status") in ("stopped", "incomplete")):
                image["caption"] += " · 单项已完成，仅诊断"
            continue
        reason = image.get("problem") or report.get("reason") or notes.get("missing", {}).get(role)
        if role == "main" and meta["blocked"]:
            reason = BLOCKED
        if not reason and doc.get("status") in ("incomplete", "stopped"):
            if row.get("status", {}).get(role) == "unmeasured":
                reason = "前序步骤中止，本轮未启动" if doc.get("error") else "本轮尚无执行记录"
            elif "worker failed export.log" in doc.get("error", ""):
                reason = "场景导出失败，未启动渲染"
            elif "busy before first command" in doc.get("error", ""):
                reason = "外部作业占用，未启动渲染"
            else:
                reason = "本轮未完成，未取得可用图像"
        meta["missing"][role] = reason or "无本轮成片"


def describe(folder, scene, title, target, notes):
    folder = folder.resolve()
    source = directory(folder, scene, notes)
    if (source / "summary.json").is_symlink():
        raise ValueError(f"{scene}: unexpected summary link")
    doc = load(source / "summary.json")
    if doc and ("arms" in doc or source == folder / "classroom-visual"):
        if scene != "classroom":
            raise ValueError("unexpected production visual summary")
        try:
            doc = classroom_visual(folder, source, target, doc)
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError("incomplete Classroom visual record") from exc
    check_registration(scene, target, doc, source)
    state = STATES.get(doc.get("status"), "未测")
    if notes.get("state") and notes["state"] != state and not (doc and notes["state"] == "未测"):
        state = (state+" · " if doc.get("status") in STATES else "") + notes["state"]
    metadata = {"scene": scene, "name": title, "size": " × ".join(map(str, target["res"])),
                "frame": target["frame"], "notes": notes.get("notes", ""),
                "state": state, "status": doc.get("status"), "cap": doc.get("cap"), "images": {},
                "directory": "work/" + str(source.relative_to(folder)), "visual_only": doc.get("visual_only", False),
                "rows": [], "extra": notes.get("extra", ""), "focus": notes.get("focus", [.5, .5]),
                "blocked": doc.get("main", {}).get("status") == "blocked",
                "reference": evidence(doc.get("reference")), "target": target}
    projects = "rounds" in doc
    samples = doc.get("rounds" if projects else "rows", [])
    for row in samples:
        entry = {"seed": row["seed"], "order": row["order"], "values": {},
                 "status": {}, "evidence": {},
                 "gates": evidence(row.get("gates")), "linear_pass": row.get("linear_pass"),
                 "quality": row.get("quality"), "display_ms": row.get("display_ms", row.get("process_ms", {}).get("display"))}
        for role in ROLES:
            if role == "main" and metadata["blocked"]:
                entry["status"][role] = "blocked"
                continue
            if projects:
                arm = row["arms"].get(role, {})
                entry["status"][role] = arm.get("status", "unmeasured")
                proof = entry["evidence"][role] = ticket_evidence(folder, source, scene, role, arm, doc)
                if scene == "classroom" and doc.get("visual_only") and arm.get("status") == "visual_only":
                    entry["status"][role] = "visual"
                    continue
                if proof.get("reason") or arm.get("timing_valid") is False:
                    entry["status"][role] = "incomplete"
                    continue
                if arm.get("status") != "measured":
                    continue
                entry["values"][role] = dict(first=arm["first_ms"], warm=arm["warm_ms"],
                                             process=arm["process_ms"], linear=arm.get("linear"),
                                             spp=arm["controls"].get("actual_mean_spp"),
                                             frames_ms=arm["raw_ms"], controls=evidence(arm["controls"]))
            elif doc.get("visual_only"):
                entry["status"][role] = "unmeasured"
                if role in row["order"]:
                    proof, visual = product_visual(folder, source, scene, doc, row, role)
                    entry["evidence"][role] = proof
                    entry["status"][role] = "visual" if visual else "incomplete"
                    if visual:
                        entry.setdefault("visual", {})[role] = visual
                continue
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
    annotate_images(folder, scene, doc, notes, metadata)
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
                "状态", "说明", "本页图像", "原图来源", "图像 SHA-256", "下载文件", "票据", "日志", "缺图或未通过原因",
                "显示域 PSNR dB"]]
    for index, (name, title) in enumerate(NAMES.items()):
        target = targets[name]
        s = describe(work, name, title, target, notes.get(name, {}))
        source = directory(work, name, notes.get(name, {}))
        selection = ""
        if any(s["images"].values()):
            selection = f'　·　第 {s["shown_round"]} 轮　种子 {s["shown_seed"]}'
        opening = f'<div class="title"><h2><span>{index+1:02}</span> {title}</h2><small>{s["size"]}　F{s["frame"]}{selection}　·　{esc(s["state"])}</small></div>'
        figures = []
        shown = s["rows"][s["shown_round"]-1] if s["shown_round"] <= len(s["rows"]) else {}
        for role in ROLES:
            img = s["images"].get(role, {})
            caption = labels[role]
            if "source" in img:
                filename = name + "-" + role + ".png"
                base = work / "classroom-full" if img.get("from_original") else source
                link_image(base / img["source"], out / filename)
                img["file"] = filename
                caption += " · " + esc(img["caption"])
                origin = esc(img.get("original", img["origin"]))
                caption += (f'<br><a href="{filename}" download>下载原图</a>　'
                            f'<small style="overflow-wrap:anywhere">{origin}</small>')
                body = f'<img decoding="async" loading="lazy" src="{filename}" alt="{title} {labels[role]}">'
            else:
                body = f'<div class="empty">{esc(s["missing"][role])}</div>'
                proof = shown.get("evidence", {}).get(role, {})
                if path := proof.get("log", proof.get("receipt")):
                    caption += f'<br><small style="overflow-wrap:anywhere">{esc(path)}</small>'
            figures.append(f'<figure><div class="frame">{body}</div><figcaption>{caption}</figcaption></figure>')
        times = "".join('<td>'+number(s["times"][r],1000,3)+'</td>' for r in ROLES)
        scores.append(f'<tr><th><a href="#{name}">{title}</a></th>{times}<td>{esc(s["state"])}</td></tr>')
        measures = []
        for n, row in enumerate(s["rows"] or [dict(seed=None,order=[],values={})], 1):
            for role in ROLES:
                v = row["values"].get(role, {})
                visual = row.get("visual", {}).get(role, {})
                linear = v.get("linear") or visual.get("linear") or {}
                spp = v.get("spp", visual.get("controls", {}).get("actual_mean_spp"))
                metrics = [v.get(k) for k in ("first","warm","process")] + [linear.get(k) for k in ("noise_pct","bias_pct","worst_pct")]
                psnr = visual.get("display_psnr_db")
                status = s["state"]
                if role == "main" and s["blocked"]:
                    status = "该接口不支持"
                elif row.get("status", {}).get(role) == "incomplete":
                    status = "未完成，未计时"
                elif row["seed"] is not None and not v:
                    status = "未测"
                proof = row.get("evidence", {}).get(role, {})
                img = s["images"].get(role, {}) if n == s["shown_round"] else {}
                missing = s["missing"].get(role) if n == s["shown_round"] else None
                if proof.get("reason"):
                    status = "未通过，计时无效"
                elif visual or row.get("status", {}).get(role) == "visual":
                    status = "仅图像诊断，未计时"
                elif v and (s["visual_only"] or s["status"] in ("stopped", "incomplete")):
                    status = "单项已完成，仅诊断"
                csvdata.append([title,s["size"],s["frame"],n if row["seed"] is not None else None,
                                row["seed"]," / ".join(row["order"]),role,s["cap"],
                                "未知" if spp is None else json.dumps(spp),
                                *metrics,status,s["notes"],img.get("caption", img.get("problem")),
                                img.get("original", img.get("origin")),img.get("sha256"),img.get("file"),
                                proof.get("receipt"),proof.get("log"),proof.get("reason") or missing,psnr])
                if v or visual:
                    measures.append(f'<tr><th>{n} · {row["seed"]} · {labels[role]}</th>'+''.join(f'<td>{number(x)}</td>' for x in [*metrics, psnr])+'</tr>')
        data = ""
        if measures:
            data = '<details><summary>逐轮数据</summary><div class="rail"><table><thead><tr><th>轮次 · 种子 · 版本</th><th>首帧 ms</th><th>热帧 ms</th><th>进程 ms</th><th>噪声 %</th><th>能量 %</th><th>通道最大 %</th><th>显示域 PSNR dB</th></tr></thead><tbody>'+''.join(measures)+'</tbody></table></div></details>'
        x, y = s["focus"]
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("invalid zoom center")
        dims = f'--x:{x};--y:{y}'
        if (s["visual_only"] or s["status"] in ("stopped", "incomplete")
                or any(img.get("verified") is False for img in s["images"].values())):
            opening += '<p>本组未通过完整对照检查。保留原图供诊断，不计算加速比。</p>'
        if s["visual_only"] and name in PRODUCT_CAPS:
            full = (s.get("reference") or {}).get("psnr", {}).get("full", {})
            if full.get("above_floor") is False:
                opening += (f'<p>两张独立参考图的 PSNR 为 {number(full["db"])} dB，未过 40 dB。'
                            '仅列显示域偏差，线性指标留空。请放大至 200% 检查细节。</p>')
        if any(r["values"] for r in s["rows"]) and any(set(r["values"]) != set(r["order"]) for r in s["rows"]):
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
