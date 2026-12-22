#!/usr/bin/env python3
"""Read-only supplement to one R27b SCORES.json. Python 3.9+, standard library."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

R27B = "bf8b8255d120fdc58d7868630535fa0b204eac53"
TRIAL = "f02b14e3bd99e0d7b3a633624a431170220c081a"
SUITE = "e9d1fcb361b64dacab0e918a1d79e2222ddf082672c7950b04435b1adaa3a2af"
BINARY = "c0ee1b4da7f4c8f5f04ac4b50f8888eff20230badca3c6a196c22a038325f5ec"
SAMPLED = list(range(0, 181, 10))
# Immutable projection of the frozen suite. Group, frames, seeds, cap, job digest.
PLAN = {
    'phone_dark': ('development', 1, [365, 2027, 7919], 256, '7fe030355a3ada5492eb70bb1e6d04fc927f482e42e4b1995871a2a9a6e67d39'),
    'perfume_glass': ('development', 1, [73, 389, 607], 4096, '3dcf223c28256618c714b2739460420bf2676945e1e8e15e0591f1fb34ed2448'),
    'speaker_light': ('development', 1, [365, 2027, 7919, 1709, 8867, 3209], 32, '7b53d2eefc8557b0f1388ed46e60eb67de700a0bd32653bc1a8ccbe919760333'),
    'classroom': ('development', 1, [17431, 7927], 32, '32071c4cad806fc5115b0db9841ef694238fd13c572e566d67fd22f0a4bf95b0'),
    'monster': ('development', 1, [17431, 7927], 32, '7489e578d66628f8c735cf32d387cbe52a14d966f5687bc77b6f0d71c5529b28'),
    'spring': ('development', 1, [17431, 7927], 32, '576c7c39f342df0658513902b8ca419afad3895a7f5a5c99b380cd1d6c486d4f'),
    'junk-shop': ('development', 1, [17431, 7927], 32, '6e786bdbf060211bd63d3eb58436e120a50c04e05d172bac5837032929a3ae1a'),
    'lone-monk': ('development', 1, [17431, 7927], 32, 'eed940805717457820915c2964b81aff3b2496099b34e13e819c870aa4f2f620'),
    'barcelona-pavilion': ('development', 1, [17431, 7927], 32, '63377691e4aaea2d8d2d9d259c432b24e0a1dd189b6c19df49fc7f68c6716006'),
    'racing-car': ('development', 1, [17431, 7927], 32, '6137791bbf705e48e7d15e74b4d9418f111f07d8d044ef1bb4b31f003a38c30a'),
    'scanlands': ('development', 1, [17431, 7927], 32, 'd2b6e56521913bbeff4d4f024b69e584d477c5300a57a99ade422802f3bba5d0'),
    'volume': ('development', 1, [42, 17431, 7927], 1024, 'c3287a070e25cf3055ba1e7b08d8fdd703d5aabf232c9114a0c041c4b168bc06'),
    'water': ('development', 1, [171, 353, 7919], 8192, '06c6da5d4de2fc2adca3a8ed5cefb7f47a2e86cff6b0a8835a7f16620c035d07'),
    'film': ('development', 181, [0], 96, '1d253b2858d1252ba10418bf38c4f5da3bc65926441a78270efc814dbbd4fd6d'),
    'gaku': ('holdout', 1, [17431, 7927], 32, 'cad79a3d91af91d94380aabf9209f13fd3269203b628b9dd198b5eb7a42025f2'),
    'red-autumn-forest': ('holdout', 1, [17431, 7927], 32, '8ffdbc000d41779ad7343cbac763a8d6d84cd29c2d6ce919d1efde26f88e0646'),
    'white-lands': ('holdout', 1, [17431, 7927], 32, '9773b56a439c1577b358a075e6dbf65d5ff0cc8a07d4a8842720dceb401c5959'),
    'overgrown': ('holdout', 1, [17431, 7927], 32, 'cf2f0954dbdc09519e9e4ccd566a947ce244f68d32a6ba3eb4888b558f6fc5e8'),
}
LABEL = "同噪声折算倍数（估算，非实测）"
HEADERS = ["场景", "原判定", "线性", "细节双门", "原认证倍数", "热帧比（诊断）", LABEL, "原原因及核验备注"]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checksum(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def measurements(folder):
    return checksum({str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(folder.glob("[0-9][0-9][0-9]/*.json"))})


def positive(value):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0, "输入须为有限正数")
    return value


def paired_estimates(records, frames, seeds, sampled):
    """One estimate per seed. Unscored video frames still contribute their clocks."""
    require(set(records) == {(fr, seed) for fr in range(frames) for seed in seeds}, "配对不全")
    results = []
    for seed in seeds:
        hot, rms = {}, {}
        for side in ("neo", "cycles"):
            hot[side] = positive(math.fsum(positive(records[f, seed][side + "_ms"]) for f in range(frames)))
            squared = [positive(records[f, seed][side]["noise_pct"]) ** 2 for f in sampled]
            rms[side] = positive(math.sqrt(math.fsum(squared) / len(squared)))
        raw = positive(hot["cycles"] / hot["neo"])
        value = positive(raw * (rms["cycles"] / rms["neo"]) ** 2)
        results.append(dict(seed=seed, hot_ms=hot, noise_pct=rms, hot_ratio=raw, estimate=value))
    return results, positive(statistics.median(r["estimate"] for r in results))


def check_pair(root, name, frame, seed, sampled, registration):
    key = f"{name}-{frame:03d}-pair{seed}"
    record = load(root / name / f"{frame:03d}" / f"seed-{seed}.json")
    require(record["ticket"] == key and record["frame"] == frame and record["seed"] == seed
            and record["fresh"] is True and record["timing_only"] is (frame not in sampled), "种子票不匹配")
    lease = load(root / "tickets" / key / "lease.json")
    require(lease["ticket"] == key and lease["registration"] == registration and lease["valid"] is True
            and 0 < lease["held"] < 570 and not any(lease[k] for k in ("competitors", "device", "events")),
            f"无效计时票 {key}")
    peak = lease.get("observed_command_ms")
    require(peak is None or 0 < peak < 100, f"计时票命令超限 {key}")
    cmds = lease["commands"]
    require([c["log"] for c in cmds] in (["cycles.log", "post.log"], ["cycles.log", "native.log"])
            and all(c["rc"] == 0 and lease["take"] <= c["start"] <= c["end"] <= lease["end"]
                    and all(c["flags"][flag] == "0" for flag in ("NB_STILL_EXACT_GUIDES", "HB_STILL_EXACT_GUIDES"))
                    for c in cmds), f"计时命令异常 {key}")
    for side in ("cycles", "neo"):
        times = record[side + "_frames"]
        require(len(times) == 3 and all(positive(t) for t in times)
                and statistics.median(times[1:]) == record[side + "_ms"], f"热帧计时不符 {key}")
    require(0 < record["max_command_ms"] < 100, "命令超限")
    if frame in sampled:
        require(record["reference_ok"] is True, "参考未收敛")
    return record


def diagnose(root, row, identity, registration):
    name = row["scene"]
    group, frames, seeds, cap, job = PLAN[name]
    sampled = SAMPLED if frames > 1 else [0]
    folder = root / name
    binding = load(folder / "input.json")
    require(binding["run"] == identity and binding["job"] == job and group == row["group"]
            and cap == row["timed_cap"], "场景或版本不符")
    require(load(folder / "done.json")["measurements"] == measurements(folder), "逐种子记录缺失或变动")
    require(row["timed_frames"] == frames and row["pairs"] == frames * len(seeds)
            and row["quality_frames"] == sampled and row["quality_pairs"] == len(sampled) * len(seeds),
            "采样帧或种子不全")
    require(row["ref_failed"] == 0, "参考未收敛")
    pairs = {}
    for f in range(frames):
        ref = load(folder / f"{f:03d}" / "reference.json") if f in sampled else None
        for seed in seeds:
            record = check_pair(root, name, f, seed, sampled, registration)
            if f in sampled:
                require(ref["psnr"]["full"]["above_floor"] is True
                        and record["sha256"][2] == ref["sha256"], "参考未收敛或不一致")
            pairs[f, seed] = record
    # Standalone source replays have no clocks in the pair. Record anomalies separately.
    replays = {r["ticket"] + "-source" for r in pairs.values()}
    violations = row["budget"]["violations"]
    require(all(v["ticket"] in replays for v in violations), "计时或其他关联票超限")
    scored = [r for (f, _), r in pairs.items() if f in sampled]
    crops = [c for r in scored for c in r["crops"]]
    require(row["linear"] == sum(r["linear"] for r in scored) and row["boxes"] == len(crops)
            and row["joint"] == sum(c["passed"] for c in crops), "原表通过数不符")
    for side in ("cycles", "neo"):
        field = side + "_ms"
        reported = positive(row[side + "_hot"])
        total = sum(statistics.median(pairs[f, seed][field] for seed in seeds) for f in range(frames))
        require(total == reported, "热帧汇总不匹配")
    details, estimate = paired_estimates(pairs, frames, seeds, sampled)
    return dict(estimate=estimate, hot_ratio=positive(row["cycles_hot"] / row["neo_hot"]),
                per_seed=details, replay_violations=len(violations))


def build(path, trial=False):
    payload = path.read_bytes()
    doc = json.loads(payload)
    root = path.parent
    require((root / "run.json").is_file(),
            "SCORES.json 只含汇总值。请指向包含 run.json、场景子目录和 tickets 的原始运行目录。")
    run = load(root / "run.json")
    revision = TRIAL if trial else R27B
    require(doc["revision"] == run["revision"] == run["freeze"] == revision,
            "冻结号不符，R27 试跑须显式加 --trial")
    require(run["suite"] == SUITE and run["binaries"]["examples/instanced"] == BINARY,
            "清单或二进制不符")
    require(all(doc[k] == run[k] for k in ("host", "mode", "phone_check", "cycles_protocol")), "混用运行目录")
    reg = run["registration"]
    station = checksum(reg)
    require(reg["host"] == run["host"] and reg["revision"] == revision and reg["role"] == "timing"
            and run["phone_check"]["registration"] == station and run["film_quality_frames"] == SAMPLED,
            "登记、Phone 凭据或短片抽帧不符")
    names = [r["scene"] for r in doc["scenes"]]
    require(len(names) == len(set(names)) and set(names) <= PLAN.keys(), "场景重复或不在清单内")
    out = dict(label="R27 试跑 · 仅验证脚本" if trial else "R27b 补充诊断",
               metric=LABEL, revision=revision, mode=run["mode"], machine=run["host"]["machine"],
               scores_sha256=hashlib.sha256(payload).hexdigest(), scenes=[])
    for row in doc["scenes"]:
        result = {k: row[k] for k in ("scene", "group", "reason", "ratio", "quality")}
        result.update({k: row.get(k) for k in ("linear", "quality_pairs", "joint", "boxes")})
        result.update(estimate=None, hot_ratio=None, note="")
        if row.get("pairs"):
            try:
                result.update(diagnose(root, row, checksum(run), station))
                if result["replay_violations"]:
                    result["note"] = f"独立源码复核超限 {result['replay_violations']} 次，仅列计时诊断"
            except (OSError, KeyError, IndexError, TypeError, ArithmeticError, ValueError) as e:
                result["note"] = f"不折算 · {e}"
        else:
            result["note"] = "无成套计时"
        if row["scene"] == "film":
            result["note"] += " 画质按 19 帧抽样验收"
        out["scenes"].append(result)
    return out


def render(doc, fmt):
    if fmt == "json":
        print(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False))
        return
    def mult(x):
        return "—" if x is None else f"{x:.3f}×"

    writer = csv.writer(sys.stdout)
    if fmt == "csv":
        writer.writerow(["数据", "冻结号", "机器", *HEADERS])
    else:
        print(f"# {doc['label']} · {doc['revision'][:8]} · {doc['machine'][:12]}\n")
        print("折算按逐种子配对结果取中位数，仅供诊断。未过项保留原判定，不计入认证。\n")
        print("| " + " | ".join(HEADERS) + " |")
        print("|" + "---|" * len(HEADERS))
    for r in doc["scenes"]:
        def fraction(k, n):
            return "—" if not r[n] else f"{r[k]}/{r[n]}"

        status = "通过" if r["quality"] else ("未过" if r["quality_pairs"] else "无分")
        cols = [r["scene"], status, fraction("linear", "quality_pairs"),
                fraction("joint", "boxes"), mult(r["ratio"]), mult(r["hot_ratio"]), mult(r["estimate"]),
                " · ".join(v.strip() for v in (r["reason"], r["note"]) if v.strip())]
        if fmt == "csv":
            writer.writerow([doc["label"], doc["revision"], doc["machine"], *cols])
        else:
            print("| " + " | ".join(c.replace("|", r"\|").replace("\n", " ") for c in cols) + " |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, help="完整运行目录内的 SCORES.json")
    parser.add_argument("--trial", action="store_true", help="仅允许 R27 试跑")
    parser.add_argument("--format", choices=("markdown", "csv", "json"), default="markdown")
    args = parser.parse_args()
    try:
        render(build(args.scores, args.trial), args.format)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
