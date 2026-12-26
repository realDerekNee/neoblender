"""Offline BLAS command review. Never executes binaries or modifies evidence."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import re
from statistics import median

from client_deltas import intervals
from clients import identify

PARTS = {"monster": ("mask", "sheet"), "junk-shop": ("pipes", "gears", "stoplight")}
ORDER = "BRVRDRSRPRPRSRDRVRVRPRDRSRSRDRPRVR"
MODES = dict(B="首次分配全部资源", R="复用全部资源", V="重新分配顶点缓冲",
             D="重新分配加速结构", S="重新分配临时缓冲", P="重新分配加速结构和临时缓冲")
BUILD = re.compile(r"^BUILD i=(\d+) mode=([BRVDSP]) scratch=(\d+) start=(\d+) upload=(\d+) "
                   r"commit=(\d+) gpu_start=(\d+\.\d+) gpu_end=(\d+\.\d+) completed=(\d+) "
                   r"ms=([.\d]+) status=(\d+)$", re.M)
FIELDS = ("ticket scene label triangles state included reason index mode status limited duration_ms "
          "start_ns upload_ns commit_ns gpu_start_ns gpu_end_ns completed_ns queue_ms callback_ms "
          "external_overlap external_submissions_ms utilization_pct read_window_ms clock_anchor "
          "vertices_sha256 executable_sha256 export_sha256 source_sha256 lease_sha256 native_sha256 "
          "clients_sha256").split()


class Invalid(ValueError):
    pass


def check(ok, reason):
    if not ok:
        raise Invalid(reason)


def digest(path):
    check(not path.is_symlink() and path.is_file(), "文件缺失或链接")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data(path):
    return json.loads(path.read_bytes())


def ns(seconds):
    return int(Decimal(str(seconds)) * 10**9)


def stats(values):
    return f"{min(values):.3f} / {median(values):.3f} / {max(values):.3f}" if values else "—"


def origin(base, folder, result):
    src = folder / "source.json"
    result["source_sha256"] = digest(src)
    doc = data(src)
    scene, label = doc["scene"], doc["label"]
    check(scene in PARTS and label in PARTS[scene], "未知来源")
    result.update(scene=scene, label=label)
    if re.fullmatch(label + r"-(?:quiet|idle|busy|[a-z]|[0-9]{1,3})(?:-[0-9]{1,3})?", folder.name):
        result["ticket"] = folder.name
    where = base / scene
    export, packet = where / "export.json", where / (label + ".bin")
    check(not where.is_symlink() and digest(export) == doc["export"], "导出哈希不符")
    meta = data(export)
    if "tickets" in meta:
        # Export receipts and the original project are distinct evidence.
        name = scene + "-000-export0"
        record = where / "tickets" / name / "lease.json"
        check(digest(record) == meta["tickets"][name]["sha256"], "导出票据哈希不符")
        witness = data(record)
        check(witness["ticket"] == name and not witness["device"] and not witness["events"]
              and all(digest(record.with_name(k)) == witness["files"][k] for k in ("capture.log", "capture.json")),
              "导出记录不符")
    part = meta["parts"][label]
    check(meta["scene"] == scene and part["descriptors"] == doc["descriptors"]
          and digest(packet) == doc["vertices"] == part["sha256"], "网格或描述符不符")
    blocks = part["descriptors"]
    counts = [b["triangles"] for b in blocks]
    start = blocks[0]["start"]
    check(1 <= len(counts) <= 2 and min(counts) > 0 and sum(counts) <= 8192
          and packet.stat().st_size == 96*sum(counts) and 0 <= start <= meta["bytes"]-packet.stat().st_size
          and all(b["start"] == start + 96*sum(counts[:i]) for i, b in enumerate(blocks)), "网格范围不符")
    result.update(vertices_sha256=doc["vertices"], export_sha256=doc["export"], triangles=sum(counts))
    args = [str(packet), str(meta["bytes"]), str(start), str(counts[0]), str(counts[1] if len(counts) == 2 else 0)]
    return doc, args


def commands(log, cmd, args, result):
    worker, = re.findall(r"^WORKER pid=(\d+) uptime_ns=(\d+) realtime_ns=(\d+) length=(\d+) offset=(\d+)$", log, re.M)
    pid, t0, real, length, offset = map(int, worker)
    check(pid == cmd["pid"] and [str(length), str(offset)] == args[1:3], "工作进程或缓冲不符")
    check(ns(cmd["start"]) <= real <= ns(cmd["end"]), "工作进程时钟不符")
    registry, = re.findall(r"^NB_REVIEW_DEVICE rt=1 limit_ms=100 name=.+ registry=(\d+)$", log, re.M)
    result.update(t0=t0, offset_ns=real-t0, registry=int(registry))
    entries = BUILD.findall(log)
    check(len(entries) == log.count("BUILD i=") and len(entries) <= len(ORDER), "命令记录不完整")
    prior = t0
    for i, fields in enumerate(entries):
        index, mode, scratch, begin, upload, commit, first, last, callback, elapsed, status = fields
        cpu, copied, submit, done = map(int, (begin, upload, commit, callback))
        start, end = ns(first), ns(last)
        duration = float(elapsed)
        check(int(index) == i and mode == ORDER[i] and int(scratch) == (206144 if args[-1] == "0" else 112512),
              "命令顺序或临时缓冲不符")
        check(prior <= cpu <= copied <= submit <= start < end <= done and done-t0+real <= ns(cmd["end"])
              and abs((end-start)-duration*1e6) <= 2, "CPU 与 GPU 时钟不符")
        prior = done
        result["rows"].append(dict(index=i, mode=mode, status=int(status), duration_ms=duration,
                                   start_ns=cpu-t0, upload_ns=copied-t0, commit_ns=submit-t0,
                                   gpu_start_ns=start-t0, gpu_end_ns=end-t0, completed_ns=done-t0,
                                   queue_ms=(start-submit)/1e6, callback_ms=(done-end)/1e6,
                                   limited=duration >= 100, external_overlap="未知"))
    rows = result["rows"]
    limits = re.findall(r"^NB_REVIEW_LIMIT ms=([.\d]+) status=(\d+)$", log, re.M)
    counts = re.findall(r"^NB_REVIEW_COMMANDS count=(\d+) peak_ms=([.\d]+) submitted=(\d+)$", log, re.M)
    if limits:
        duration, status = limits[0]
        check(len(limits) == 1 and not counts and cmd["rc"] == 91, "守卫终止回执不符")
        result["state"] = "触限停止" if float(duration) >= 100 else "设备异常"
        check(rows and rows[-1]["status"] == int(status) and abs(rows[-1]["duration_ms"]-float(duration)) < .000002
              and rows[-1]["limited"] and not any(r["limited"] for r in rows[:-1]), "触限命令缺失或不符")
    else:
        check(cmd["rc"] == 0 and len(counts) == 1 and len(rows) == len(ORDER), "命令未完整返回")
        n, peak, submitted = counts[0]
        check(int(n) == int(submitted) == len(rows) and float(peak) < 100
              and abs(max(r["duration_ms"] for r in rows)-float(peak)) < .000002, "守卫计数或时长不符")
        result["state"] = "完成"
    check(all(r["status"] == 4 for r in rows), "Metal 未完成")


def category(row):
    # Never include free-form process names, registry IDs, paths or PIDs in the report.
    if row["name"] in ("WindowServer", "Finder"):
        return row["name"]
    return {"chrome": "Chrome", "desktop": "桌面", "swift": "Swift", "ffmpeg": "FFmpeg",
            "render": "其他渲染工具"}.get(row["group"], "其他")


def external(path, lease, cmd, result):
    result["clients_sha256"] = digest(path)
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    check(records[0]["kind"] == "start" and records[-1]["kind"] == "stop"
          and records[0]["pid"] == lease["pid"], "监测记录不完整")
    samples, events, worker_stamps = [], [], []
    before = None
    for rec in records:
        if rec["kind"] == "gap":
            before = None
        if rec["kind"] != "sample":
            continue
        identify(rec, cmd["pid"])
        check(rec["registry"] == result["registry"] and rec["pid"] == lease["pid"]
              and all(abs(rec[k]["time_ns"]-rec[k]["uptime_ns"]-result["offset_ns"]) < 5_000_000
                      for k in ("begin", "end")), "采样设备或时钟不符")
        samples.append(rec)
        if before is not None:
            for item in intervals(before, rec):
                if item["owner"] == "other":
                    events.append((len(samples)-1, item))
                elif item["pid"] == cmd["pid"]:
                    worker_stamps.extend(item["submissions_if_uptime_ns"])
        before = rec
    check(len(samples) == records[-1]["samples"] and not records[-1]["gaps"], "监测存在缺口")
    rows, t0 = result["rows"], result["t0"]
    anchored = any(r["commit_ns"] <= t-t0 <= r["completed_ns"] for t in worker_stamps for r in rows)
    first, last = rows[0]["gpu_start_ns"], rows[-1]["gpu_end_ns"]
    lo = max((i for i,s in enumerate(samples) if s["end"]["uptime_ns"]-t0 <= first), default=None)
    hi = next((i for i,s in enumerate(samples) if s["begin"]["uptime_ns"]-t0 >= last), None)
    check(lo is not None and hi is not None, "没有完整采样包络")
    selected = samples[lo:hi+1]
    loads = [r["utilization"] for r in selected]
    check(all(type(x) is int and 0 <= x <= 100 for x in loads), "设备负载缺失")
    counts = Counter()
    stamps = set()
    for i, item in events:
        if lo < i <= hi:
            name = category(item)
            if item["delta_gpu_raw"] is not None:
                counts[name] += item["delta_gpu_raw"]
            stamps.update((t-t0, name) for t in item["submissions_if_uptime_ns"])
    left = (selected[0]["begin"]["uptime_ns"]-t0)/1e6
    right = (selected[-1]["end"]["uptime_ns"]-t0)/1e6
    result.update(window=f"{left:.2f} 至 {right:.2f}", loads=stats(loads), anchor=anchored,
                  groups="、".join(f"{k} {n/1e6:.2f}" for k,n in counts.most_common() if n) or "—")
    for row in rows:
        a, b = row["gpu_start_ns"], row["gpu_end_ns"]
        found = sorted((t, name) for t, name in stamps if a <= t <= b)
        nearby = min(selected, key=lambda r: abs(r["begin"]["uptime_ns"]+r["end"]["uptime_ns"]-2*t0-a-b))
        row.update(external_overlap="有" if found else "未观测到",
                   external_submissions_ms=" | ".join(f"{name} +{(t-a)/1e6:.6f}" for t, name in found),
                   utilization_pct=nearby["utilization"], clock_anchor="已交叉核对" if anchored else "仅主机时钟",
                   read_window_ms="..".join(f"{(nearby[k]['uptime_ns']-t0)/1e6:.6f}" for k in ("begin", "end")))


def inspect(base, folder, seq):
    result = dict(ticket=f"T{seq:02}", state="未执行", included=False, reason="", rows=[])
    try:
        doc, args = origin(base, folder, result)
        paths = list((folder / "tickets").glob("*/lease.json"))
        if not paths:
            result["state"] = "缺票据" if list((folder / "tickets").glob("*/native.log")) else "未取得票据"
            return result
        lease_path, = paths
        result["lease_sha256"] = digest(lease_path)
        lease = data(lease_path)
        check(lease["ticket"] == lease_path.parent.name == "probe-" + doc["label"], "票据编号不符")
        if not lease["commands"]:
            check(not lease_path.with_name("native.log").exists(), "空票含执行记录")
            result["state"] = "排队遇忙" if lease.get("error") == "busy before first command" else "空票"
            return result
        result["state"] = "未核验"
        cmd, = lease["commands"]
        log = lease_path.with_name("native.log")
        result["native_sha256"] = digest(log)
        check(cmd["log"] == "native.log" and result["native_sha256"] == lease["files"]["native.log"], "命令日志哈希不符")
        tool = Path(cmd["argv"][0])
        check(tool.is_absolute() and tool.name.startswith("blas") and cmd["argv"][1:] == args
              and digest(tool) == doc["executable"], "二进制或参数不符")
        result["executable_sha256"] = doc["executable"]
        check(lease["limit_s"] == 570 and 0 < lease["held"] < 570
              and lease["take"] <= cmd["start"] < cmd["end"] <= lease["end"]
              and cmd["flags"]["NB_REVIEW_GUARD_MS"] == "100"
              and cmd["flags"]["NB_CORE_PACED"] == cmd["flags"]["NB_BENCH_STOP_ON_RESET"] == "1", "票据时钟或保护不符")
        commands(log.read_text(), cmd, args, result)
        check(not lease["device"] and not lease["events"] and not lease.get("watchdog")
              and not lease.get("diagnostic_error") and not lease.get("interrupted"), "设备或票据异常")
        check(not lease["competitors"] and lease["valid"] is (cmd["rc"] == 0), "票据争用或状态不符")
        result["included"] = True
    except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
        result["reason"] = str(exc) if isinstance(exc, Invalid) else "记录缺失或格式不符"
        if result["state"] == "未执行":
            result["state"] = "未核验"
        return result
    try:
        external(folder / "clients.jsonl", lease, cmd, result)
    except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
        result["reason"] = str(exc) if isinstance(exc, Invalid) else "监测缺失或格式不符"
    return result


def collect(base):
    rows = [inspect(base, path.parent, i) for i, path in enumerate(sorted(base.glob("*/source.json")), 1)
            if not path.parent.is_symlink()]
    seen = {(t.get("scene"), t.get("label")) for t in rows}
    # An exported mesh without a probe directory is not evidence of a launch.
    for scene, labels in PARTS.items():
        path = base / scene / "export.json"
        if not path.is_file() or path.is_symlink() or path.parent.is_symlink():
            continue
        for label, item in data(path)["parts"].items():
            if label in labels and (scene, label) not in seen:
                rows.append(dict(ticket="", scene=scene, label=label, state="仅导出，未执行", included=False,
                                 triangles=sum(d["triangles"] for d in item["descriptors"]), rows=[], reason=""))
    return rows


def command_csv(tickets):
    f = io.StringIO()
    writer = csv.DictWriter(f, FIELDS, extrasaction="ignore")
    writer.writeheader()
    for t in tickets:
        for cmd in t["rows"] or [{}]:
            writer.writerow(dict(t, **cmd))
    return f.getvalue()


def summary(tickets):
    entries = [row for t in tickets if t["included"] for row in t["rows"]]
    lines = [
        "# Monster 与 Junk Shop 的 BLAS 构建命令",
        "",
        f"共记录 {sum(bool(t['ticket']) for t in tickets)} 次探测，"
        f"{len(entries)} 条命令通过来源、守卫和时钟核对，其中 {sum(r['limited'] for r in entries)} 条达到 100 ms。"
        "计入已完成且有回执的触限命令，后续未执行的命令留空。探测只构建底层加速结构，没有渲染成片。",
        "",
        "| 票号 | 工程与网格 | 三角形 | 执行结果 | 已记录 | 最慢命令 | 同窗外部提交 | 证据核对 |",
        "|---|---|---:|---|---:|---|---|---|"]
    for t in tickets:
        rows = t["rows"]
        peak = max(rows, key=lambda r: r["duration_ms"], default=None) if t["included"] else None
        label = f"#{peak['index']} {peak['mode']} · {peak['duration_ms']:.3f} ms" if peak else "—"
        observed = [r for r in rows if r["external_overlap"] != "未知"]
        hits = f"{sum(r['external_overlap'] == '有' for r in observed)}/{len(observed)}" if observed else "—"
        notes = t["reason"] or ("通过" if t["included"] else "—")
        lines.append(f"| {t['ticket'] or '—'} | {t.get('scene','—')} / {t.get('label','—')} | "
                     f"{t.get('triangles','—')} | {t['state']} | {len(rows)} | {label} | {hits} | {notes} |")
    groups = defaultdict(list)
    for t in tickets:
        if t["included"]:
            groups[t["export_sha256"], t["vertices_sha256"], t["executable_sha256"], t["label"]].append(t)
    for group in groups.values():
        if len(group) < 2:
            continue
        count = min(len(t["rows"]) for t in group)
        matched = "，".join(t["ticket"] + " 为 " + stats([r["duration_ms"] for r in t["rows"][:count]])
                            for t in group)
        lines += ["", f"同一网格 `{group[0]['label']}` 和二进制，取各票都执行的前 {count} 条命令。"
                  f"按最小 / 中位 / 最大时长（ms）排列，{matched}。"]
    lines += ["", "## 按资源分配方式汇总", "",
              "| 模式 | 操作 | 次数 | 最小 / 中位 / 最大（ms） | 触限 |",
              "|---|---|---:|---|---:|"]
    for mode, desc in MODES.items():
        rows = [r for r in entries if r["mode"] == mode]
        lines.append(f"| {mode} | {desc} | {len(rows)} | {stats([r['duration_ms'] for r in rows])} | "
                     f"{sum(r['limited'] for r in rows)} |")
    lines += ["", "## 外部活动", "",
              "| 票号 | 采样包络（相对进程起点，ms） | 全设备利用率最小 / 中位 / 最大（%） | "
              "外部累计计数增量（百万原始单位） | 时间配准 |",
              "|---|---|---|---|---|"]
    for t in tickets:
        if t.get("window"):
            lines.append(f"| {t['ticket']} | {t['window']} | {t['loads']} | {t['groups']} | "
                         f"{'已核对工作进程提交' if t['anchor'] else '仅核对主机时钟'} |")
    for t in tickets:
        for r in t["rows"]:
            if t["included"] and r["limited"]:
                detail = r.get("external_submissions_ms") or r["external_overlap"]
                lines += ["", f"**{t['ticket']} #{r['index']}** 的 {r['duration_ms']:.3f} ms 内，"
                          f"外部提交观测结果（相对 GPU 开始时刻，ms）为 {detail.replace(' | ', '，')}。"]
    lines += ["", "**读数边界**", "",
              "- 票号中的 quiet 等字样只用于区分记录。各模式仅统计通过核验的完整命令。网格、顺序和同期负载可能不同，不能据此计算渲染加速，也无法断定耗时波动的原因。",
              "- 采样包络从首条命令前的完整读取开始，到末条命令后的完整读取结束。按 PID 对稳定客户端求差后合并类别，"
              "忽略新增、退出和计数重置。累计值未换算成 GPU 占用率。",
              "- IORegistry 只保留最近一次提交。记录落在 GPU 开始和结束之间代表提交同窗，"
              "长命令更容易碰到提交记录，短事件也可能漏采。仅凭这些时间戳无法确定执行重叠、抢占或阻塞。",
              "- [逐条命令与文件哈希](commands.csv) 中的时钟按工作进程起点归零，负载取时间中心最近的读取。"
              "监测日志只有本次计算的摘要，无独立签名。", ""]
    return "\n".join(lines)


def write(base):
    base = base.resolve(strict=True)
    tickets = collect(base)
    check(tickets, "目录内没有探测或导出记录")
    for name, text in (("commands.csv", command_csv(tickets)), ("summary.md", summary(tickets))):
        path = base / name
        check(not path.is_symlink() and (not path.exists() or path.stat().st_nlink == 1), "拒绝写入链接")
        path.write_text(text, encoding="utf-8-sig" if name.endswith(".csv") else "utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    write(parser.parse_args().directory)
