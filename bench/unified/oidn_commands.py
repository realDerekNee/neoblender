"""Read Neo OIDN command receipts after a lease. No timers or renderer control."""
import json

from plan import data, digest
from still_parity import OIDN

LIMIT_NS = 100_000_000


def positive(x):
    return type(x) is int and x > 0


def collect(folder, receipt):
    """Return one ticket's verified peak and any violations, including partial tickets."""
    logs = [cmd["log"] for cmd in receipt.get("commands", [])
            if cmd.get("log") in ("post.log", "native.log")]
    if not logs:
        return None
    label = folder.name
    result = dict(ticket=label, source=label.endswith("-source"), calls=0, count=0,
                  peak=None, issues=[], over=[])
    windows, peaks = set(), {}
    errors = result["issues"]
    path = folder / logs[0]
    if len(logs) != 1 or not path.is_file() or receipt.get("files", {}).get(path.name) != digest(path):
        errors.append("missing or changed OIDN command log")
        return result
    expected = 3
    if path.name == "post.log":
        try:
            doc = data(folder / "post.json")
            traces = doc.get("layer_traces") or {"Combined": doc["trace"]}
            expected = sum(3 * (1 + int(tr.get("denoise_ao", False))) for tr in traces.values())
        except (OSError, ValueError, KeyError, AttributeError, TypeError):
            errors.append("missing OIDN layer coverage")
    markers = 0
    with path.open(errors="replace") as stream:
        for line in stream:
            if line.rstrip() == OIDN:
                markers += 1
            tag, _, raw = line.partition(" ")
            if tag not in ("NB_OIDN_COMMANDS", "NB_OIDN_LIMIT"):
                continue
            try:
                entry = json.loads(raw)
                pid, call, idx = (entry[k] for k in ("pid", "call", "command"))
                if not all(map(positive, (pid, call, idx))):
                    raise ValueError
                if tag == "NB_OIDN_COMMANDS":
                    n, ns = entry["count"], entry["max_ns"]
                    if not positive(n) or idx > n or (pid, call) in windows:
                        raise ValueError
                    if entry["valid"] is not True:
                        errors.append("invalid OIDN GPU timestamps")
                    windows.add((pid, call))
                    result["count"] += n
                else:
                    # Emitted at completion even if the enclosing filter is cut short.
                    ns = entry["ns"]
                    if not positive(ns) or ns < LIMIT_NS:
                        raise ValueError
                if not positive(ns):
                    raise ValueError
                key = pid, call, idx
                if peaks.setdefault(key, ns) != ns:
                    errors.append("conflicting OIDN duration")
            except (TypeError, KeyError, ValueError):
                errors.append("incomplete OIDN command receipt")
    result["calls"] = len(windows)
    if not expected or len(windows) != expected or markers != expected:
        errors.append("incomplete OIDN call coverage")
    if path.name == "native.log" and len({pid for pid, _ in windows}) != 1:
        errors.append("invalid native OIDN process count")
    for pid in {key[0] for key in windows}:
        calls = sorted(c for p, c in windows if p == pid)
        if calls != list(range(1, 1 + len(calls))):
            errors.append("gap in OIDN call sequence")
    for (pid, call, idx), ns in peaks.items():
        item = dict(ticket=label, pid=pid, call=call, command=idx, ms=ns / 1e6)
        if result["peak"] is None or ns > round(result["peak"]["ms"] * 1e6):
            result["peak"] = item
        if ns >= LIMIT_NS:
            result["over"].append(item)
    errors[:] = list(dict.fromkeys(errors))
    return result


def summarize(tickets, violations):
    """Keep source replay separate from the timed default. No clipping or averaging."""
    def peak(source):
        return max((t["peak"] for t in tickets if t["source"] == source and t["peak"]),
                   key=lambda x: x["ms"], default=None)

    over = [event for t in tickets for event in t["over"]]
    gaps = [dict(ticket=t["ticket"], reason=issue) for t in tickets for issue in t["issues"]]
    violations.extend(dict(event, reason="OIDN Metal command >= 100 ms") for event in over)
    violations.extend(gaps)
    return dict(timed=peak(False), source=peak(True), count=sum(t["count"] for t in tickets),
                calls=sum(t["calls"] for t in tickets), over=over, gaps=gaps)


def append_report(lines, rows):
    lines.extend(["", "## Neo OIDN 单条 Metal 命令", "",
                  "按命令缓冲区的 GPU 起止时间统计。包含 OIDN 建图、传输、辅助图预滤及成片调用期间的提交。"
                  "同票与源码复跑分列，保留中断票已完成的记录。缺失显示 —，不计为零。", "",
                  "|场景|同票最长 ms|同票票名|源码复跑最长 ms|调用数|命令数|缺失或无效记录|",
                  "|---|---:|---|---:|---:|---:|---:|"])
    exceeded = []
    for row in rows:
        info = row["budget"].get("oidn", {})
        timed, source = info.get("timed"), info.get("source")
        def ms(value):
            return f'{value["ms"]:.6f}' if value else "—"
        lines.append("|"+"|".join([row["scene"], ms(timed), timed["ticket"] if timed else "—", ms(source),
                                   str(info.get("calls") or "—"), str(info.get("count") or "—"),
                                   str(len(info.get("gaps", []))) if info else "—"])+"|")
        for event in info.get("over", []):
            kind = "源码复跑" if event["ticket"].endswith("-source") else "同票"
            exceeded.append(f'|{row["scene"]}|{kind}|{event["ticket"]}|{event["pid"]}|'
                            f'{event["call"]}|{event["command"]}|{event["ms"]:.6f}|')
    lines.extend(["", "### OIDN 单条命令达到或超过 100 ms", ""])
    if exceeded:
        lines.extend(["|场景|类别|票名|进程|调用序号|命令序号|时长 ms|",
                      "|---|---|---|---:|---:|---:|---:|", *exceeded])
    else:
        lines.append("现有回执中未记录到超限。未测或回执不全的项目仍需核验。")
