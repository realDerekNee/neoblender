"""Audit paired timing samples and the linear quality of motion frame one."""

import argparse
import json
import shutil
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from gates import assess
from render import score


def main(source, output, general, compiled, quality=None):
    output.mkdir(exist_ok=True, parents=True)
    times = defaultdict(list)
    groups = []
    contested = set()
    processes = set()
    for kind, count in (("fixed", 3), ("graph", 3), ("cycles", 1)):
        for i in range(count):
            record = json.loads((source / f"{kind}-{i}.json").read_text())
            busy = record.get("under_load", False)
            contested.add(busy)
            before = record.get("before", record.get("idle", {}))
            after = record.get("after", before)
            if not busy:
                assert before == after and all(
                    exe == "ffmpeg" and state.startswith("S") for exe, state, _ in before.values()
                )
            else:
                processes.update(exe for observed in (before, after) for exe, state, cpu in observed.values())
            group = record["measurements"]
            if kind == "fixed":
                assert len({r["sha256"] for r in group if r["name"] != "previous"}) == 1
            for r in group:
                if kind == "cycles":
                    assert r["seed"] == 117 and r["samples"] == 64 and r["devices"]
                else:
                    assert (
                        r["spp"] == 64
                        and r["seeds"] == [117] * 6
                        and r["device"] == "metal"
                        and r["denoiser"] == "none"
                    )
                assert len(r["ms"]) == 6 and min(r["ms"]) > 0
                times[r["name"]].append(r["ms"])
            groups.append(group)
    (a, b, _), (_, noise, _, _) = score(general / "000001", "frame")

    def rmse(x):
        assert x.shape == a.shape
        return float(np.mean((x - a) ** 2) ** 0.5)

    err = {}
    gates = {}
    variants = {"specialized": compiled, "interpreted": general}
    if "quality" in times:
        if not quality:
            raise ValueError("supply --quality with the matching frame replay")
        variants["quality"] = quality
    for name, folder in variants.items():
        metadata = json.loads((folder / "000001" / "render.json").read_text())
        for group in groups:
            for record in group:
                if record["name"] == name and "binary_sha256" in record:
                    assert record["binary_sha256"] == metadata["binary_sha256"]
                    assert record["mode"] == metadata["compilation"]
        (ref, other, x), _ = score(folder / "000001", "frame")
        assert np.array_equal(a, ref) and np.array_equal(b, other)
        err[name] = rmse(x)
        gates[name] = assess(a, b, x)
    path = source / "000001" / "cycles-metal-64.npy"
    y = np.load(path, allow_pickle=False)
    err["Cycles Metal"] = rmse(y)
    gates["Cycles Metal"] = assess(a, b, y)
    shutil.copyfile(path, output / path.name)
    labels = {
        "previous": "上一版 Simple",
        "simple": "当前 Simple",
        "constant": "常量图折叠",
        "midpoint": "同几何固定色",
        "interpreted": "通用节点",
        "specialized": "快速编译节点",
        "quality": "保留采样的编译节点",
        "Cycles Metal": "Cycles Metal",
    }
    lines = [
        "# 64 spp 耗时与画质",
        "",
        "Simple 和常量图为 128 × 128，其余为动画第 1 帧，192 × 192。同几何固定色保留位移、光照和材质各参数，把色带替换成两端中点色，用于隔离动态颜色成本。它没有对应的等画质结论。",
        "",
        "每次启动进程记录 6 次渲染，首轮和后 5 次分列。Neo 轮换执行顺序 3 轮。Cycles 使用一个启用持久数据的进程。所有计时持有共享 GPU 锁，关闭降噪和自适应采样。Neo 的耗时不含 Blender 求值、读取快照和编码。Cycles API 耗时包含场景同步。这组数据不能推算整个动画、其他场景或端到端加速比。",
        "",
        "|路径|进程数|首轮中位 ms|热中位 ms|各进程热中位 ms|对 42 比值|对 83 比值|主判据|",
        "|---|---:|---:|---:|---|---:|---:|---|",
    ]
    assert len(contested) == 1, "do not combine quiet and contested measurements"
    if True in contested:
        lines.insert(
            2,
            "**并发负载下的诊断，不能用于速度验收。** 检测到的并发程序包括 "
            + ("、".join(sorted(processes)) or "无记录")
            + "。",
        )
    median = statistics.median
    warm = {}
    for name, label in labels.items():
        if name not in times:
            continue
        values = times[name]
        cold = median(v[0] for v in values)
        warm[name] = median(t for v in values for t in v[1:])
        rounds = ", ".join(f"{median(v[1:]):.2f}" for v in values)
        g = gates.get(name)
        e = f"{g['ratio_42']:.5f}|{g['ratio_83']:.5f}|{'通过' if g['passed'] else '未过'}" if g else "—|—|—"
        lines.append(f"|{label}|{len(values)}|{cold:.2f}|{warm[name]:.2f}|{rounds}|{e}|")
    for x, y in (
        ("simple", "previous"),
        ("constant", "simple"),
        ("specialized", "midpoint"),
        ("specialized", "interpreted"),
        ("specialized", "Cycles Metal"),
        ("quality", "midpoint"),
        ("quality", "interpreted"),
        ("quality", "Cycles Metal"),
    ):
        if x not in warm:
            continue
        lines.append(f"\n{labels[x]} / {labels[y]} 的热耗时比例为 {warm[x] / warm[y]:.4f}。")
    lines.append(f"\n两个 Cycles CPU 种子的 RMSE 为 {noise:.7f}。画质使用相同种子 117 的独立线性输出核验。")
    (output / "performance.md").write_text("\n".join(lines) + "\n")
    (output / "timing.json").write_text(
        json.dumps(
            dict(
                noise=noise,
                errors=err,
                gates=gates,
                warm_ms=warm,
                rounds=groups,
                contested=True in contested,
                other_processes=sorted(processes),
            ),
            indent=2,
        )
    )
    print(warm, err)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "output", "general", "compiled"):
        p.add_argument(k, type=Path)
    p.add_argument("--quality", type=Path)
    a = p.parse_args()
    main(a.source, a.output, a.general, a.compiled, a.quality)
