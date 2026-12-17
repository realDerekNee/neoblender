"""Reproduce the plate/knob and IK delivery checks without a network. Blender is optional.

python3 bench/agent_delivery.py --baseline /path/to/previous/neoblender --out /tmp/delivery
The optional baseline binary is timed in alternating order. Build both in release mode.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import struct
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
PLATE = """units("m")
plate = box(0.16,0.09,0.008) | cut(cyl(0.004,0.02,segs=32), at=[(-0.065,-0.03,0),(-0.065,0.03,0),(0.065,-0.03,0),(0.065,0.03,0)]) | ground()
knob = cyl(0.018,0.016,segs=48) | on(plate)
"""
CHECKS = """plate = plate | mat("titanium")
knob = knob | mat("copper")
env("studio_softbox")
cam("hero", frame="all", angle=(38,35), fill=0.82)
expect("touch", knob, plate)
expect("size", plate, x=0.16, y=0.09, z=0.008)
expect("watertight", plate)
expect("in_frame", plate, cam="hero", aspect=16/9)
"""
ARM = ROOT / "examples/03_robot_arm_ik.nb"


def run(binary, args, stdin=None):
    start = time.perf_counter()
    p = subprocess.run([binary, *args], input=stdin, text=True, capture_output=True,
                       env=dict(os.environ, NEOBLENDER_DAEMON="0"), timeout=90, check=True)
    return p.stdout, (time.perf_counter() - start) * 1000


def inspect_glb(path):
    raw = path.read_bytes()
    assert raw[:4] == b"glTF" and len(raw) == struct.unpack_from("<I", raw, 8)[0]
    size = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:20+size])
    triangles = sum(doc["accessors"][p["indices"]]["count"] // 3
                    for m in doc["meshes"] for p in m["primitives"])
    return dict(triangles=triangles, bytes=len(raw))


def mcp(binary, calls):
    requests = "".join(json.dumps(dict(jsonrpc="2.0", method="tools/call", id=i,
                                        params=dict(name=name, arguments=args)))+"\n"
                       for i, (name, args) in enumerate(calls))
    replies = [json.loads(line)["result"] for line in run(binary, ["mcp"], requests)[0].splitlines()]
    assert len(replies) == len(calls)
    return replies


def acceptance(binary, out):
    cli, via_mcp = out / "arm.glb", out / "arm-mcp.glb"
    r = json.loads(run(binary, ["eval", ARM, "--out", cli, "--json"])[0])
    rb = r["artifacts"][0]["readback"]
    assert rb["clean"] and rb["animation"]["checked_keys"] == 183, rb
    blocked = out / "rejected.glb"
    replies = mcp(binary, [
        ("nb_eval", dict(code=ARM.read_text(), reset=True, out=[str(via_mcp)])),
        ("nb_eval", dict(code=PLATE + 'expect("touch", knob, plate)', reset=True, require_expect=True)),
        ("nb_eval", dict(code="plate = plate | scale(1,1,2)", require_expect=True)),
        ("nb_eval", dict(code="knob = knob | move(0,0,0.002)", require_expect=True, out=[str(blocked)])),
        ("nb_observe", dict(mode="expect")),
        ("nb_observe", dict(mode="measure", a="knob")),
        ("nb_observe", dict(mode="part", part="knob")),
    ])
    assert [i for i, v in enumerate(replies) if v.get("isError")] == [3], replies
    text = [v["content"][0]["text"] for v in replies]
    assert "2.00 mm apart" in text[3] and not blocked.exists()
    assert "touching" in text[4] and "0.0160" in text[5]
    assert "follows=plate" in text[6] and "floating" not in text[5]
    assert cli.read_bytes() == via_mcp.read_bytes()
    return dict(animation=rb["animation"], arm_sha256=hashlib.sha256(cli.read_bytes()).hexdigest(),
                contact=text[4], bounds=text[5], placement=text[6], rejected=text[3])


def playback(binary, blender, out):
    # Isolate the local bridge from any interactive user session.
    os.environ["NEOBLENDER_BLENDER"] = str(blender)
    os.environ["NEOBLENDER_BLENDER_SOCKET"] = f"/tmp/nb-playback-{os.getpid()}.sock"
    scene = out / "checked.nb"
    try:
        r = json.loads(run(binary, ["eval", scene, "--out", out / "plate.glb", "--require-expect",
                                    "--blend", out / "editable.blend", "--json"])[0])
        details = r["artifacts"][-1]["details"]
        assert details["editable_booleans"] == {"plate": 4} and not details["boolean_fallbacks"], r
        run(binary, ["inspect", out / "editable.blend", "--export-glb", out / "proxy.glb"])
    finally:
        run(binary, ["blender", "shutdown"])
    subprocess.run([blender, "--background", "--factory-startup", "--disable-autoexec",
                    "--python-exit-code", "1", "--python", ROOT / "bench/agent_playback.py", "--", out],
                   check=True, timeout=120)
    return json.loads((out / "blender-audit.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/neoblender")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blender", type=Path, help="Also verify editability and playback in Blender 5.x")
    parser.add_argument("--wasm", action="store_true", help="Include the prebuilt Node/WASM CLI")
    parser.add_argument("--runs", type=int, default=9)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="delivery-", dir=args.out)).resolve()
    binaries = {"current": args.binary.resolve()}
    if args.baseline:
        binaries["baseline"] = args.baseline.resolve()
    results = {"acceptance": acceptance(binaries["current"], out)}
    for case, script in [("plain", PLATE), ("checked", PLATE + CHECKS)]:
        src = out / (case + ".nb")
        src.write_text(script)
        times = {key: [] for key in binaries}
        results[case] = {}
        for i in range(args.runs + 1):
            for key in (list(binaries) if i % 2 == 0 else list(reversed(binaries))):
                glb = out / f"{case}-{key}-{i}.glb"
                params = ["eval", src, "--json", "--out", glb]
                if case == "checked":
                    params += ["--lint", "--render", glb.with_suffix(".png"), "--view", "cam", "-W", "640", "-H", "360"]
                raw, elapsed = run(binaries[key], params)
                r = json.loads(raw)
                assert r["ok"] and r["artifacts"][0]["readback"]["clean"]
                if case == "checked":
                    assert r["expect"]["passed"] == 4 and r["expect"]["failed"] == 0
                    assert sorted(p["stats"]["genus"] for p in r["lint"]["report"]["parts"]) == [0, 4]
                data = inspect_glb(glb)
                if key == "current":
                    assert data["triangles"] <= 740
                assert results[case].setdefault(key, data) == data
                if i:
                    times[key].append(elapsed)
        for key, values in times.items():
            results[case][key].update(median_ms=statistics.median(values), times_ms=values)
    if args.wasm:
        node_glb = out / "arm-wasm.glb"
        run("node", [ROOT / "npm/bin/neoblender.js", "eval", ARM, "--out", node_glb])
        results["wasm_arm_sha256"] = hashlib.sha256(node_glb.read_bytes()).hexdigest()
    if args.blender:
        results["blender"] = playback(binaries["current"], args.blender.resolve(), out)
    result = out / "delivery.json"
    result.write_text(json.dumps(results, indent=2))
    print(result)


if __name__ == "__main__":
    main()
