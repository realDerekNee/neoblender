"""The source witness never lends a clock to the actual Cycles/Neo ticket."""
import re

from plan import check, data, read

DEFAULTS = {
    "NB_OIDN_QUALITY": "high",
    "NB_OIDN_PREFILTER": "accurate",
    "NB_OIDN_VERIFY_GUIDES": "1",
    "NB_STILL_SIMPLE_DIFFUSE": "1",
    "NB_STILL_OPAQUE_LOBES": "1",
    "NB_STILL_LOBE_LIMIT": "1",
    "NB_STILL_NESTED_FACES": "0",
    "NB_STILL_BUMP_VISIBILITY": "0",
    "NB_STILL_GUIDED_CHROMA": "0",
    "NB_INSTANCED_DETAIL": "0",
}


OIDN = "nb: OIDN Metal high accurate cleanAux albedo normal fresh"


def oidn(log, count=3):
    check(log.splitlines().count(OIDN) == count and "invalid measured OIDN plan" not in log,
          "missing fresh Accurate albedo and normal prefilters")


NATIVE_NORMAL = "nb: native guide normal camera_forward_z"


def native_oidn(log):
    oidn(log)
    check(log.splitlines().count(NATIVE_NORMAL)==3,"missing camera-space normals on a native frame")


def route(log, witness):
    loaded = []
    settings = []
    for line in log.splitlines():
        if line.startswith("nb: embedded still "):
            m = re.match(r"nb: embedded still (base|simple) bytes=(\d+) ok=true ms=", line)
            check(m and int(m[2]) > 4 and not witness, "missing, invalid or unexpected embedded Metal library")
            loaded.append(m[1])
        if line.startswith("nb: source still "):
            m = re.fullmatch(r"nb: source still (base|simple) cause=(settings|forced)", line)
            check(m and m[2] == ("forced" if witness else "settings"), "unexpected Metal fallback")
            settings.append(m[1])
    runtime = sum(s.startswith("hb: metal library ") for s in log.splitlines())
    if "nb: packed directional lobe limit=" in log:
        check("simple" in loaded+settings, "missing diffuse shader receipt for packed film")
    if witness:
        check(runtime > 0 and not loaded, "source-only compilation was not observed")
    elif loaded:
        check(loaded[0]=="base" and not settings, "unexpected mixed shader receipt")
    else:
        # Never substitute generic flags when source transport or math differs.
        check(settings and settings[0]=="base" and runtime > 0, "no Metal load evidence")
    return dict(loaded=loaded, source=settings, runtime=runtime)


def compare(native, source):
    route_a, route_b = native["route"], source["route"]
    check(route_a["loaded"] and not route_b["loaded"] and
          route_b["runtime"] == route_a["runtime"] + len(route_a["loaded"]),
          "source replay did not replace the same libraries")
    check(route_b["source"] == route_a["loaded"][1:], "mismatched source variants")
    check(native["camera"] == source["camera"] and native["hot"]["seed"] == source["hot"]["seed"]
          and native["result"]["frame"] == source["result"]["frame"],
          "camera or seed mismatch in source replay")
    for kind in ("linear", "png"):
        check(native[kind] == source[kind], "source replay differs in "+kind)


def verify(out, ticket, row, inspect):
    def evidence(label, witness):
        folder = out / "tickets" / label
        lease = data(folder / "lease.json")
        names = [c["log"] for c in lease["commands"]]
        check(names == (["native.log"] if witness else ["cycles.log","native.log"]),
              "unexpected shader comparison command")
        check({"native.json","native.log"} <= lease["files"].keys(), "unbound Metal evidence")
        cmd = lease["commands"][-1]
        env = cmd["flags"]
        check(env.get("NB_STILL_METALLIB") == ("0" if witness else "1")
              and all(env.get(k) == v for k,v in DEFAULTS.items()), "wrong native feature selection")
        doc = data(folder / "native.json")
        import volume_camera
        cap = data(out/"tickets"/ticket/"cycles.json")["sample_range"][1]
        profile = dict(samples=cap, **{k:row["cycles_sampling"][k] for k in
                       ("use_adaptive_sampling","adaptive_threshold","adaptive_min_samples","film_exposure")})
        check(doc["sampling"]==profile and doc["hot"]["cap"]==cap and len(doc["camera"])==3,
              "native and Cycles camera requests differ")
        for receipt in doc["camera"]:
            volume_camera.verify(receipt, doc["result"]["w"], doc["result"]["h"], cap, sampling=profile)
        log = read(folder / "native.log")
        native_oidn(log)
        check(doc["route"] == route(log,witness)
              and doc["hot"]["seed"] == row["seed"] and doc["frame_index"] == row["frame"] and env.get("SEED")==str(row["seed"]),
              "native receipt is not from this seed and frame")
        return doc, cmd

    native, primary = evidence(ticket, False)
    check(native["linear"] == row["sha256"][0] and native["route"] == row["still_route"]
          and row["neo_frames"] == [native["result"]["first_ms"],*native["hot"]["ms"]],
          "unbound native timing or image")
    if native["route"]["loaded"]:
        inspect(out, ticket+"-source")
        source, replay = evidence(ticket+"-source", True)
        def inputs(cmd):
            return cmd["argv"][:-1], {k:v for k,v in cmd["flags"].items() if k!="NB_STILL_METALLIB"}
        check(inputs(primary)==inputs(replay) and primary["end"] <= replay["start"],
              "changed input, flags or run order")
        compare(native, source)
        check(row["source_match"] is True, "missing byte equality proof")
    else:
        check(row["source_match"] is None, "a source-only frame cannot claim a library hit")
