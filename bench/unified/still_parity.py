"""The source witness never lends a clock to the actual Cycles/Neo ticket."""
import hashlib
import json
import math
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


def metal_max(records):
    check(records,"no per-command Metal receipt")
    for r in records:
        check(r.get("valid") is True and type(r["count"]) is int and r["count"]>0 and
              type(r["max_ms"]) in (int,float) and math.isfinite(r["max_ms"]) and r["max_ms"]>0,
              "missing or invalid physical Metal timestamp")
    return max(r["max_ms"] for r in records)


def native_max(log):
    receipt=[json.loads(line.split(" ",1)[1]) for line in log.splitlines()
             if line.startswith("NB_METAL_COMMANDS ")]
    check(len(receipt)==3,"missing command spans for first and both warm frames")
    return metal_max(receipt)


def stable(doc):
    frames=doc["camera"]
    return len(frames)==3 and frames[0]==frames[1]==frames[2]


def pixel_proof(left, right, primary, replay, shape, sigma):
    """Only called for a hash mismatch. No changed pixel may hide in a global average."""
    from PIL import Image
    import numpy as np
    from paired_instance import read as read_linear
    from raw_pair import BLOCK
    from plan import digest
    h,w,channels=shape
    check(channels==3 and sigma.shape==((h+BLOCK-1)//BLOCK,(w+BLOCK-1)//BLOCK,3)
          and np.isfinite(sigma).all() and np.all(sigma>=0),"invalid reference noise")
    a,b=(read_linear(f,shape,r["linear"]) for f,r in ((left,primary),(right,replay)))
    delta=np.abs(a-b)
    # Tile statistics come only from the independent raw reference seeds.
    tolerance=sigma.repeat(BLOCK,axis=0).repeat(BLOCK,axis=1)[:h,:w]
    above=delta>tolerance
    png=[]
    for f,r in ((left,primary),(right,replay)):
        p=f.with_suffix(".png")
        check(digest(p)==r["png"],"source PNG digest mismatch")
        with Image.open(p) as im:
            check(im.size==(w,h) and im.format=="PNG" and im.mode in ("RGB","RGBA"),"bad original PNG")
            png.append(np.asarray(im,dtype=np.int16))
    a,b=png
    check(a.shape==b.shape and np.array_equal(a[:,:,3:],b[:,:,3:]),"different PNG channels or opacity")
    diff=np.abs(a[:,:,:3]-b[:,:,:3])
    return dict(pixels=h*w,primary=[primary["linear"],primary["png"]],
                source=[replay["linear"],replay["png"]],
                sigma=hashlib.sha256(sigma.astype("<f8").tobytes()).hexdigest(),
                linear_changed=int(np.any(delta!=0,axis=2).sum()),
                linear_over=int(np.any(above,axis=2).sum()),linear_max=float(delta.max()),
                linear_excess=float(np.maximum(delta-tolerance,0).max()),
                png_changed=int(np.any(diff!=0,axis=2).sum()),png_max=int(diff.max()))


def verdict(native, source, proof=None, sigma_sha=None):
    route_a, route_b = native["route"], source["route"]
    check(route_a["loaded"] and not route_b["loaded"] and
          route_b["runtime"] == route_a["runtime"] + len(route_a["loaded"]),
          "source replay did not replace the same libraries")
    check(route_b["source"] == route_a["loaded"][1:], "mismatched source variants")
    check(native["hot"]["seed"] == source["hot"]["seed"]
          and native["result"]["frame"] == source["result"]["frame"],"seed or frame mismatch in source replay")
    if not stable(native) or native["camera"]!=source["camera"]:
        return "histogram-mismatch"
    if all(native[k]==source[k] for k in ("linear","png")):
        check(proof is None, "unexpected evidence for exact replay")
        return "exact"
    check(proof and sigma_sha and proof["sigma"]==sigma_sha and
          proof["primary"]==[native["linear"],native["png"]] and
          proof["source"]==[source["linear"],source["png"]] and
          proof["pixels"]==native["result"]["w"]*native["result"]["h"] and
          0<=proof["linear_over"]<=proof["linear_changed"]<=proof["pixels"] and
          0<=proof["png_changed"]<=proof["pixels"] and
          0<=proof["linear_excess"]<=proof["linear_max"]<math.inf and 0<=proof["png_max"]<=255,
          "missing or unrelated pixel evidence")
    if proof["linear_over"] or proof["linear_excess"] or proof["png_max"]>1:
        return "out-of-noise"
    return "noise-bounded"


def verify(out, ticket, row, inspect, sigma_sha):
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
        result=doc["result"]
        requested=volume_camera.release_policy.camera_env(profile,cap)
        check(doc["sampling"]==profile and result["spp"]==doc["hot"]["cap"]==cap and
              cmd["argv"][1]=="still" and cmd["argv"][3:7]==list(map(str,[result["w"],result["h"],cap,3])) and
              env.get("NB_UNIFORM_CAMERA")=="1" and env.get("NB_ADAPTIVE")=="0" and
              all(env.get(key)==str(v) for key,v in requested.items()) and len(doc["camera"])==3,
              "native and Cycles camera requests differ")
        means=[volume_camera.verify(r,result["w"],result["h"],cap,sampling=profile) for r in doc["camera"]]
        if not witness:
            check(row["samples"]=={"Combined":means},"changed native sample means")
        log = read(folder / "native.log")
        native_oidn(log)
        check(doc["route"] == route(log,witness)
              and doc["hot"]["seed"] == row["seed"] and doc["frame_index"] == row["frame"] and env.get("SEED")==str(row["seed"]),
              "native receipt is not from this seed and frame")
        check(doc["max_command_ms"]==native_max(log),"changed Metal latency")
        check(doc["camera"]==[json.loads(line.split(" ",1)[1]) for line in log.splitlines()
                              if line.startswith("CAMERA_RECEIPT ")],"changed native histograms")
        return doc, cmd

    native, primary = evidence(ticket, False)
    check(native["linear"] == row["sha256"][0] and native["route"] == row["still_route"]
          and row["neo_frames"] == [native["result"]["first_ms"],*native["hot"]["ms"]],
          "unbound native timing or image")
    if row.get("timing_only"):
        check(sigma_sha is None and row["stable_camera"] is stable(native)
              and row["max_command_ms"]==native["max_command_ms"]
              and not (out/"tickets"/(ticket+"-source")).exists(),
              "invalid timing-only evidence")
        return
    if native["route"]["loaded"]:
        inspect(out, ticket+"-source")
        source, replay = evidence(ticket+"-source", True)
        def inputs(cmd):
            return cmd["argv"][:-1], {k:v for k,v in cmd["flags"].items() if k!="NB_STILL_METALLIB"}
        check(inputs(primary)==inputs(replay) and primary["end"] <= replay["start"],
              "changed input, flags or run order")
        witness=out/"tickets"/(ticket+"-source")
        files=data(witness/"lease.json")["files"]
        proof=data(witness/"pixels.json") if "pixels.json" in files else None
        status=verdict(native,source,proof,sigma_sha)
        maximum=max(native["max_command_ms"],source["max_command_ms"])
    else:
        status="source-only" if stable(native) else "histogram-mismatch"
        maximum=native["max_command_ms"]
    check(row.get("source_verdict")==status and row["max_command_ms"]==maximum and
          row["source_match"] is (None if status=="source-only" else status=="exact"),
          "invalid replay verdict or Metal latency")
