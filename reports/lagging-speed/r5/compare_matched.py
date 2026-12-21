"""Offline MacBook diagnostic, using 028641c3 plan, quality and paired-instance utilities.
Usage: python compare_matched.py path/to/r22 capture_root report_dir uniformA uniformB
"""
from pathlib import Path
import csv
import json
import hashlib
import sys
from statistics import median

import numpy as np
from PIL import Image

from detail import measure
from evidence import receipt


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load(p):
    return json.loads(p.read_bytes())


def main(bench, root, target, keys):
    sys.path.insert(0, str(bench / "bench/unified"))
    import plan
    from quality import crop_results, score, passes, qualifies
    from paired_instance import warm
    from volume_camera import verify

    job, = [v for v in plan.data(plan.HERE / "suite.json")["development"] if v["id"] == "speaker_light"]
    assert sha(root / "speaker_light.blend") == job["blend_sha256"]
    assert sha(root / "speaker_light.nb") == job["source_sha256"]
    ref = np.load(root / "speaker_light.npy", allow_pickle=False)
    assert ref.shape == (720, 1280, 3) and ref.dtype == np.float32
    refhash = hashlib.sha256(ref).hexdigest()
    films, checks, histogram = [], [], []
    cold = keys == ["coldLive"]
    rect = all(k.startswith("rect") for k in keys)
    assert cold or rect or all(k.startswith("uniform") for k in keys)
    prefix = "matched-cold" if cold else "matched-rect" if rect else "matched"
    calls = 1 if cold else 3
    histories = {}
    for key in keys:
        for path in sorted((root / key / "s").glob("[NC][NC]/*/*/s" if cold else "*/s")):
            phase = path.parents[1].name if cold else "ambient"
            order = path.parents[2].name if cold else "alternating"
            def history(dir):
                if not cold:
                    return {}
                info = load(dir / "history.json")
                assert phase == info["phase"] and order == info["order"] and seed == info["seed"]
                assert info["after"]
                link = (order, info["arm"])
                if phase == "empty":
                    assert not info["before"]
                    histories[link] = info["after"]
                else:
                    assert phase == "retained" and info["before"] == histories[link]
                return dict(files_before=len(info["before"]), files_after=len(info["after"]),
                            inventory=sha(dir / "history.json"))

            seed = int(path.parent.name)
            assert seed in job["seeds"]
            display = path / "display"
            assert sha(path / "reference.f32") == refhash
            cyl = path / ("cycles-" + str(seed))
            cr = load(cyl / "receipt.json")
            cy_hist = {"cy_" + k: v for k, v in history(cyl).items()}
            assert cr["sample_range"] == [seed, 32, 0, 32] and cr["build"] == "e8b7fe175f6f"
            assert cr["gpu_dn"] and cr["transport"]["rt"] == "ON"
            assert cr["transport"]["saved"] == plan.data(plan.HERE / "controls.json")[job["id"]]
            assert cr["adaptive"] and cr["denoised"] and abs(cr["threshold"] - 0.01) < 1e-6
            assert cr["oidn"] == "OPENIMAGEDENOISE" and cr["prefilter"] == "ACCURATE"
            meta = load(display / "receipt.json")
            assert meta["view"] == cr["transport"]["view"] and meta["build"] == cr["build"]
            inputs = json.loads(load(display / "request.json")["args"][-1])["images"]
            expected = {Path(p).name: h for _, h, p in inputs}
            assert len(expected) == len(inputs) == meta["count"]
            owner = load(cyl / "request.json")["owner"]
            assert load(display / "request.json")["owner"] == owner

            def read(folder, digest):
                src, = folder.glob("*.f32")
                return pair(src, folder.name, digest)

            def pair(src, name, digest):
                png = display / (name + ".png")
                assert sha(src) == expected[png.name] == digest
                with Image.open(png) as im:
                    assert im.mode == "RGB" and im.size == (1280, 720) and im.format == "PNG"
                    buf = np.array(im)
                raw = np.fromfile(src, dtype="<f4").reshape(ref.shape).astype(float)
                return raw, buf, sha(png)

            gt, rgb, gh = pair(path / "reference.f32", "reference", refhash)
            boxes = plan.regions(job, rgb)
            control, cp, ch = read(cyl, cr["rgb_sha256"])
            cq = score(control, gt)
            csum, cb = measure(control, cp.astype(np.int32), gt, rgb.astype(np.int32))
            for p in sorted(path.glob("*/stats.json")):
                req = load(p.parent / "request.json")
                row = load(p)
                ticket = row["ticket"]
                assert owner == req["owner"] == row["owner"] == ticket.split("-")[0]
                seconds = receipt(root, ticket)
                assert row["seed"] == row["hot"]["seed"] == seed
                assert row["ref"] == sha(root / "speaker_light.npy")
                assert req["sha"] == sha(Path(req["args"][0]))
                b = req["flags"]
                assert b["NB_UNIFORM_CAMERA"] == 1 and b["NB_ADAPTIVE"] == 0 and b["NB_STILL_EMITTER_COVERAGE"] == 0
                assert b["NB_STILL_EXACT_GUIDES"] == b["HB_STILL_EXACT_GUIDES"] == 0
                assert b["NB_OIDN_PREFILTER"] == "accurate" and row["denoiser"] == "oidn-quality-metal"
                assert b["NB_DENOISER"] == "quality" and b["SEED"] == seed
                flags = ("SIMPLE_DIFFUSE", "NESTED_FACES", "BUMP_VISIBILITY", "GUIDED_CHROMA")
                active = [b.get("NB_STILL_" + f, 0) for f in flags]
                log = (p.parent / "log").read_text()
                assert "reuse=true" not in log and log.count("oidn[metal]: execute ") == calls
                binary = Path(req["args"][0]).parent.name
                compiled = binary in ("r5portlive", "r5portrect")
                assert rect == (binary == "r5portrect")
                if rect:
                    assert log.count("fixed local entries ") == calls * b.get("NB_STILL_OPAQUE_RECT", 0)
                if compiled:
                    assert "embedded still base" in log and "embedded still " + ("simple" if active[0] else "packed") in log
                    assert log.count("ok=true") >= 2 and "hb: metal library" not in log
                else:
                    assert Path(req["args"][0]).parent.name == "r5native"
                    assert "embedded still" not in log and "hb: metal library" in log
                assert b["NB_INSTANCED_DETAIL"] == 0 and row.get("study") is None
                assert sum(1 for z in log.splitlines() if "guided chroma " in z) == calls * active[-1]
                cam = [json.loads(v[15:]) for v in log.splitlines() if v.startswith("CAMERA_RECEIPT ")]
                assert row["uniform"] == cam and len(cam) == calls
                cap, noise = 48, .17
                assert b["NB_INSTANCED_NOISE"] == noise and cap == row["spp"]
                for idx, frame in enumerate(cam):
                    h = frame["histogram"]
                    m = verify(frame, 1280, 720, cap)
                    histogram.append(dict(batch=key, arm=p.parent.name[0], run=p.parent.name, seed=seed, phase=phase,
                                          ticket=ticket, call=idx+1, study="", target=frame["target"], cap=cap,
                                          pilot=frame["pilot"], mean=m, **{"spp"+str(i): h[i] if i<len(h) else 0
                                                                        for i in range(4,81,4)}))
                mean = sum(i * n for i, n in enumerate(h)) / sum(h)
                assert mean == row["avg_spp"]
                film, fp, fh = read(p.parent, row["output"])
                nq = score(film, gt)
                times = [row["first_ms"], *row["hot"]["ms"]]
                dt = cr["ms"]
                assert len(dt) == len(times) == calls
                assert all(np.isfinite(t) and t > 0 for t in times + dt)
                scores = crop_results(boxes, fp, cp, rgb)
                assert len(scores) == 12 and all(q["reference_dot"] > 0 for q in scores)
                approved = qualifies(dict(crops=scores, fresh=True, neo=nq, cycles=cq), False)
                assert approved == (passes(nq, cq) and all(q["passed"] for q in scores))
                nsum, nb = measure(film, fp.astype(np.int32), gt, rgb.astype(np.int32))
                head = dict(batch=key, ticket=ticket, seed=seed, arm=p.parent.name[0], phase=phase, order=order)
                linear_hits = 0
                for item in scores:
                    name, x, y, w, height = item.pop("box")
                    n, c = "", ""
                    if name in nb:
                        n, c = nb[name]["error"], cb[name]["error"]
                        linear_hits += int(n <= c and item["sharpness_pass"])
                        assert int(item["neo_dot"]) == nb[name]["grad_num"] and int(item["cycles_dot"]) == cb[name]["grad_num"]
                    extra = {}
                    for field in ("linear_grad", "mean_diff"):
                        extra[field] = nb[name][field] if name in nb else ""
                        extra["cycles_" + field] = cb[name][field] if name in cb else ""
                    checks.append(dict(**head, name=name, x=x, y=y, w=w, h=height, linear=n,
                                       linear_cy=c, **item, **extra))
                films.append(dict(**head, lease=seconds, build=cr["build"], cap=cap, target=noise, spp=mean,
                                  features="".join(map(str, active)), rect=b.get("NB_STILL_OPAQUE_RECT",0),
                                  **history(p.parent), **cy_hist,
                                  source=" ".join(s.split()[-2] for s in log.splitlines() if s.startswith("hb: metal library ")),
                                  libs=" ".join(s.split("=")[-1] for s in log.splitlines() if s.startswith("nb: embedded still ")),
                                  trace_first=row["first_trace_ms"], dn_first=row["first_denoise_ms"],
                                  trace_hot=median(row["hot"]["trace"]) if not cold else "",
                                  dn_hot=median(row["hot"]["denoise"]) if not cold else "",
                                  neo_first=times[0], cy_first=dt[0],
                                  neo_2=times[1] if not cold else "", cy_2=dt[1] if not cold else "", neo_saved=times[-1], cy_saved=dt[-1],
                                  neo_hot=warm(times) if not cold else "", cy_hot=warm(dt) if not cold else "", neo_noise=nq["noise_pct"], cy_noise=cq["noise_pct"],
                                  bias=nq["bias_pct"], worst=nq["worst_pct"], cy_bias=cq["bias_pct"], cy_worst=cq["worst_pct"],
                                  whole=passes(nq, cq), unified=approved, embedded=compiled, linear8=linear_hits, display12=sum(v["passed"] for v in scores),
                                  outside=nsum["outside"], cy_outside=csum["outside"], p99=nsum["p99"], cy_p99=csum["p99"],
                                  outside_p99=nsum["outside_p99"], cy_outside_p99=csum["outside_p99"],
                                  border=nsum["border"], cy_border=csum["border"],
                                  strip_rmse=nsum["strip_rmse"], cy_strip_rmse=csum["strip_rmse"],
                                  reference=refhash, neo=row["output"], cycles=cr["rgb_sha256"], ref_png=gh, neo_png=fh, cy_png=ch,
                                  neo_log=sha(p.parent/"log"), cy_log=sha(cyl/"log"), display_log=sha(display/"log"),
                                  binary=req["sha"], cy_bin=load(cyl/"request.json")["sha"]))
    assert len(set(v["ref_png"] for v in films)) == 1
    save(target / (prefix + ".csv"), films)
    save(target / (prefix + "-boxes.csv"), checks)
    save(target / (prefix + "-camera.csv"), histogram)
    if cold:
        for v in films:
            print(v["seed"], v["arm"], v["phase"], round(v["neo_first"],2), round(v["cy_first"],2),
                  v["files_before"],v["cy_files_before"],v["source"],v["libs"],v["whole"])
        return
    for a in sorted(set(q["arm"] for q in films)):
        group = [v for v in films if v["arm"] == a]
        m = lambda k: median(v[k] for v in group)
        print(a, len(group), *(round(m(k), 3) for k in ("neo_first", "cy_first", "neo_hot", "cy_hot", "neo_saved", "cy_saved")),
              *(sum(v[k] for v in group) for k in ("whole", "linear8", "display12")),
              [(v["seed"], v["name"]) for v in checks if v["arm"] == a and not v["passed"]][:4])


if __name__ == "__main__":
    main(*(Path(p).resolve() for p in sys.argv[1:4]), sys.argv[4:])
