"""R14 still and native .blend data paths. No renderer toggles are chosen by scene name."""

import filecmp
import json
import shutil
import sys
import sysconfig
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def volume_input(m):
    sys.path.insert(0, str(m.root / "bench/volume/v2"))
    from products import shot

    base = m.out / "volume-input"
    base.mkdir()
    src = base / "035.nb"
    src.write_text(shot("phone", 35 / 59))
    q = m.job(base / "ir", [m.target / m.BASE / "volume_ir", src], {})
    ir = base / "scene.json"
    ir.write_text(q.stdout)
    json.loads(q.stdout)
    settings = base / "volume-controls.json"
    # The upstream capture-only path stops before drawing any reference.
    flags = {
        "NB_VOLUME_PROFILE": "scene",
        "INTEGRATED_CAPTURE_ONLY": 1,
        "INTEGRATED_VOLUME_SETTINGS": settings,
    }
    m.job(
        base / "profile",
        [
            m.BLENDER,
            "-b",
            "--factory-startup",
            "-Y",
            "-t",
            4,
            "--python-exit-code",
            1,
            "-P",
            "bench/volume/v2/ref_blender.py",
            "--",
            ir,
            base,
            1920,
            256,
            0,
            1,
        ],
        flags,
    )
    assert settings.is_file()
    return src, base


def allows_glass(spec):
    # Conservative host-side prediction. The executable independently
    # classifies the graph; don't allocate extra runs to absent features.
    def has(material):
        graph = material["node_graph"]
        if graph["version"] != 2:
            return True
        for leaf in graph["leaves"]:
            kind, _, sockets, *_ = leaf

            def active(i, sockets=sockets):
                op = graph["ops"][sockets[i]]
                return op[0] != "constant" or op[3][0][0] != 0

            if (kind in (3, 4) or (kind == 0 and active(6))) and active(0):
                return True
        return False

    return sum(has(mat) for mat in spec["materials"])


def large(m, name, seed, tag, builds, runs):
    assert name in m.BLENDS
    if name in ("classroom", "monster"):
        source = m.from_file(m.release, name)
        src = Path(source["path"])
    else:
        source = m.read(m.home / "integrated/r13/huge" / name / "input.json")["source"]
        src = m.home.parent / ".scene-library/dl" / source["source"]
    assert m.sha(src) == source["sha256"] and m.policy.select_backend(src) == "instanced"
    flags = {
        "NB_MATERIAL_NODES": 1,
        "NB_PACK_IMAGES": 1,
        "NB_LARGE_ATLAS": 1,
        "NB_CLAMP_INDIRECT": 1,
        "NB_PHYSICS_REFERENCE": 0,
        "INTEGRATED_FOOTPRINT": 1,
    }
    assert all(
        m.sha(m.target / b / "libnbmesh.dylib") == m.sha(m.target / "release/libnbmesh.dylib") for b in builds
    )
    folder = m.out / tag
    folder.mkdir()

    def blend(path, script, cfg):
        return m.job(
            path,
            [
                m.BLENDER,
                "-b",
                "--factory-startup",
                "-Y",
                "-t",
                6,
                "--python-exit-code",
                1,
                "-P",
                script,
                "--",
                json.dumps(cfg),
            ],
            flags,
        )

    def result(q):
        (row,) = [json.loads(x[7:]) for x in q.stdout.splitlines() if x.startswith("RESULT ")]
        return row

    required = {"spring": 2.8, "junk": 5.45}.get(name, 4.0)
    if shutil.disk_usage(m.target).free < required * 2**30:
        raise RuntimeError("insufficient free space for export")
    with tempfile.TemporaryDirectory(prefix="export-", dir=m.target) as td:
        scratch = Path(td)
        cfg = {"scene": name, "blend": str(src), "height": 1080, "out": td}
        cap = blend(
            folder / "capture",
            HERE / "ten_capture.py",
            dict(cfg, bulk_mesh=True, edits=None, seal=False, pillow=sysconfig.get_paths()["purelib"]),
        )
        (post,) = [
            json.loads(x.split(" ", 1)[1])
            for x in cap.stdout.splitlines()
            if x.startswith("ORIGINAL_COMPOSITOR ")
        ]
        spec = m.read(scratch / "native.json")
        assert result(cap)["stats"] == spec["stats"]
        seen = allows_glass(spec)
        w, h = spec["width"], spec["height"]
        assert h == 1080
        info = {
            "name": name,
            "w": w,
            "h": h,
            "frame": spec["frame"],
            "camera": spec["camera"],
            "src": source["sha256"],
            "native": m.sha(scratch / "native.json"),
            "stats": spec["stats"],
            "glass_graphs": seen,
            "materials": len(spec["materials"]),
            "compositor": post,
            "notes": spec["notes"],
        }
        m.write(folder / "capture.json", info)
        print("graph", name, seen, post, w, h, "free", shutil.disk_usage(td).free, flush=True)
        count = runs if seen else 1
        spp = 32
        results = []
        for b in builds:
            f = folder / b
            cmd = [m.target / b / "instanced", scratch, spp, seed, count, "trial"]
            rr = result(m.job(f, cmd, flags))
            assert (
                rr["spp"] == spp and rr["seed"] == seed and rr["metal_rt"] and "Apple M4 Pro" in rr["device"]
            )
            assert rr["cycles_directional"] and len(rr["ms"]) == count
            assert [rr["width"], rr["height"]] == [w, h]
            import struct

            flatten = lambda x: struct.pack("<12f", *(v for part in x for v in part))
            assert flatten(rr["effective_controls"]) == flatten(spec["camera"][6:9])
            if b != m.BASE:
                assert rr["glass_survival"] == bool(seen)
            films = [scratch / f"trial-{i}.film" for i in range(count)]
            assert all(p.stat().st_size == 48 * w * h for p in films)
            hashes = [m.sha(p) for p in films]
            row = {
                "name": name,
                "build": b,
                "spp": spp,
                "seed": seed,
                "w": w,
                "h": h,
                "raw": hashes[-1],
                "films": hashes,
                "row": rr,
                "input": info["native"],
                "triggered": bool(seen),
            }
            # For identical native films all downstream inputs are proved
            # identical. Use the actual project for every potentially changed film.
            if seen:
                for i, file in enumerate(films):
                    file.rename(scratch / f"{i}.film")
                script = (
                    m.root / "bench/huge/composite.py"
                    if post
                    else m.root.parent / "nb-integrated-r4/.integrate/rc14/plain_output13.py"
                )
                if not post:
                    assert m.sha(script) == "92176c49f36326330e73b2b0fe635e49b019348b2afb509cac41a180a6729b43"
                conf = dict(
                    cfg,
                    compositor="project",
                    source=td,
                    out=str(f / "post"),
                    spp=spp,
                    count=count,
                    width=w,
                    height=h,
                    auto_threads=False,
                )
                comp = result(blend(f / "post", script, conf))
                row["post"] = comp
                row["ms"] = [
                    a + y + z["ms"] for a, y, z in zip(rr["ms"], rr["handoff_ms"], comp["rows"], strict=True)
                ]
                row["linear"] = m.sha(f / "post" / f"{count - 1}.rgb")
                row["png"] = m.sha(f / "post" / f"{count - 1}.png")
                assert row["linear"] == comp["rows"][-1]["sha"]
                for i in range(count):
                    (scratch / f"{i}.film").unlink()
            else:
                [file] = films
                first = scratch / "comparison.film"
                if results:
                    row["byte_identical"] = filecmp.cmp(first, file, shallow=False)
                    assert row["byte_identical"] == (results[0]["raw"] == hashes[0])
                else:
                    file.rename(first)
            m.write(f / "result.json", row)
            print(b, "raw", hashes[-1][:15], row.get("ms", "identity"), flush=True)
            results.append(row)
        print("same film", results[0]["raw"] == results[1]["raw"], flush=True)
    if name in ("spring", "junk") and results[0]["raw"] != results[1]["raw"] and seen:
        match_streams(m, folder, info, results)


def match_streams(m, folder, info, results):
    # Existing Cycles streams only. Even this CPU reference is assembled
    # inside the same FIFO ticket. Never load an archived timing as a control.
    import os

    import numpy as np

    assert info["name"] in ("spring", "junk")
    assert time.time() < m.STOP and time.time() + 6 < m.deadline
    owner = m.read(m.out / "ticket.json")
    assert "acquired" in owner and "finished" not in owner and owner["pid"] == os.getpid()
    for rev in ("r14", "r13"):
        base = m.home / "integrated" / rev / "huge" / info["name"]
        if (base / "ref/result.json").exists():
            break
    data = m.read(base / "ref/result.json")["result"]
    transport = data["transport"]
    assert m.read(base / "input.json")["source"]["sha256"] == info["src"]
    assert m.read(base / "controls.json")["camera"][6:9] == info["camera"][6:9]
    assert transport["res"] == [info["w"], info["h"]] and transport["frame"] == info["frame"]
    assert transport["compositor"] == info["compositor"]
    assert all(r["post"][k] == transport[k] for r in results for k in ["look", "view"])
    samples = data["rows"]
    assert {r["seed"] for r in samples} == {233, 9941} and len(samples) == 2
    assert len({r["spp"] for r in samples}) == 1
    streams = []
    hashes = {}
    for r in samples:
        path = base / "ref" / f"{r['spp']}-{r['seed']}.rgb"
        hashes[path.name] = m.sha(path)
        assert hashes[path.name] == r["rgb_sha256"]
        v = np.fromfile(path, "<f4").reshape(info["h"], info["w"], 3)
        assert np.isfinite(v).all()
        streams.append(v)
    assert len(set(hashes.values())) == 2
    mean = folder / "reference.npy"
    np.save(mean, (streams[0].astype("f8") + streams[1]) * 0.5)
    m.write(
        folder / "reference.json",
        {"rev": rev, "streams": hashes, "linear": m.sha(mean), "owner": os.getpid(), "end": m.stamp()},
    )


def water_reference(m):
    saved = m.from_file(m.release, "water")
    assert m.sha(Path(saved["path"])) == saved["sha256"]
    base = m.out / "water_ref"
    base.mkdir()
    for stage in ["chunk0", "chunk2048", "chunk4096", "chunk6144", "combine"]:
        folder = base / stage
        args = [
            m.BLENDER,
            "-b",
            "--factory-startup",
            "-Y",
            "-t",
            4,
            saved["path"],
            "--python-exit-code",
            1,
            "-P",
            "bench/caustics/cycles.py",
            "--",
            "water",
            base,
            stage,
            base,
            "scene",
        ]
        q = m.job(folder, args, {"CAUSTICS_REFERENCE_SEED": 117})
        (row,) = [json.loads(x[4:]) for x in q.stdout.splitlines() if x.startswith("ROW ")]
        assert row["seed"] == 117 and row["spp"] == (8192 if stage == "combine" else 2048)
        assert row["clamp"] == saved["sample_clamp_indirect"] and row["glossy"] == saved["blur_glossy"]
        m.write(folder / "result.json", row)
    print("water 8192", m.sha(base / "linear.npy"), m.sha(base / "ref.png"), flush=True)


def production(m, name, seed, tag, builds, runs):
    """Supplemental legacy capture only. Never a substitute for a .blend row."""
    assert name in ("classroom", "monster")
    import hashlib
    import re

    import scene_profile

    sys.path.insert(0, str(m.root / "bench/production"))
    from run import light_proposal, require_panoramas

    src = m.root.parent / "nb-integrated-r4/target/production" / name / "int11"
    saved = m.from_file(m.release, name)
    receipt = m.read(m.release / "production" / name / "receipt.json")
    assert receipt["source"] == saved["sha256"] == m.sha(Path(saved["path"]))
    scene_profile.require_parts(saved, src, receipt["row"])
    folder = m.out / tag
    folder.mkdir()
    with tempfile.TemporaryDirectory(prefix="legacy-", dir=m.target) as td:
        work = Path(td)
        files = {}
        for path in sorted(src.iterdir()):
            if re.fullmatch(
                r"scene\.json|(geometry|overlay|curves)\.bin|(world|camera)\.hdr|map[0-9]+\.png", path.name
            ):
                (work / path.name).symlink_to(path)
                files[path.name] = m.sha(path)
        fingerprint = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        spec = require_panoramas(work)
        controls, _ = scene_profile.settings(saved)
        assert controls == spec["limits"]["clamp"] + [spec["limits"]["blur"]]
        n = sum(bool(x.get("transmission")) for x in spec["materials"].values())
        count = runs if n else 1
        proposal = light_proposal(spec)
        m.write(
            folder / "capture.json",
            {
                "files": files,
                "source": receipt["source"],
                "materials": n,
                "proposal": proposal,
                "input": fingerprint,
                "backend": "production",
            },
        )
        settings = {
            "out": td,
            "name": name,
            "height": 1080,
            "runs": count,
            "chunks": 1,
            "ref": False,
            "seed": seed,
            "part": 0,
            "parts": 1,
            "spp": 32,
            "tag": "neo_32",
            "profile": "scene",
            "capture_linear": True,
            "smooth_falloff": True,
            "sun_sampling": "split",
            "light_sampling": proposal,
        }
        flags = {
            "NB_BENCH_MEASURE_LAUNCH": 1,
            "NB_PHYSICS_REFERENCE": 0,
            "NB_BENCH_TIMEOUT_S": 180,
            "NB_RENDER_CORE": 1,
            "NB_ADAPTIVE": 0,
            "RAYON_NUM_THREADS": 5,
            "NB_DEBUG": 1,
            "NB_CLAMP_INDIRECT": int(controls[1] > 0),
            "NB_FILTER_GLOSSY": int(controls[2] > 0),
        }
        if proposal != "auto":
            flags["NB_STILL_GLOBAL_LIGHTS"] = proposal
        if name == "classroom":
            settings["band_policy"] = flags["NB_CORE_BANDS"] = "small"
        for b in builds:
            f = folder / b
            q = m.job(f, [m.target / b / "production", json.dumps(settings)], flags)
            (rr,) = [json.loads(x[7:]) for x in q.stdout.splitlines() if x.startswith("RESULT ")]
            scene_profile.require_saved(saved, dict(settings, **rr))
            assert (
                rr["seeds"] == [seed] * count
                and rr["device"] == "metal"
                and rr["denoiser"] == "oidn-quality-metal"
            )
            assert rr["height"] == 1080 and rr["exposure"] == receipt["row"]["exposure"]
            for path in [work / "neo_32.png", work / "neo_32.f32"]:
                path.rename(f / path.name)
            diag = sorted(set(re.findall("nb: glass sampling .*", q.stderr)))
            hot = {k: rr[j][1:] for k, j in [("ms", "ms"), ("trace", "trace_ms"), ("denoise", "denoise_ms")]}
            row = {
                "name": name,
                "build": b,
                "spp": 32,
                "seed": seed,
                "w": rr["width"],
                "h": rr["height"],
                "input": fingerprint,
                "raw": m.sha(f / "neo_32.f32"),
                "png": m.sha(f / "neo_32.png"),
                "backend": "production",
                "row": dict(rr, first_ms=rr["ms"][0]),
                "hot": hot,
                "diagnostic": diag,
                "avg_spp": 32,
            }
            m.write(f / "result.json", row)
            print("legacy", name, b, diag, row["raw"][:15], flush=True)


def archived_junk(m):
    """CPU-only, under the owner ticket. Compare saved images, never saved times."""
    import numpy as np
    from equal_noise import score

    original = m.release / "huge/junk"
    capture = m.target / "paired/t10/junk-17431-3-ba"
    info = m.read(capture / "capture.json")
    controls = m.read(original / "controls.json")
    assert info["native"] == controls["native_sha"] and info["camera"] == controls["camera"]
    assert info["stats"] == controls["stats"] and info["frame"] == controls["frame"]
    candidate = m.read(capture / "g14c/result.json")
    post = m.read(original / "post/result.json")["result"]
    req = m.read(original / "trace/request.json")["command"]
    assert req[2:] == ["32", "17431", "3", "trial"]
    assert m.sha(m.target / m.BASE / "instanced") == m.read(capture / "b14/request.json")["binary"]
    folder = m.out / "junk_image_only"
    folder.mkdir()
    match_streams(m, folder, info, [candidate, {"post": post}])
    ref = np.load(folder / "reference.npy", allow_pickle=False)
    data = m.read(folder / "reference.json")
    data.update(native=info["native"], source=info["src"], frame=info["frame"], spp=32, seed=17431)
    for key, location, expected in [
        ("earlier_r14", original, post),
        ("t10_candidate", capture / "g14c", candidate["post"]),
    ]:
        files = [location / "post" / f"{k}.rgb" for k in range(3)]
        assert [m.sha(p) for p in files] == [z["sha"] for z in expected["rows"]]
        raw = np.fromfile(files[2], "<f4").reshape(ref.shape)
        data[key] = {
            "raw": m.sha(files[2]),
            "png": m.sha(files[2].with_suffix(".png")),
            "quality": score(raw, ref),
        }
    data["end"] = m.stamp()
    m.write(folder / "reference.json", data)
    print(
        "archived Junk Shop images only",
        data["earlier_r14"]["quality"]["noise_pct"],
        data["t10_candidate"]["quality"]["noise_pct"],
        flush=True,
    )
