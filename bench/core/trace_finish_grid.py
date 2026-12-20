"""Bound the remaining measurements and default R8 acceptance on one shared turn.

Use a checkpoint only after a complete group. Never retry a partial GPU job.
"""

import os
import shutil
import sys
import time
from pathlib import Path

import metal_batch as mb
import trace_border as border
import trace_bounce_grid as bounce
import trace_cells as cells
import trace_contact_fixture as fixture
import trace_gate as gate
import trace_general as g
import trace_ordered as ordered
import trace_strata as glass
import trace_volume_proxy as proxy
from product_linear import load
from trace_breakdown import dump
from trace_ordered_gate import REV

BOOK = {158: ordered, 159: border, 160: bounce}
AUDITS = [bounce.REV, REV]


def run_audit(root, rev, action):
    here = Path.cwd()
    try:
        if "accept" in sys.modules:
            # Its build.py switches here at import on the first invocation.
            os.chdir(gate.TOOL.parents[1])
        gate.main(root, action, rev)
    finally:
        os.chdir(here)


def main(root, action, tag):
    assert gate.R8 and tag in ("main", "rest")
    receipt = root / "round158" / tag
    dirs = {n: root / f"round{n}" for n in BOOK}
    tasks = {n: u.plan(root) for n, u in BOOK.items()}
    for n, d in dirs.items():
        assert (d / "PLAN.md").exists()
        if action == "run" and tag == "main":
            assert not (d / "batch.json").exists()
            dump(d / "batch.json", tasks[n])
        elif action != "check":
            assert load(d / "batch.json") == tasks[n]
    for rev in AUDITS:
        assert (root / gate.FOLDER / rev / "manifest.json").exists()
    if action == "check":
        return
    if action == "run":
        assert not (receipt / "started.json").exists()
        mb.quiet.MAX_JOB_SECONDS = 550
        mb.batch(receipt, str(root), "worker", tag, "--r8")
        for n, d in dirs.items():
            if (d / "done.json").exists() and not (d / "lease.json").exists():
                shutil.copy2(receipt / "lease.json", d / "lease.json")
        for rev in AUDITS:
            audit = root / gate.FOLDER / rev
            if (receipt / (rev + ".json")).exists():
                shutil.copy2(receipt / "lease.json", audit / "lease.json")
                run_audit(root, rev, "score")
        return

    assert action == "worker"
    mb.locked()
    t = time.monotonic()
    dump(receipt / "started.json", {"tag": tag})
    # Render the known glass checks before the auxiliary sweeps.
    d = dirs[159]
    if not (d / "seeds.json").exists():
        assert not (d / glass.SCENE).exists()
        glass.measure(d, tasks[159])
        dump(d / "seeds.json", {"elapsed": time.monotonic() - t})

    def audit_once(rev):
        if (root / gate.FOLDER / rev / "lease.json").exists():
            return
        print("physics", rev, flush=True)
        run_audit(root, rev, "worker")
        dump(receipt / (rev + ".json"), {"elapsed": time.monotonic() - t})

    # The four main inputs and final physics acceptance have priority.
    # Extra proxies do not get to displace independent main-scene checks.
    for n in (153, 155):
        dirs[n] = root / f"round{n}"
        tasks[n] = (g if n == 153 else cells).plan(root)
        assert tasks[n] == load(dirs[n] / "batch.json")
    digest = load(dirs[153] / "contact-programs.json")
    # Secondary surface proxy. Its original controls saw opaque fog
    # and cannot be used for comparisons on this corrected input.
    dirs[156] = root / "round156"
    tasks[156] = load(dirs[156] / "batch.json")
    stages = [(n, "main") for n in (158, 159, 160)]
    stages.extend((n, k) for k in ("junk", "spring") for n in (153, 155, 158, 159, 160))
    stages.append((156, "spring"))
    for n, kind in stages:
        if n == 153 and kind == "junk":
            audit_once(AUDITS[0])
        if n == 153 and kind == "spring":
            if time.monotonic() - t > 429:
                dump(receipt / "pending.json", {"next": "spring"})
                return
            info = load(dirs[153] / "surface.json")
            assert (
                fixture.pm.digest(g.pr.LOCAL / proxy.NAME / "geometry.bin")
                == info["after"]
            )
            dump(receipt / "surface.json", info)
        d = dirs[n]
        items = tasks[n]["cross" if n in (156, 159) else "jobs"]
        exe = {
            153: g.EXE,
            155: cells.EXE,
            156: g.EXE,
            158: ordered.EXE,
            159: g.EXE,
            160: bounce.EXE,
        }[n]
        if (d / "done.json").exists():
            continue
        for r in sorted(items, key=lambda r: r["scene"] in ("spring", "junk")):
            if kind != (r["scene"] if r["scene"] in ("spring", "junk") else "main"):
                continue
            if kind == "spring":
                r = proxy.job(root, r)
            j = r["job"]
            k = r["scene"]
            path = d / k / j.get("tag", j.get("mode"))
            if (path / "checked.json").exists():
                assert (path / "actual.json").exists()
                continue
            if (
                n == 159
                and k == glass.SCENE
                and (
                    any(d.glob("*/*/invalid.json"))
                    or (
                        root / f"round153/{glass.SCENE}/refnested_{g.SEED}/invalid.json"
                    ).exists()
                )
            ):
                print("quarantined", n, k, r["variant"], flush=True)
                continue
            assert not path.exists()
            if time.monotonic() - t > 512:
                dump(receipt / "pending.json", {"n": n, "next": str(path)})
                return
            print(n, k, r["variant"], j["seed"], flush=True)
            if k == "spring":
                idx = n if n in fixture.EXES else 153
                exe = fixture.EXES[idx]
                assert fixture.pm.digest(exe) == digest[str(idx)]["exe"]
                r = r | {
                    "flags": r["flags"]
                    | {
                        "CORE_CONTACT_FIXTURE": str(
                            fixture.BASE / "surface-contacts.bin"
                        )
                    }
                }
            g.run_one(d, r, exe)
            if k == "spring":
                status = "stored" if n == 153 and r["variant"] == "base" else "reused"
                assert f"fixture: {status}" in (path / "gpu.log").read_text()
                dump(path / "input.json", r)
            if (path / "invalid.json").exists():
                # A drifting image is excluded by trace_matrix, unlike an
                # actual device error (run_child aborts the entire batch).
                dump(
                    path / "checked.json",
                    {"ticket": tag, "invalid": True, "elapsed": time.monotonic() - t},
                )
                continue
            if n == 160 and r["variant"] not in ("base", "end"):
                assert (
                    f"nb: bounce sobol4={r['flags']['NB_CORE_SOBOL4']} support={r['flags']['NB_CORE_REFLECT_SUPPORT']}"
                    in (path / "gpu.log").read_text()
                )
            dump(
                path / "checked.json", {"ticket": tag, "elapsed": time.monotonic() - t}
            )
        if kind == "spring" and n != 156:
            dump(d / "done.json", {"ticket": tag, "elapsed": time.monotonic() - t})
    if time.monotonic() - t < 453:
        audit_once(AUDITS[1])
    mb.locked()
    dump(receipt / "finished.json", {"elapsed": time.monotonic() - t})


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3])
