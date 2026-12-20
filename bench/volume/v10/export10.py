"""Archive common references by hash and only compare whole-preset sweeps."""

import json, shutil, sys, subprocess as sp
from metric10 import *
from verify10 import status, check
from blind10 import make, films
from locations9 import match, sites


def rev(x):
    return sp.check_output(["git", "rev-parse", x + "^{commit}"], text=True).strip()


def stamp(revision):
    h = hashlib.sha256()
    paths = sp.check_output(
        ["git", "ls-tree", "-r", "--name-only", revision, "crates/neoblender-render/src"], text=True
    )
    for p in sorted(paths.splitlines(), key=Path):
        if Path(p).suffix in (".rs", ".metal"):
            h.update(p.encode())
            h.update(sp.check_output(["git", "show", revision + ":" + p]))
    return h.hexdigest()


def export(root, builds, tags, *, tabulate_only=False):
    bundles = {}
    for k in builds:
        d, commit = k.split("=")
        m = json.loads((base / d / "binary.json").read_text())
        source = stamp(commit)
        assert source == m["source"] and m["binary"] == sha(base / d / "volume_frames")
        bundles[source] = dict(
            directory=d,
            revision=rev(commit),
            release=m["binary"],
            test=sha(next((base / d).glob("neoblender_render-*"))),
        )
    dest = Path(root)
    out = dest / "proof"
    assert not (dest / "blind-200.png").exists() and not (out / "blind.json").exists()
    out.mkdir(parents=True, exist_ok=True)
    (out / "builds.json").write_text(json.dumps(bundles, indent=2) + "\n")
    c = read(base / "cycles-matched.csv")
    dump(out / "cycles.csv", c)
    trials = []
    for tag in tags:
        r = read(base / (tag + "-matched.csv"))
        assert all(x["tag"] == tag and x["build"] in bundles for x in r)
        trials += r
    dump(out / "trials.csv", trials)
    groups = {}
    for r in trials:
        groups.setdefault((r["scene"], r["tag"]), []).append(r)
    tiers = []
    chosen = []
    for n in films:
        ctrls = {int(r["frame"]): r for r in c if r["scene"] == n}
        options = []
        for (scene, tag), rows in groups.items():
            if scene != n:
                continue
            m = status(rows, ctrls)
            tiers.append(m)
            if m["tested"] == 13:
                # A failure never earns a speedup, even when none passes.
                # In this case show the closest complete setting, disclose
                # every remaining miss and keep the group intact.
                options.append(m)
        best = min(
            options,
            key=lambda r: (
                not r["eligible"],
                not r["split_and_peaks"],
                13 - r["full_count"],
                len(r["lost"].split()),
                r["seconds"],
            ),
        )
        chosen.extend(groups[n, best["tag"]])
        print(best)
    dump(out / "tiers.csv", tiers)
    dump(out / "matched.csv", chosen)
    peaks = []
    loc = []
    for i in sites:
        for tag, p in [
            ("cycles", cycles["perfume", i]["path"]),
            ("r9", r9["perfume", i]["path"]),
            ("r10", next(v["path"] for v in chosen if key(v) == ("perfume", i))),
        ]:
            a, b = match(i, tag, p)
            peaks.append(a)
            loc += b
    dump(out / "peaks.csv", peaks)
    dump(out / "locations.csv", loc)
    previous = read(base / "r9.csv")
    dump(out / "previous.csv", previous)
    prev = {key(r): r for r in previous}
    regress = []

    def comp(r):
        n, i = key(r)
        t = load(hero(n, i))
        a = load(r["path"], r["sha256"])
        b = load(r9[n, i]["path"], r9[n, i]["file_sha"])
        return dict(
            scene=n,
            frame=i,
            r7=r9[n, i]["file_sha"],
            r8=r["sha256"],
            same=np.array_equal(a, b),
            rmse=rmse(a - b),
            max_delta=np.abs(a - b).max(),
            r7_to_ref=prev[n, i]["full"],
            r8_to_ref=rmse(a - t),
            split_pass=r["numeric"],
        )

    for r in trials:
        if r["tag"] == "r8port":
            regress.append(comp(r))
    if not tabulate_only:
        assert len(regress) == 12 and all(sum(r["scene"] == n for r in regress) == 4 for n in films)
    dump(out / "port.csv", regress)
    sheet = []
    for r in chosen:
        n, i = key(r)
        c = cycles[n, i]
        b = prev[n, i]
        subset = [
            "full",
            "cy_full",
            "frozen_x",
            "frozen_y",
            "frozen",
            "cy_frozen",
            "worst_x",
            "worst_y",
            "worst",
            "cy_worst",
            "deficits",
            "seconds",
            "cy_seconds",
            "body",
            "cy_body",
            "grain",
            "cy_grain",
            "left",
            "cy_left",
            "soft",
            "cy_soft",
        ]
        sheet.append(
            dict(scene=n, frame=i, old=b["full"], old_frozen=b["frozen"], **{k: r.get(k, "") for k in subset})
        )
        src = Path(r["path"])
        assert sha(src) == r["sha256"]
        if tabulate_only:
            continue
        for label, srcfile in [("Neo", src), ("Cycles", Path(c["path"])), ("2048", hero(n, i))]:
            dst = dest / "1080p" / n / label / f"{i:02d}.png"
            dst.parent.mkdir(exist_ok=True, parents=True)
            if not dst.exists():
                shutil.copyfile(srcfile, dst)
            assert sha(dst) == sha(srcfile)
    dump(dest / "frames.csv", sheet)
    if tabulate_only:
        return
    make(chosen, dest)
    check(out, True)


if __name__ == "__main__":
    assert __debug__
    dry = "--tabulate-only" in sys.argv
    if dry:
        sys.argv.remove("--tabulate-only")
    i = sys.argv.index("--")
    export(sys.argv[1], sys.argv[2:i], sys.argv[i + 1 :], tabulate_only=dry)
