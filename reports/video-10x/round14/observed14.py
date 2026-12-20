"""Check one R6 stream alone against the 20 reference frames. No cross-stream verdict."""

from statistics import mean
import sys
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256
from score14 import counts13, delivery, g, keys, p, q, r, references


def audit_logs(k, verify):
    tag = k.split("-")[0]
    info, valid = delivery(tag, k)
    path = p / (k + "-logs.zip")
    create = not path.is_file()
    assert not (create and verify)
    pending = path.with_suffix(".zip.partial")
    with ZipFile(pending if create else path, "w" if create else "r", compression=ZIP_DEFLATED) as blob:
        for row in info["jobs"]:
            name = f"{row['first'] // 20 * 20:03}/{row['file']}"
            if create:
                blob.writestr(name, (r / k / name).read_bytes())
            lines = blob.read(name).decode("utf8", "replace").splitlines()
            if k == tag:
                parsed = counts13.parse(lines)
                assert parsed == row["counters"]
                if row["finished"]:
                    assert counts13.check(parsed, row["result"]) == row["verified"]
                else:
                    print(
                        "discarded",
                        k,
                        row["first"],
                        row["seconds"],
                        sum(entry["done"] for entry in parsed),
                        row["errors"][-1:],
                    )
            else:
                verified = [
                    list(map(int, x.split()[1:])) for x in lines if x.startswith("verified_shutter ")
                ]
                confirmed = [
                    int(line.split()[1]) for line in lines if line.startswith("frame ") and " at " in line
                ]
                assert confirmed == list(range(row["first"], row["first"] + row["finished"]))
                assert verified == row["verified"]
                assert row["retries"] == [x[:350] for x in lines if "retrying Metal shutter" in x]
        assert len(set(blob.namelist())) == len(info["jobs"]) == len(blob.namelist())
    if create:
        pending.rename(path)
    return valid


def measure(k, verify):
    shot = k.split("-")[0]
    truth = references(shot, True)
    valid = audit_logs(k, verify)
    rows = []
    prev = None
    for i, rgb in enumerate(q.frames(p / (k + ".mp4"))):
        if i not in truth:
            continue
        ref = truth[i]
        stats = g.assess6.metrics(rgb, ref, shot)[0]
        delta = g.assess6.luma(rgb.astype("f")) - g.assess6.luma(ref.astype("f"))
        t = g.avg(abs(delta - prev)) if i - 1 in truth else ""
        rows.append(
            dict(
                frame=i,
                group=g.labels[i],
                psnr=stats["psnr"],
                ssim=stats["ssim"],
                mae=stats["mae"],
                roi=g.avg(abs(delta[g.box])),
                tmae=t,
                decoded_sha=sha256(rgb.tobytes()).hexdigest(),
            )
        )
        prev = delta
    assert i == 239 and [x["frame"] for x in rows] == g.ids
    g.store(k + "-observed.csv", rows, verify)
    print(k, "continuous", valid, "center", mean(x["roi"] for x in rows if x["frame"] in (16, 103, 229)))
    for cohort in ("main", "extra"):
        print(
            cohort,
            {
                f: round(mean(x[f] for x in rows if x["group"] == cohort and x[f] != ""), 6)
                for f in ("psnr", "ssim", "tmae")
            },
        )
    file = p / (shot + "-frames.csv")
    if file.is_file():
        arm = "base" if k != shot else "new"
        pair = [x for x in g.table(file) if x["method"] == arm]
        for a, b in zip(pair, rows, strict=True):
            for key, value in b.items():
                if key != "decoded_sha":
                    assert str(value) == a[key] or abs(float(value) - float(a[key])) < 1e-6


if __name__ == "__main__":
    names = [tag for k in keys for tag in (k + "-64", k)]
    for tag in [name for name in names if name in sys.argv] or names:
        measure(tag, "--verify" in sys.argv)
