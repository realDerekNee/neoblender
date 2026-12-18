"""Independent delivery experiment for isolated post-encode validation failures.

This never modifies the frozen capture or uses the held-out scene. A frame
whose H.264 output has been rejected must not act as a reference at playback.
Decode the original, replace that frame and re-encode the affected GOP.
"""

import json
import shutil
import subprocess as sp
import sys

from capture import (
    here,
    tmp,
    sha,
    key,
    block,
    options,
    single,
    render,
    clock,
    record,
    join,
    check,
    spikes,
    failed_frames,
)
import analyze

out = here / "rapid"


def splice(source, replacement, offset, count, dest):
    assert 0 < offset < count - 1
    # Keep all preceding/following samples in presentation order. Do not
    # stream-copy P/B frames that may depend on the rejected frame.
    script = (
        "[0:v]split=2[l][r];"
        f"[l]trim=end_frame={offset},setpts=PTS-STARTPTS[a];"
        f"[r]trim=start_frame={offset + 1},setpts=PTS-STARTPTS[b];"
        "[1:v]setpts=PTS-STARTPTS[m];"
        "[a][m][b]concat=n=3:v=1:a=0,setpts=N/(24*TB)[film]"
    )
    sp.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-y",
            "-i",
            source,
            "-i",
            replacement,
            "-filter_complex",
            script,
            "-map",
            "[film]",
            "-an",
            "-r",
            "24",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
            dest,
        ],
        check=True,
    )


def fix(job, row, offset, why):
    t0 = clock()
    pos = row["first"] + offset
    for _ in range(6):
        replacement = render(job, "duo", row["content"], pos, 1)
        # The frozen multi-frame driver expects refits. A single pose starts
        # with the correct acceleration structure and has no transition.
        # Validate its actual pose, windows, decoded frame count and format.
        if replacement["errors"] not in ([], ["no geometry update"]):
            continue
        if replacement["surveys"] != [row["surveys"][offset]]:
            continue
        raw = sp.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-i",
                job / replacement["file"],
                "-pix_fmt",
                "gray",
                "-f",
                "rawvideo",
                "-",
            ]
        )
        if len(raw) == 1920 * 1080 and max(raw) - min(raw) > 8:
            break
    else:
        raise RuntimeError(f"failed to validate replacement at frame {pos}")
    t1 = clock()
    dest = job / ("repair-" + row["file"])
    splice(job / row["file"], job / replacement["file"], offset, row["n"], dest)
    t2 = clock()
    valid = check(dest, row["n"]) and not spikes(dest, row["n"])
    info = dict(
        frame=pos,
        reason=why,
        input=row["file"],
        replacement=replacement["file"],
        output=dest.name,
        reused=replacement["reused"],
        render=t1 - t0,
        encode=t2 - t1,
        ok=bool(valid),
        sha256=sha(dest),
    )
    info["cost"] = clock() - t0
    with (job / "patches.jsonl").open("a") as f:
        print(json.dumps(info), file=f)
    # The original and one-frame retry have separate process entries.
    # The final entry only charges the splice, digest and validation.
    edited = dict(
        row,
        file=dest.name,
        sha256=info["sha256"],
        errors=[] if valid else ["splice failed"],
        recovered=[],
        process=t2 - t1,
        clock=clock() - t1,
    )
    record(job, edited)
    print("isolated repair", info, flush=True)
    return edited


def export():
    t0 = clock()
    job = tmp / "duo-rapid"
    job.mkdir()
    content = key("duo")
    rows = []
    exercised = False
    for first in range(0, 240, block):
        row = render(job, "duo", content, first, block, reject=True)
        bad = row["errors"]
        only_spike = len(bad) == 1 and bad[0].startswith("impulse ")
        if only_spike:
            actual = spikes(job / row["file"], block)
            if len(actual) == 1:
                offset = next(iter(actual))
                row = fix(job, row, offset, bad[0])
                exercised = True
        elif not bad and not exercised and first == 2 * block:
            # A third explicit rejection independently tests the post-encode path.
            row = fix(job, row, block // 2, "test rejection after encoding")
            exercised = True
        if row["errors"]:
            row = single(job, "duo", content, first, block)
        rows.append(row)
    seams = []
    for _ in range(6):
        dest = join(job, rows)
        issues = sorted(failed_frames(dest, "duo"))
        if not issues:
            break
        seams.append(issues)
        for j in sorted(set(f // block for f in issues)):
            rows[j] = single(job, "duo", content, j * block, block)
    else:
        raise RuntimeError("unrecoverable delivery")
    result = dict(
        scene="duo",
        settings=options,
        sha256=sha(dest),
        content=content,
        segments=[r["file"] for r in rows],
        seams=seams,
        wall=clock() - t0,
    )
    (job / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print("rapid export", result["wall"], flush=True)


def audit():
    job = tmp / "duo-rapid"
    out.mkdir(exist_ok=True)
    analyze.here = out
    analyze.full("duo", job)
    # A replaced frame and its original GOP are not two failed blocks.
    patches = [json.loads(s) for s in (job / "patches.jsonl").read_text().splitlines()]
    patched = {v["input"] for v in patches if v["ok"]}
    report = out / "duo-result.json"
    data = json.loads(report.read_text())
    data["failed_blocks"] = sum(
        r["n"] > 1 and r["file"] not in data["segments"] and r["file"] not in patched
        for r in analyze.attempts(job)
    )
    data["single_frame_repairs"] = len(patched)
    report.write_text(json.dumps(data, indent=2) + "\n")
    shutil.copyfile(job / "movie.mp4", out / "duo-auto.mp4")
    shutil.copyfile(job / "patches.jsonl", out / "patches.jsonl")


def incident():
    # Postmortem: operate only on copies from the actual failed delivery.
    src = tmp / "duo-film"
    job = tmp / "duo-incident"
    job.mkdir()
    shutil.copytree(src / "views", job / "views")
    (bad,) = [r for r in analyze.attempts(src) if r["errors"] and r["errors"][0].startswith("impulse ")]
    assert bad["content"] == key("duo")
    shutil.copyfile(src / bad["file"], job / bad["file"])
    (offset,) = spikes(job / bad["file"], bad["n"])
    fixed = fix(job, bad, offset, bad["errors"][0])
    assert not fixed["errors"]
    out.mkdir(exist_ok=True)
    shutil.copyfile(job / "patches.jsonl", out / "incident.jsonl")
    shutil.copyfile(job / bad["file"], out / "rejected.mp4")
    shutil.copyfile(job / fixed["file"], out / "repaired.mp4")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        {"export": export, "audit": audit, "incident": incident}[arg]()
