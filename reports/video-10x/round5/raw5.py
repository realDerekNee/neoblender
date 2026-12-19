"""Repeat only the five poses, capturing both the MP4 and its input. No change to the gate."""

from hashlib import sha256
import io
import json
import os
import shutil
import subprocess as sp
import sys
from time import perf_counter
from zipfile import ZipFile

from PIL import Image
import numpy as np

from capture5 import cases, dirs, here, root, sha, stock, tmp
from score5 import csvout, metrics, read, take

folder = tmp / "raw"
log = here / "raw-runs.ndjson"


def collect():
    # The stock film example resolves the encoder by name. Record stdin,
    # then send the identical frame through the original executable.
    folder.mkdir()
    tools = folder / "bin"
    tools.mkdir()
    proxy = tools / "ffmpeg"
    proxy.write_text('#!/bin/sh\nset -e\ncat > "$PROBE"\nexec "$ENCODER" "$@" < "$PROBE"\n')
    proxy.chmod(0o700)
    encoder = shutil.which("ffmpeg")
    assert encoder
    for tag in ("base64", "hold17"):
        for scene, ids in cases.items():
            for i in ids:
                for trial in range(3):
                    key = f"{tag}-{scene}-{i:03}-{trial}"
                    print(key, flush=True)
                    raw, video, outlog = [folder / (key + suffix) for suffix in (".rgba", ".mp4", ".log")]
                    env = {
                        k: v
                        for k, v in os.environ.items()
                        if not k.startswith(("NB_", "HB_", "NEOBLENDER_"))
                    }
                    env["NB_CACHE_DIR"] = str(tmp / "cache")
                    if tag == "base64":
                        env.update(
                            ENCODER=encoder, PROBE=str(raw), PATH=str(tools) + os.pathsep + env["PATH"]
                        )
                        cmd = [stock, dirs[scene], "1920", "1080", "64", "fine", str(i), "1", video]
                    else:
                        env.update(
                            NB_ANIM_TRANSPORT_RGBA=str(raw),
                            NB_ANIM_TRANSPORT="8,hold",
                            NB_ANIM_SHOT_SPAN=f"{i},1",
                        )
                        cmd = [
                            tmp / "transport",
                            dirs[scene],
                            "1920",
                            "1080",
                            "8",
                            "video",
                            "0",
                            "240",
                            video,
                        ]
                    t = perf_counter()
                    with outlog.open("w") as f:
                        run = sp.run(cmd, env=env, stdout=sp.PIPE, stderr=f, cwd=root)
                    row = dict(
                        tag=tag,
                        scene=scene,
                        frame=i,
                        trial=trial,
                        elapsed=perf_counter() - t,
                        program=sha(cmd[0]),
                        code=run.returncode,
                        key=key,
                    )
                    ok = not run.returncode and raw.is_file() and raw.stat().st_size == 1920 * 1080 * 4
                    if ok:
                        assert json.loads(run.stdout)["frames"] == 1
                        row.update(rgba=sha(raw), video=sha(video))
                    with log.open("a") as f:
                        print(json.dumps(row), file=f)
                    if ok:
                        break
                    if "kIOGPU" not in outlog.read_text():
                        raise RuntimeError(outlog)
                else:
                    raise RuntimeError(key)


def pack():
    rows = []
    with ZipFile(here / "raw.zip", "w") as z, ZipFile(here / "evidence.zip") as refs:
        for line in log.read_text().splitlines():
            r = json.loads(line)
            if not r.get("rgba"):
                continue
            tag, scene, i, key = [r[k] for k in ["tag", "scene", "frame", "key"]]
            data = (folder / (key + ".rgba")).read_bytes()
            assert sha256(data).hexdigest() == r["rgba"]
            arr = Image.frombytes("RGBA", (1920, 1080), data)
            assert arr.getchannel("A").getextrema() == (255, 255)
            rgb = arr.convert("RGB")
            png = io.BytesIO()
            rgb.save(png, format="PNG")
            z.writestr(key + ".png", png.getvalue())
            video = folder / (key + ".mp4")
            assert sha(video) == r["video"]
            z.write(video, key + ".mp4")
            after = take(video, 0)
            baseline = read(tag, scene, i)[0]
            truth = np.asarray(Image.open(io.BytesIO(refs.read(f"ref/{scene}-{i:03}.png"))).convert("RGB"))
            before = metrics(np.asarray(rgb), truth, scene)[0]
            encoded = metrics(after, truth, scene)[0]
            rows.append(
                dict(
                    tag=tag,
                    scene=scene,
                    frame=i,
                    **before,
                    encoded=encoded["psnr"],
                    encoded_ssim=encoded["ssim"],
                    identical=bool(np.array_equal(after, baseline)),
                    rerun_rgb_mae=float(np.abs(after.astype("f") - baseline).mean(dtype="f8")),
                )
            )
    assert len(rows) == 10
    csvout(here / "raw.csv", rows)


if __name__ == "__main__":
    if "--pack" not in sys.argv:
        assert not log.exists()
        collect()
    pack()
