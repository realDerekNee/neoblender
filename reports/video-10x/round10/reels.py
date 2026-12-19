"""Lossless concatenation of the labelled review copies. No scored movie is changed."""

from pathlib import Path
import subprocess as sp
import json
import sys

p = Path(__file__).resolve().parent
titles = {
    "comparison-all.mp4": [
        k + "-comparison.mp4" for k in ("grove", "flacon", "carom", "pavilion", "traffic", "washer")
    ],
    "review-all.mp4": ["edges-slow.mp4", "flashes.mp4", "tail-slow.mp4"],
}


def packets(name):
    return sp.check_output(
        ["ffmpeg", "-v", "error", "-xerror", "-threads", "2", "-i", name, "-f", "framemd5", "-"],
        cwd=p,
        text=True,
    )


if __name__ == "__main__":
    for output, names in titles.items():
        if "--verify" not in sys.argv:
            sp.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-protocol_whitelist",
                    "file,pipe",
                    "-i",
                    "pipe:0",
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    output,
                ],
                input="".join(f"file '{(p / n).as_uri()}'\n" for n in names),
                text=True,
                check=True,
                cwd=p,
            )
        info = json.loads(
            sp.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=width,height,r_frame_rate,duration,nb_frames",
                    "-of",
                    "json",
                    output,
                ],
                cwd=p,
            )
        )
        (v,) = info["streams"]
        assert (v["width"], v["height"], v["r_frame_rate"], int(v["nb_frames"]), float(v["duration"])) == (
            1920,
            1080,
            "24/1",
            len(names) * 240,
            len(names) * 10,
        )

        def checksums(file):
            return [
                line.split(",")[-1].strip()
                for line in packets(file).splitlines()
                if line and not line.startswith("#")
            ]

        actual = checksums(output)
        assert len(actual) == len(names) * 240 and actual == [h for n in names for h in checksums(n)]
        print(output, len(actual), "frames matched", flush=True)
