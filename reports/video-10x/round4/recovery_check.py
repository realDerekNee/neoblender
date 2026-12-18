"""Compare stressed exports to an unstressed replay, never replace the delivery."""

import json
import hashlib
import shutil
import numpy as np

from capture import here, tmp, key, single, block
from analyze import attempts, film, csvout


def control():
    folder = tmp / "duo-film"
    delivered = json.loads((folder / "result.json").read_text())
    content = key("duo")
    assert delivered["content"] == content and block == 60
    control = tmp / "duo-control"
    control.mkdir()
    shutil.copytree(folder / "views", control / "views")
    outputs = []
    for start in (60, 180):
        (stressed,) = [
            r for r in attempts(folder) if r["file"] in delivered["segments"] and r["first"] == start
        ]
        candidate = single(control, "duo", content, start, block)
        assert candidate["reused"] == candidate["anchors"]
        for k, (a, b) in enumerate(
            zip(
                film(folder / stressed["file"], range(block)),
                film(control / candidate["file"], range(block)),
                strict=True,
            )
        ):
            outputs.append(
                dict(
                    frame=start + k,
                    stressed=hashlib.sha256(a).hexdigest(),
                    control=hashlib.sha256(b).hexdigest(),
                    changed_pixels=int(np.count_nonzero(np.any(a != b, axis=2))),
                    peak=int(np.max(abs(a.astype("i2") - b))),
                    control_retries=len(candidate["recovered"]),
                    reused=candidate["reused"],
                )
            )
    csvout(here / "duo-control.csv", outputs)
    print(len(outputs), "frames", sum(r["changed_pixels"] for r in outputs), "changed pixels")


if __name__ == "__main__":
    control()
