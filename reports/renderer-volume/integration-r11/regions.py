"""Measure both previous blind windows from each new render. No rescaling before scoring."""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

d = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
trials = {"phone": ["blindPhone","blindAdaptive"],
          "stage": ["rawStage","activeStageB"],
          "perfume": ["rawPerfume","activePerfume"]}


def crop(tag, variant, coords):
    with Image.open(d/"images"/tag/(variant+".png")) as image:
        assert image.size == (1920,1080)
        x,y,w,h = (int(coords[k]) for k in ("x","y","width","height"))
        assert x+w <= image.width and y+h <= image.height
        return np.asarray(image.convert("RGB"), dtype=np.int16)[y:y+h,x:x+w].copy()


def collect():
    with (d/"frames.csv").open() as f:
        rows = {q["trial"]:q for q in csv.DictReader(f) if q["build"]=="base"}
    with (d/"proof/blind-windows.csv").open() as f:
        for roi in csv.DictReader(f):
            for trial in trials[roi["scene"]]:
                assert (roi["scene"],roi["frame"])==(rows[trial]["scene"],rows[trial]["frame"])
                ref = crop(trial,"ref0",roi)
                base = crop(trial,"base",roi)
                for build in ("base","edge","shaft"):
                    tile = crop(trial,build,roi)
                    sse = int(np.square(tile-ref, dtype=np.int32).sum(dtype=np.int64))
                    yield dict(roi, trial=trial, build=build, sse=sse, rmse=(sse/tile.size)**.5,
                               changed=int(np.any(base!=tile,axis=-1).sum()), peak=int(np.abs(tile-base).max()))


if __name__=="__main__":
    data = list(collect())
    assert len(data)==36
    with (d/"blind-regions.csv").open("w", newline="") as h:
        w = csv.DictWriter(h,fieldnames=list(data[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(data)
