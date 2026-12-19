"""Score the five-frame 512 spp sweep without requiring an earlier movie."""
import csv
from pathlib import Path
import sys

from loss_maps import decode
from parity import read, REGIONS, score


def measure(movie, still_dir, ref_dir, out):
    _, x0, y0, x1, y1 = REGIONS['phone']
    frames = range(105, 110)
    rows = []
    for i, video in zip(frames, decode(movie, frames), strict=True):
        ref = read(ref_dir/f'{i:03}.png')
        for stage, image in [('temporal', video), ('still', read(still_dir/f'{i:03}.png'))]:
            error = image - ref
            rows.append((i, stage, score(error), score(error[y0:y1, x0:x1])))
    out.mkdir(exist_ok=True, parents=True)
    with (out/'sweep-512.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'stage', 'psnr_db', 'band_db'])
        writer.writerows(rows)
    return rows


if __name__ == '__main__':
    results = measure(*map(Path, sys.argv[1:]))
    for video, still in zip(results[::2], results[1::2]):
        print(f'F{video[0]} full {video[2]-still[2]:+.4f} dB, band {video[3]-still[3]:+.4f} dB')
